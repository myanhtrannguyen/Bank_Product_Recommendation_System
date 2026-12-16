"""Read-only API for the February Santander demo package."""

from contextlib import contextmanager
import csv
from io import StringIO
import os
from pathlib import Path
import re
from tempfile import TemporaryDirectory
from typing import Annotated, Literal
import zipfile

import duckdb
from fastapi import FastAPI, File, HTTPException, Query, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, Response
from pydantic import BaseModel, Field, StringConstraints, model_validator
from starlette.background import BackgroundTask

from .data import AS_OF, DEFAULT_BUNDLE, TABLES, read_manifest


MAX_UPLOAD_BYTES = 2 * 1024 * 1024
MAX_IDS = 10_000
ID_PATTERN = r"^[0-9]{1,18}$"
CustomerId = Annotated[str, StringConstraints(pattern=ID_PATTERN)]
CustomerIds = Annotated[list[CustomerId], Field(max_length=MAX_IDS)]
SORTS = {
    "risk": "risk_rank NULLS LAST, cast(customer_id AS BIGINT)",
    "customer_id": "cast(customer_id AS BIGINT)",
}


class Filters(BaseModel):
    search: str = Field(default="", max_length=18, pattern=r"^[0-9]*$")
    activity: Literal["active", "inactive", "unknown"] | None = None
    priority: bool | None = None
    cluster_id: int | None = Field(default=None, ge=0)
    sort: Literal["risk", "customer_id"] = "risk"


class CustomerPage(Filters):
    page: int = Field(default=1, ge=1, le=1_000_000)
    page_size: int = Field(default=25, ge=1, le=200)


class CustomerQuery(CustomerPage):
    customer_ids: CustomerIds | None = None


class ExportRequest(BaseModel):
    scope: Literal["selection", "filtered"]
    kind: Literal["customers", "recommendations", "both"] = "both"
    customer_ids: CustomerIds | None = None
    filters: Filters = Field(default_factory=Filters)

    @model_validator(mode="after")
    def require_selection(self):
        if self.scope == "selection" and not self.customer_ids:
            raise ValueError("Select at least one customer to export.")
        return self


def read_bundle(bundle):
    try:
        manifest = read_manifest(bundle / "manifest.json")
    except (OSError, ValueError) as error:
        raise HTTPException(503, "The demo package is unavailable.") from error
    if (
        manifest.get("schema_version") != 1 or manifest.get("as_of_month") != AS_OF
        or any(not (bundle / f"{table}.parquet").is_file() for table in TABLES)
    ):
        raise HTTPException(503, "The demo package is incomplete or incompatible.")
    return manifest


@contextmanager
def open_bundle(bundle):
    read_bundle(bundle)
    with duckdb.connect(config={"threads": "2"}) as connection:
        for table in TABLES:
            connection.read_parquet(str(bundle / f"{table}.parquet")).create_view(table)
        yield connection


def records(connection, sql, parameters=None):
    result = connection.execute(sql, parameters)
    names = [column[0] for column in result.description]
    return [dict(zip(names, row)) for row in result.fetchall()]


def normalized_id(value):
    return (value.lstrip("0") or "0") if value and re.fullmatch(ID_PATTERN, value) else None


def ids_clause(customer_ids):
    return "customer_id IN (SELECT unnest(?::VARCHAR[]))", [list(dict.fromkeys(
        normalized_id(value) for value in customer_ids
    ))]


def customer_filter(filters, customer_ids=None):
    conditions = []
    parameters = []
    if filters.search:
        conditions.append("customer_id LIKE ?")
        parameters.append(f"{normalized_id(filters.search)}%")
    for column in ("activity", "priority", "cluster_id"):
        value = getattr(filters, column)
        if value is not None:
            conditions.append(f"{column} = ?")
            parameters.append(value)
    if customer_ids is not None:
        condition, values = ids_clause(customer_ids)
        conditions.append(condition)
        parameters.extend(values)
    where = " WHERE " + " AND ".join(conditions) if conditions else ""
    return where, parameters


def page_customers(bundle, query, customer_ids=None):
    where, parameters = customer_filter(query, customer_ids)
    with open_bundle(bundle) as connection:
        total = connection.execute("SELECT count(*) FROM customers" + where, parameters).fetchone()[0]
        customers = records(
            connection, f"SELECT * FROM customers{where} ORDER BY {SORTS[query.sort]} LIMIT ? OFFSET ?",
            [*parameters, query.page_size, (query.page - 1) * query.page_size],
        )
    return {"as_of_month": AS_OF, "total": total, "page": query.page,
            "page_size": query.page_size, "items": customers}


def parse_import(contents):
    ids = {}
    duplicates = []
    invalid = []
    row_count = 0
    try:
        reader = csv.DictReader(StringIO(contents.decode("utf-8-sig"), newline=""), strict=True)
        if reader.fieldnames is None or reader.fieldnames.count("customer_id") != 1:
            raise HTTPException(422, "The CSV needs a customer_id header.")
        for row in reader:
            row_count += 1
            if row_count > MAX_IDS:
                raise HTTPException(413, f"Use at most {MAX_IDS:,} CSV rows per import.")
            value = (row.get("customer_id") or "").strip()
            customer_id = normalized_id(value)
            if customer_id is None or None in row:
                invalid.append(reader.line_num)
            elif customer_id in ids:
                duplicates.append({"line": reader.line_num, "customer_id": customer_id})
            else:
                ids[customer_id] = None
    except (UnicodeDecodeError, csv.Error) as error:
        raise HTTPException(422, "Read the file as a comma-separated UTF-8 CSV.") from error
    return list(ids), row_count, invalid, duplicates


def send_export(bundle, payload):
    filters = payload.filters if payload.scope == "filtered" else Filters(sort=payload.filters.sort)
    where, parameters = customer_filter(filters, payload.customer_ids)
    selected = f"SELECT * FROM customers{where}"
    temporary = TemporaryDirectory(prefix="santander-demo-export-")
    directory = Path(temporary.name)
    files = []
    try:
        with open_bundle(bundle) as connection:
            if payload.kind in ("customers", "both"):
                path = directory / "customer_summary.csv"
                connection.sql(
                    f"{selected} ORDER BY {SORTS[filters.sort]}", params=parameters,
                ).write_csv(str(path), header=True)
                files.append(path)
            if payload.kind in ("recommendations", "both"):
                path = directory / "recommendations.csv"
                connection.sql(f"""
                    WITH selected AS ({selected})
                    SELECT r.* FROM recommendations r JOIN selected s USING (customer_id, as_of_month)
                    ORDER BY {SORTS[filters.sort]}, r.rank
                """, params=parameters).write_csv(str(path), header=True)
                files.append(path)
        if len(files) == 1:
            path = files[0]
            media_type = "text/csv"
        else:
            path = directory / "santander_demo_2016-02.zip"
            with zipfile.ZipFile(path, "w", compression=zipfile.ZIP_DEFLATED) as archive:
                for source in files:
                    archive.write(source, source.name)
            media_type = "application/zip"
        return FileResponse(path, filename=path.name, media_type=media_type,
                            background=BackgroundTask(temporary.cleanup))
    except Exception:
        temporary.cleanup()
        raise


def create_app(bundle=None):
    bundle = Path(bundle or os.environ.get("DEMO_BUNDLE_DIR", DEFAULT_BUNDLE)).expanduser().resolve()
    app = FastAPI(title="Santander February Demo", version="1.0.0")
    origins = os.environ.get("DEMO_CORS_ORIGINS", "http://localhost:5173,http://127.0.0.1:5173")
    app.add_middleware(CORSMiddleware, allow_origins=[origin.strip() for origin in origins.split(",") if origin.strip()],
                       allow_methods=["GET", "POST"], allow_headers=["Content-Type"], expose_headers=["Content-Disposition"])

    @app.get("/api/v1/manifest")
    def manifest():
        return read_bundle(bundle)

    @app.get("/api/v1/customers")
    def customers(query: Annotated[CustomerPage, Query()]):
        return page_customers(bundle, query)

    @app.post("/api/v1/customers/query")
    def query_customers(query: CustomerQuery):
        return page_customers(bundle, query, query.customer_ids)

    @app.get("/api/v1/customers/{customer_id}")
    def customer(customer_id: CustomerId):
        keys = [normalized_id(customer_id), AS_OF]
        with open_bundle(bundle) as connection:
            summary = records(connection, "SELECT * FROM customers WHERE customer_id = ? AND as_of_month = ?", keys)
            if not summary:
                raise HTTPException(404, "Customer is absent from the February snapshot.")
            recommendations = records(connection, """
                SELECT * FROM recommendations WHERE customer_id = ? AND as_of_month = ? ORDER BY rank
            """, keys)
            history = records(connection, """
                SELECT * FROM history WHERE customer_id = ? AND as_of_month <= ? ORDER BY as_of_month
            """, keys)
        return {"customer": summary[0], "recommendations": recommendations, "history": history}

    @app.get("/api/v1/segments")
    def segments():
        with open_bundle(bundle) as connection:
            items = records(connection, """
                SELECT cluster_id, count(*) AS customers, count_if(activity = 'active') AS active_customers,
                       count_if(priority) AS priority_customers
                FROM customers GROUP BY cluster_id ORDER BY cluster_id
            """)
        return {"as_of_month": AS_OF, "items": items}

    @app.get("/api/v1/segments/{cluster_id}")
    def segment(cluster_id: int):
        metadata = read_bundle(bundle)["segmentation"]
        if not 0 <= cluster_id < metadata["k"]:
            raise HTTPException(404, "Unknown segment.")
        with open_bundle(bundle) as connection:
            profile = records(connection, "SELECT * FROM cluster_profiles WHERE cluster_id = ? ORDER BY feature",
                              [cluster_id])
            transitions = records(connection, """
                SELECT * FROM cluster_transitions WHERE cluster_from = ? OR cluster_to = ?
                ORDER BY as_of_month, cluster_from, cluster_to
            """, [cluster_id, cluster_id])
        return {"as_of_month": AS_OF, "cluster_id": cluster_id, "fit_month": metadata["fit_month"],
                "profile": profile, "transitions": transitions}

    @app.get("/api/v1/import/template")
    def import_template():
        return Response("customer_id\n", media_type="text/csv",
                        headers={"Content-Disposition": 'attachment; filename="customer_ids.csv"'})

    @app.post("/api/v1/import/preview")
    def import_preview(file: Annotated[UploadFile, File()]):
        contents = file.file.read(MAX_UPLOAD_BYTES + 1)
        if len(contents) > MAX_UPLOAD_BYTES:
            raise HTTPException(413, "The CSV exceeds the 2 MiB limit.")
        ids, row_count, invalid, duplicates = parse_import(contents)
        condition, parameters = ids_clause(ids)
        with open_bundle(bundle) as connection:
            known = {row[0] for row in connection.execute(
                f"SELECT customer_id FROM customers WHERE {condition}", parameters,
            ).fetchall()}
        return {"as_of_month": AS_OF, "row_count": row_count,
                "matched_customer_ids": [customer_id for customer_id in ids if customer_id in known],
                "not_found_customer_ids": [customer_id for customer_id in ids if customer_id not in known],
                "invalid_lines": invalid, "duplicates": duplicates}

    @app.post("/api/v1/export")
    def export(payload: ExportRequest):
        return send_export(bundle, payload)

    return app


app = create_app()
