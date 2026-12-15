"""Build audited customer-month snapshots from the original Santander CSV."""

from collections import Counter

import numpy as np
import pandas as pd

CUSTOMER = "ncodpers"
SNAPSHOT_DATE = "fecha_dato"
ACTIVITY = "ind_actividad_cliente"
TENURE = "antiguedad"
INCOME = "renta"
SOURCE_ROW = "source_record"
MONTH = "snapshot_month"

DATE_FIELDS = (SNAPSHOT_DATE, "fecha_alta", "ult_fec_cli_1t")
NUMERIC_FIELDS = ("age", TENURE, INCOME)
CODE_FIELDS = {"ind_nuevo", "indrel", "indrel_1mes", "tipodom", "cod_prov"}
EXCLUDED_FEATURES = {"conyuemp", "ult_fec_cli_1t"}
MISSING_TOKENS = {"", "NA", "NaN", "NULL", "<NA>"}
NUMERIC_RANGES = {"age": (0, 120), TENURE: (0, np.inf), INCOME: (0, np.inf)}


def parse_date(series):
    return pd.to_datetime(series.str.strip(), format="%Y-%m-%d", errors="coerce")


def parse_number(series):
    values = pd.to_numeric(series, errors="coerce")
    finite = np.isfinite(values.to_numpy(dtype=np.float64, na_value=np.nan))
    return values.where(finite)


def normalize(series, column):
    stripped = series.str.strip()
    markers = MISSING_TOKENS - {"NA"} if column == "pais_residencia" else MISSING_TOKENS
    return stripped.mask(stripped.isin(markers))


def binary_values(series):
    numbers = parse_number(series)
    return numbers.where(numbers.isin([0, 1])).astype("Int8")


def summarize_numeric(values):
    observed = values.dropna()
    quantiles = observed.quantile([0.01, 0.50, 0.99])
    return {
        "count": len(observed),
        "minimum": observed.min() if len(observed) else np.nan,
        "p01": quantiles.iloc[0],
        "median": quantiles.iloc[1],
        "p99": quantiles.iloc[2],
        "maximum": observed.max() if len(observed) else np.nan,
    }


def write_parquet(frame, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    frame.to_parquet(path, index=False, engine="pyarrow", compression="zstd")


def partition_input(source, working, reports, chunk_size, columns):
    """Partition rows by valid calendar month and keep rejected source records."""
    months = set()
    row_counts = Counter()
    rejections_written = False
    next_record = 1
    for part, chunk in enumerate(pd.read_csv(
        source, dtype="string[pyarrow]", keep_default_na=False, chunksize=chunk_size,
    )):
        chunk[SOURCE_ROW] = np.arange(next_record, next_record + len(chunk), dtype=np.int64)
        next_record += len(chunk)
        dates = parse_date(chunk[SNAPSHOT_DATE])
        ids = parse_number(chunk[CUSTOMER].str.strip())
        valid_ids = (ids.between(1, np.iinfo(np.uint32).max) & ids.mod(1).eq(0)).fillna(False)
        valid_dates = dates.notna()
        invalid = ~(valid_ids & valid_dates)
        if invalid.any():
            rejected = chunk.loc[invalid].copy()
            rejected["invalid_snapshot_date"] = ~valid_dates.loc[invalid]
            rejected["invalid_customer_id"] = ~valid_ids.loc[invalid]
            write_parquet(rejected, reports / "invalid_keys" / f"part-{part:06d}.parquet")
            rejections_written = True
            for month, group in rejected.groupby(
                dates.loc[invalid].dt.to_period("M").astype("string").fillna("UNKNOWN_MONTH"),
                sort=False,
            ):
                both = group["invalid_snapshot_date"] & group["invalid_customer_id"]
                row_counts[(month, "invalid_both")] += int(both.sum())
                row_counts[(month, "invalid_date_only")] += int(
                    (group["invalid_snapshot_date"] & ~both).sum()
                )
                row_counts[(month, "invalid_customer_only")] += int(
                    (group["invalid_customer_id"] & ~both).sum()
                )

        kept = chunk.loc[~invalid].copy()
        kept["_customer_id"] = ids.loc[~invalid].astype("uint32")
        for month, group in kept.groupby(dates.loc[~invalid].dt.to_period("M"), sort=False):
            months.add(month)
            write_parquet(group, working / "raw" / str(month) / f"part-{part:06d}.parquet")

    if not rejections_written:
        empty = pd.DataFrame({column: pd.Series(dtype="string") for column in columns})
        empty[SOURCE_ROW] = pd.Series(dtype="int64")
        empty["invalid_snapshot_date"] = pd.Series(dtype=bool)
        empty["invalid_customer_id"] = pd.Series(dtype=bool)
        write_parquet(empty, reports / "invalid_keys" / "part-000000.parquet")
    if not months:
        raise ValueError("The CSV has no rows with a valid customer ID and snapshot date.")
    return sorted(months), row_counts, next_record - 1


def collapse_by_customer(data):
    """Keep the sole known value for each field or null it when known values disagree."""
    if data.index.is_unique:
        return data, pd.DataFrame()
    duplicate = data.index.duplicated(keep=False)
    grouped = data.loc[duplicate].groupby(level=0, sort=False)
    conflict = grouped.nunique(dropna=True).gt(1)
    merged = grouped.first().mask(conflict)
    return pd.concat([data.loc[~duplicate], merged]), conflict


def clean_month(raw, month, columns, products):
    clean_fields = [column for column in columns if column != CUSTOMER]
    duplicate_rows = raw["_customer_id"].duplicated(keep=False)
    source_duplicates = raw.loc[duplicate_rows].copy()
    exact_rows = raw.duplicated(subset=columns, keep="first")
    index = pd.Index(raw["_customer_id"].to_numpy(), name=CUSTOMER)
    cleaned = pd.DataFrame(index=index)
    quality = {}
    raw_distribution = []
    for column in clean_fields:
        values = normalize(raw[column], column)
        bad = pd.Series(False, index=raw.index)
        if column in DATE_FIELDS:
            converted = parse_date(values)
            bad = values.notna() & converted.isna()
        elif column in NUMERIC_FIELDS:
            numbers = parse_number(values)
            lower, upper = NUMERIC_RANGES[column]
            converted = numbers.where(numbers.between(lower, upper)).astype("Float64")
            bad = values.notna() & converted.isna()
            raw_distribution.append({
                MONTH: str(month), "column": column, "stage": "source_numeric",
                **summarize_numeric(numbers),
            })
        elif column == ACTIVITY or column in products:
            converted = binary_values(values)
            bad = values.notna() & converted.isna()
        else:
            converted = values
            if column in CODE_FIELDS:
                converted = converted.str.replace(r"^([0-9]+)\.0+$", r"\1", regex=True)
                converted = converted.str.replace(r"^0+(?=[0-9])", "", regex=True)
        cleaned[column] = converted.array
        quality[column] = {
            MONTH: str(month), "column": column,
            "missing_source": int(values.isna().sum()), "invalid_source": int(bad.sum()),
        }
        flag = {"age": "age_invalid", TENURE: "tenure_invalid", INCOME: "income_invalid"}.get(column)
        if flag:
            cleaned[flag] = bad.to_numpy(dtype=bool)

    # Measure observed source transitions with one unambiguous status per customer-product.
    source_status, _ = collapse_by_customer(cleaned[list(products)])
    retained = cleaned.iloc[np.flatnonzero(~exact_rows.to_numpy())]
    flags = {name: retained[name].groupby(level=0, sort=False).any()
             for name in ("age_invalid", "tenure_invalid", "income_invalid")}
    clean, conflicts = collapse_by_customer(retained[clean_fields])
    clean = clean.sort_index()
    for name, values in flags.items():
        clean[name] = values.reindex(clean.index).astype(bool)

    clean["income_missing"] = clean[INCOME].isna()
    clean[MONTH] = str(month)
    for column in clean_fields:
        quality[column]["missing_clean"] = int(clean[column].isna().sum())
        quality[column]["conflicting_customer_months"] = (
            int(conflicts[column].sum()) if column in conflicts else 0
        )
    quality[CUSTOMER] = {
        MONTH: str(month), "column": CUSTOMER, "missing_source": 0,
        "invalid_source": 0, "missing_clean": 0, "conflicting_customer_months": 0,
    }
    for column in NUMERIC_FIELDS:
        raw_distribution.append({
            MONTH: str(month), "column": column, "stage": "clean",
            **summarize_numeric(clean[column]),
        })

    fields = {}
    for customer, disagreement in conflicts.iterrows():
        columns_in_conflict = disagreement.index[disagreement]
        if len(columns_in_conflict):
            fields[customer] = ",".join(columns_in_conflict)
    source_duplicates[MONTH] = str(month)
    source_duplicates["exact_duplicate_removed"] = exact_rows.loc[duplicate_rows].to_numpy()
    source_duplicates["conflicting_fields"] = (
        source_duplicates["_customer_id"].map(fields).fillna("").astype("string")
    )

    if not clean.index.is_unique:
        raise ValueError(f"Duplicate customer-month keys remain in {month}.")
    for column in (*products, ACTIVITY):
        if not clean[column].dropna().isin([0, 1]).all():
            raise ValueError(f"Non-binary statuses remain in {column} for {month}.")
    for column, (lower, upper) in NUMERIC_RANGES.items():
        if not clean[column].dropna().between(lower, upper).all():
            raise ValueError(f"Out-of-range values remain in {column} for {month}.")

    return (
        clean.reset_index(), source_status.reset_index(), source_duplicates,
        list(quality.values()), raw_distribution,
        {
            MONTH: str(month), "valid_key_source_rows": len(raw), "clean_rows": len(clean),
            "exact_duplicate_rows_removed": int(exact_rows.sum()),
            "other_duplicate_rows_merged": len(retained) - len(clean),
            "customer_months_with_conflicts": len(fields),
        },
    )


def clean_snapshots(source, output, working, chunk_size):
    columns = pd.read_csv(source, nrows=0).columns.tolist()
    products = tuple(column for column in columns if column.startswith("ind_") and column.endswith("_ult1"))
    required = {CUSTOMER, ACTIVITY, "cod_prov", *DATE_FIELDS, *NUMERIC_FIELDS}
    if required.difference(columns) or not products:
        raise ValueError("Expected the labeled Santander schema and product indicators.")
    reports = output / "reports"
    months, rejected, read_rows = partition_input(source, working, reports, chunk_size, columns)
    row_audit, value_audit, distributions = [], [], []
    duplicate_output = reports / "duplicate_sources"
    duplicates_written = False
    for month in months:
        partition = working / "raw" / str(month)
        parts = sorted(partition.glob("*.parquet"))
        raw = pd.read_parquet(partition, engine="pyarrow").sort_values(SOURCE_ROW, ignore_index=True)
        clean, source_status, duplicates, quality, stats, counts = clean_month(
            raw, month, columns, products,
        )
        write_parquet(clean, output / "clean" / f"{month}.parquet")
        write_parquet(source_status, working / "source_status" / f"{month}.parquet")
        if not duplicates.empty:
            write_parquet(duplicates, duplicate_output / f"{month}.parquet")
            duplicates_written = True
        row_audit.append(counts)
        value_audit.extend(quality)
        distributions.extend(stats)
        for part in parts:
            part.unlink()
        partition.rmdir()

    if not duplicates_written:
        write_parquet(duplicates, duplicate_output / "empty.parquet")
    row_report = pd.DataFrame(row_audit).set_index(MONTH)
    for reason in ("invalid_customer_only", "invalid_date_only", "invalid_both"):
        counts = pd.Series({month: count for (month, key), count in rejected.items() if key == reason})
        row_report = row_report.join(counts.rename(reason), how="outer")
    row_report = row_report.fillna(0).astype("int64")
    reject_columns = ["invalid_customer_only", "invalid_date_only", "invalid_both"]
    row_report["rejected_key_rows"] = row_report[reject_columns].sum(axis=1)
    row_report["source_rows"] = row_report["valid_key_source_rows"] + row_report["rejected_key_rows"]
    accounted = (
        row_report["clean_rows"] + row_report["exact_duplicate_rows_removed"]
        + row_report["other_duplicate_rows_merged"] + row_report["rejected_key_rows"]
    )
    if row_report["source_rows"].sum() != read_rows or not accounted.equals(row_report["source_rows"]):
        raise ValueError("Clean, duplicate, and rejected rows do not reconcile with the source CSV.")
    row_report.sort_index().to_csv(reports / "row_reconciliation.csv")
    pd.DataFrame(value_audit).to_csv(reports / "cleaning_by_month.csv", index=False)
    pd.DataFrame(distributions).to_csv(reports / "numeric_distributions.csv", index=False)

    categorical = tuple(
        column for column in columns
        if column not in {CUSTOMER, ACTIVITY, *DATE_FIELDS, *NUMERIC_FIELDS, *products, *EXCLUDED_FEATURES}
    )
    return months, products, categorical
