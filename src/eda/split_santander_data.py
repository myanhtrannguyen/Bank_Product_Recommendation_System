"""Split the labeled Santander dataset by monthly snapshot date."""

import argparse
import csv
from contextlib import ExitStack
from datetime import date
from pathlib import Path
from tempfile import TemporaryDirectory


DATA_DIR = Path(__file__).resolve().parents[2] / "data" / "SantanderProductRecommendation"
SOURCE_CSV = DATA_DIR / "train_ver2.csv"
DEFAULT_OUTPUT_DIR = DATA_DIR / "temporal_split"
SPLIT_BY_MONTH = {
    (2016, 2): "valid",
    (2016, 3): "valid",
    (2016, 4): "valid",
    (2016, 5): "test",
}
OUTPUT_FILES = {"train": "train.csv", "valid": "valid.csv", "test": "test.csv"}


def split_dataset(output_dir: Path = DEFAULT_OUTPUT_DIR) -> dict[str, int]:
    """Write all rows and columns to the designated split CSVs."""
    if output_dir.exists():
        raise FileExistsError(
            f"Output directory already exists at {output_dir}. "
            "Use --output-dir to choose a different destination."
        )

    row_counts = dict.fromkeys(OUTPUT_FILES, 0)
    seen_months = set()
    with SOURCE_CSV.open(encoding="utf-8-sig", newline="") as source:
        reader = csv.reader(source)
        header = next(reader, [])
        if header.count("fecha_dato") != 1:
            raise ValueError("The source CSV must contain exactly one fecha_dato column.")
        date_index = header.index("fecha_dato")

        output_dir.parent.mkdir(parents=True, exist_ok=True)
        # Publish all three files together after the full source has been read.
        with TemporaryDirectory(dir=output_dir.parent, prefix=".santander-split-") as temp_dir:
            staging_dir = Path(temp_dir) / "splits"
            staging_dir.mkdir()
            with ExitStack() as files:
                writers = {
                    split: csv.writer(
                        files.enter_context(
                            (staging_dir / filename).open("w", encoding="utf-8", newline="")
                        )
                    )
                    for split, filename in OUTPUT_FILES.items()
                }
                for writer in writers.values():
                    writer.writerow(header)

                for row in reader:
                    if len(row) != len(header):
                        raise ValueError(f"Unexpected column count at CSV line {reader.line_num}.")
                    try:
                        snapshot_date = date.fromisoformat(row[date_index].strip())
                    except ValueError as error:
                        raise ValueError(f"Invalid fecha_dato at CSV line {reader.line_num}.") from error

                    month = (snapshot_date.year, snapshot_date.month)
                    seen_months.add(month)
                    split = SPLIT_BY_MONTH.get(month, "train")
                    writers[split].writerow(row)
                    row_counts[split] += 1

            missing_months = SPLIT_BY_MONTH.keys() - seen_months
            if missing_months:
                months = ", ".join(
                    f"{year:04d}-{month:02d}" for year, month in sorted(missing_months)
                )
                raise ValueError(f"The source CSV is missing required snapshot months ({months}).")
            staging_dir.rename(output_dir)

    return row_counts


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=DEFAULT_OUTPUT_DIR,
        help="Destination for train.csv, valid.csv, and test.csv.",
    )
    args = parser.parse_args()
    output_dir = args.output_dir.expanduser()
    row_counts = split_dataset(output_dir)
    for split, filename in OUTPUT_FILES.items():
        print(f"{output_dir / filename} ({row_counts[split]:,} rows)")


if __name__ == "__main__":
    main()
