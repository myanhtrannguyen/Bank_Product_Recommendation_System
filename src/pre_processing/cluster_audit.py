"""Audit missingness from fitted cluster assignments on clean Santander values.

Run python -m src.pre_processing.cluster_audit --assignments path/to/clusters.csv.
The assignment CSV requires ncodpers, snapshot_month (YYYY-MM), and cluster.
"""

import argparse
from pathlib import Path

import pandas as pd

from .panel import audit_cluster_missingness, read_cluster_assignments
from .preprocess import DATA_DIR


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--assignments", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, default=DATA_DIR / "preprocessed")
    args = parser.parse_args()
    output = args.output_dir.expanduser()
    clean = output / "clean"
    months = [pd.Period(path.stem, freq="M") for path in sorted(clean.glob("*.parquet"))]
    if not months:
        raise FileNotFoundError(f"No clean monthly snapshots were found under {clean}.")
    assignments = read_cluster_assignments(args.assignments.expanduser())
    audit_cluster_missingness(assignments, output, months)
    print(output / "reports" / "cluster_missingness.csv")


if __name__ == "__main__":
    main()
