"""Build data/processed/features.parquet from the raw Home Credit files and summarise it."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from credit_zero.data.schemas import DataValidationError
from credit_zero.features.build import (
    FEATURES_PATH,
    NON_FEATURE_COLUMNS,
    build_feature_table,
)


def main() -> None:
    try:
        table = build_feature_table()
    except DataValidationError as exc:
        sys.exit(str(exc))

    print(f"\nSaved {FEATURES_PATH}")
    print(f"Rows:    {len(table):,}")
    n_features = table.shape[1] - len(NON_FEATURE_COLUMNS)
    print(f"Columns: {table.shape[1]} ({n_features} model features)")
    print(f"Thin-file applicants: {table['is_thin_file'].sum():,}")

    history_columns = [
        c for c in table.columns if c.startswith(("bureau_", "inst_", "has_"))
    ]
    segment = table["is_thin_file"].map({True: "thin-file", False: "with history"})
    missing = table[history_columns].isna().groupby(segment).mean().T
    missing.insert(0, "overall", table[history_columns].isna().mean())
    print("\nShare of missing values:")
    print(missing.map("{:.2%}".format).to_string())


if __name__ == "__main__":
    main()
