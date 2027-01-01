"""Join all feature groups into one table with one row per applicant."""

from pathlib import Path

import pandas as pd
import pyarrow.parquet as pq

from credit_zero.data.load import RAW_DIR, load_applications
from credit_zero.data.schemas import (
    APPLICATION_SCHEMA,
    BUREAU_SCHEMA,
    FEATURE_SCHEMA,
    INSTALLMENTS_SCHEMA,
    DataValidationError,
    load_validated,
    soft_checks,
    validate,
)
from credit_zero.features.application import FAIRNESS_ONLY_COLUMNS, build_application_features
from credit_zero.features.bureau import build_bureau_features, load_bureau
from credit_zero.features.installments import build_installment_features, load_installments

FEATURES_PATH = RAW_DIR.parent / "processed" / "features.parquet"

# Columns in the table that must never be model inputs: the ID, the label, the reporting
# segment (has_bureau carries the same information) and the fairness-check columns.
NON_FEATURE_COLUMNS = ["SK_ID_CURR", "TARGET", "is_thin_file"] + FAIRNESS_ONLY_COLUMNS


def join_features(
    application: pd.DataFrame, bureau: pd.DataFrame, installments: pd.DataFrame
) -> pd.DataFrame:
    """Left-join on SK_ID_CURR, keeping every applicant exactly once."""
    out = application.merge(bureau, on="SK_ID_CURR", how="left", validate="one_to_one")
    out = out.merge(installments, on="SK_ID_CURR", how="left", validate="one_to_one")
    # No history: the flag is 0 and the aggregates stay missing.
    for flag in ["has_bureau", "has_repayment_history"]:
        out[flag] = out[flag].fillna(0).astype(int)
    # Thin-file = no usable bureau record, i.e. none left after the leakage check.
    out["is_thin_file"] = out["has_bureau"] == 0
    return out


def previous_row_count(path: Path) -> int | None:
    """Rows in the last saved table, or None if there is no readable one."""
    try:
        return pq.read_metadata(path).num_rows
    except (OSError, ValueError):  # no file yet, or a damaged one
        return None


def load_raw_tables(raw_dir: Path = RAW_DIR) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Load and validate the applications, bureau and instalments files."""
    apps = load_validated(
        raw_dir / "application_train.csv", APPLICATION_SCHEMA, load_applications
    )
    bureau = load_validated(raw_dir / "bureau.csv", BUREAU_SCHEMA, load_bureau)
    installments = load_validated(
        raw_dir / "installments_payments.csv", INSTALLMENTS_SCHEMA, load_installments
    )
    return apps, bureau, installments


def build_from_tables(
    apps: pd.DataFrame,
    bureau: pd.DataFrame,
    installments: pd.DataFrame,
    output_path: Path = FEATURES_PATH,
) -> pd.DataFrame:
    """Build the feature table, validate it, save it and return it.

    Nothing is saved if a check fails, so the last good table stays in place.
    """
    table = join_features(
        build_application_features(apps),
        build_bureau_features(bureau),
        build_installment_features(installments),
    )
    table = table.merge(
        apps[["SK_ID_CURR", "TARGET"]], on="SK_ID_CURR", how="left", validate="one_to_one"
    )

    validate(table, FEATURE_SCHEMA, "feature table")
    if len(table) != len(apps):
        raise DataValidationError(
            f"Validation failed for feature table:\n- {len(table):,} rows, but there are "
            f"{len(apps):,} applicants"
        )
    warnings = soft_checks(table, previous_row_count(output_path))
    for warning in warnings:
        print(f"WARNING: {warning}")
    if not warnings:
        print("Soft checks: no warnings")

    output_path.parent.mkdir(parents=True, exist_ok=True)
    table.to_parquet(output_path, index=False)
    return table


def build_feature_table(
    raw_dir: Path = RAW_DIR, output_path: Path = FEATURES_PATH
) -> pd.DataFrame:
    """Both steps: load and validate the raw files, then build the table."""
    return build_from_tables(*load_raw_tables(raw_dir), output_path)
