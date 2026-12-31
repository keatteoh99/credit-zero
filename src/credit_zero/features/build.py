"""Join all feature groups into one table with one row per applicant."""

from pathlib import Path

import pandas as pd

from credit_zero.data.load import RAW_DIR, load_applications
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


def build_feature_table(
    raw_dir: Path = RAW_DIR, output_path: Path = FEATURES_PATH
) -> pd.DataFrame:
    """Build the full feature table, save it as parquet and return it."""
    apps = load_applications(raw_dir)
    table = join_features(
        build_application_features(apps),
        build_bureau_features(load_bureau(raw_dir)),
        build_installment_features(load_installments(raw_dir)),
    )
    table = table.merge(
        apps[["SK_ID_CURR", "TARGET"]], on="SK_ID_CURR", how="left", validate="one_to_one"
    )

    output_path.parent.mkdir(parents=True, exist_ok=True)
    table.to_parquet(output_path, index=False)
    return table
