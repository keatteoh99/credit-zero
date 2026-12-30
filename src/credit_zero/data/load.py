"""Load the Home Credit Default Risk tables and tag thin-file applicants."""

from pathlib import Path

import pandas as pd

RAW_DIR = Path(__file__).resolve().parents[3] / "data" / "raw"


def load_applications(raw_dir: Path = RAW_DIR) -> pd.DataFrame:
    """Main application table: one row per applicant, TARGET = 1 if they defaulted."""
    return pd.read_csv(raw_dir / "application_train.csv")


def load_applicant_ids(filename: str, raw_dir: Path = RAW_DIR) -> pd.Series:
    """Unique applicant IDs that appear in a history table (only reads the ID column)."""
    ids = pd.read_csv(raw_dir / filename, usecols=["SK_ID_CURR"])["SK_ID_CURR"]
    return pd.Series(ids.unique(), name="SK_ID_CURR")


def drop_post_application_rows(
    df: pd.DataFrame, date_columns: list[str], table_name: str
) -> pd.DataFrame:
    """Leakage guard: drop rows where any given date is after the application, and report how many.

    Home Credit dates are days relative to the application, so a value above 0 is in the future.
    Missing dates are kept.
    """
    is_future = (df[date_columns] > 0).any(axis=1)
    print(f"Leakage check [{table_name}]: removed {is_future.sum():,} of {len(df):,} rows")
    return df[~is_future]


def tag_thin_file(apps: pd.DataFrame, bureau_ids: pd.Series) -> pd.DataFrame:
    """Add `is_thin_file`: True when the applicant has no record in the credit bureau table."""
    out = apps.copy()
    out["is_thin_file"] = ~out["SK_ID_CURR"].isin(bureau_ids)
    return out
