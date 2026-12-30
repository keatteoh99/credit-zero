"""Repayment features from earlier Home Credit loans (installments_payments.csv)."""

from pathlib import Path

import pandas as pd

from credit_zero.data.load import RAW_DIR, drop_post_application_rows

# The file is about 700 MB, so use the smallest type that holds each column exactly.
DTYPES = {
    "SK_ID_CURR": "int32",
    "SK_ID_PREV": "int32",
    "NUM_INSTALMENT_VERSION": "float32",
    "NUM_INSTALMENT_NUMBER": "int16",
    "DAYS_INSTALMENT": "float32",
    "DAYS_ENTRY_PAYMENT": "float32",
    "AMT_INSTALMENT": "float64",
    "AMT_PAYMENT": "float64",
}

# One instalment = one loan + instalment number + version of the payment plan.
INSTALMENT_KEY = ["SK_ID_PREV", "NUM_INSTALMENT_NUMBER", "NUM_INSTALMENT_VERSION"]

RECENT_DAYS = 365
AMOUNT_TOLERANCE = 0.01  # ignore rounding differences when comparing amounts


def load_installments(raw_dir: Path = RAW_DIR) -> pd.DataFrame:
    return pd.read_csv(
        raw_dir / "installments_payments.csv",
        usecols=list(DTYPES),
        dtype=DTYPES,
        engine="pyarrow",
    )


def combine_part_payments(payments: pd.DataFrame) -> pd.DataFrame:
    """One row per instalment: an instalment paid in several parts has several raw rows."""
    out = (
        payments.groupby(INSTALMENT_KEY, sort=False)
        .agg(
            SK_ID_CURR=("SK_ID_CURR", "first"),
            due_day=("DAYS_INSTALMENT", "first"),
            last_due_day=("DAYS_INSTALMENT", "max"),
            first_due_day=("DAYS_INSTALMENT", "min"),
            last_paid_day=("DAYS_ENTRY_PAYMENT", "max"),
            amount_due=("AMT_INSTALMENT", "max"),
            min_amount_due=("AMT_INSTALMENT", "min"),
            amount_paid=("AMT_PAYMENT", "sum"),
        )
        .reset_index()
    )
    if out.duplicated(INSTALMENT_KEY).any():
        raise ValueError(f"{INSTALMENT_KEY} is not unique after grouping")
    # If the key mixed up different instalments, their due dates or amounts would disagree.
    same_date = out["first_due_day"] == out["last_due_day"]
    same_amount = out["min_amount_due"] == out["amount_due"]
    if not (same_date & same_amount).all():
        raise ValueError(f"{INSTALMENT_KEY} groups rows with different due dates or amounts")
    return out.drop(columns=["first_due_day", "last_due_day", "min_amount_due"])


def build_installment_features(payments: pd.DataFrame) -> pd.DataFrame:
    """Aggregate instalments to one row per applicant.

    Applicants without instalments are not in the result; build.py gives them
    has_repayment_history = 0.
    """
    payments = drop_post_application_rows(
        payments, ["DAYS_INSTALMENT", "DAYS_ENTRY_PAYMENT"], "installments"
    )
    inst = combine_part_payments(payments)

    # Every instalment was due before the application, so one with no payment at all is late.
    # How late is unknown, so its days_late stays missing.
    never_paid = inst["last_paid_day"].isna()
    inst["days_late"] = (inst["last_paid_day"] - inst["due_day"]).clip(lower=0)
    inst["is_late"] = ((inst["days_late"] > 0) | never_paid).astype(float)
    inst["is_underpaid"] = inst["amount_paid"] < inst["amount_due"] - AMOUNT_TOLERANCE
    # Missing outside the recent window, so the mean only uses recent instalments.
    inst["is_late_recent"] = inst["is_late"].where(inst["due_day"] >= -RECENT_DAYS)

    out = inst.groupby("SK_ID_CURR").agg(
        inst_count=("is_late", "size"),
        inst_loan_count=("SK_ID_PREV", "nunique"),
        inst_late_share=("is_late", "mean"),
        inst_days_late_mean=("days_late", "mean"),
        inst_days_late_max=("days_late", "max"),
        inst_underpaid_share=("is_underpaid", "mean"),
        inst_late_share_12m=("is_late_recent", "mean"),
    )
    out["has_repayment_history"] = 1
    return out.reset_index()
