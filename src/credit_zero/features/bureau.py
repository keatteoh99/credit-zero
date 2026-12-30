"""Features from the credit bureau table (bureau.csv): many loans per applicant -> one row."""

from pathlib import Path

import pandas as pd

from credit_zero.data.load import RAW_DIR, drop_post_application_rows

COLUMNS = [
    "SK_ID_CURR",
    "CREDIT_ACTIVE",
    "DAYS_CREDIT",
    "DAYS_CREDIT_UPDATE",
    "CREDIT_DAY_OVERDUE",
    "AMT_CREDIT_MAX_OVERDUE",
    "AMT_CREDIT_SUM",
    "AMT_CREDIT_SUM_DEBT",
]


def load_bureau(raw_dir: Path = RAW_DIR) -> pd.DataFrame:
    return pd.read_csv(raw_dir / "bureau.csv", usecols=COLUMNS)


def build_bureau_features(bureau: pd.DataFrame) -> pd.DataFrame:
    """Aggregate bureau loans to one row per applicant.

    Applicants without bureau loans are not in the result; build.py gives them has_bureau = 0.
    """
    # DAYS_CREDIT_UPDATE > 0 means the record was refreshed after the application, so its
    # balances and overdue amounts may describe things the lender could not have known.
    loans = drop_post_application_rows(bureau, ["DAYS_CREDIT", "DAYS_CREDIT_UPDATE"], "bureau")

    # A negative debt means the customer overpaid: they owe nothing.
    debt = loans["AMT_CREDIT_SUM_DEBT"].clip(lower=0)
    max_overdue = loans["AMT_CREDIT_MAX_OVERDUE"]
    overdue_known = max_overdue.notna()

    loans = loans.assign(
        is_active=loans["CREDIT_ACTIVE"] == "Active",
        is_closed=loans["CREDIT_ACTIVE"] == "Closed",
        debt=debt,
        # Credit of loans with a known debt, so the ratio compares like with like.
        credit_with_known_debt=loans["AMT_CREDIT_SUM"].where(debt.notna()),
        overdue_known=overdue_known,
        # 1 / 0 where known, missing where unknown, so the mean skips unknown loans.
        ever_overdue=(max_overdue > 0).astype(float).where(overdue_known),
    )

    by_applicant = loans.groupby("SK_ID_CURR")
    out = by_applicant.agg(
        bureau_loan_count=("CREDIT_ACTIVE", "size"),
        bureau_active_count=("is_active", "sum"),
        bureau_closed_count=("is_closed", "sum"),
        bureau_credit_total=("AMT_CREDIT_SUM", "sum"),
        bureau_credit_mean=("AMT_CREDIT_SUM", "mean"),
        bureau_max_days_overdue=("CREDIT_DAY_OVERDUE", "max"),
        bureau_overdue_known_count=("overdue_known", "sum"),
        bureau_ever_overdue_share=("ever_overdue", "mean"),
        bureau_days_since_last_credit=("DAYS_CREDIT", "max"),
    )
    out["bureau_days_since_last_credit"] *= -1

    # min_count=1: if every value is missing, the total is missing rather than 0.
    out["bureau_debt_total"] = by_applicant["debt"].sum(min_count=1)
    credit_with_known_debt = by_applicant["credit_with_known_debt"].sum(min_count=1)
    out["bureau_debt_to_credit"] = out["bureau_debt_total"] / credit_with_known_debt.where(
        credit_with_known_debt > 0
    )

    out["has_bureau"] = 1
    return out.reset_index()
