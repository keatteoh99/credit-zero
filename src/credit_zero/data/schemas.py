"""Data checks for the feature build: what the raw files and the feature table must look like.

Hard rules (the schemas) stop the build. Soft checks only print warnings.
"""

from collections.abc import Callable
from pathlib import Path

import numpy as np
import pandas as pd
import pandera.pandas as pa

from credit_zero.features.application import NOT_EMPLOYED_CODE


class DataValidationError(ValueError):
    """The data breaks a hard rule, so the build must stop."""


# ---------- building blocks ----------


def number(rule: str, test: Callable, nullable: bool = False, unique: bool = False) -> pa.Column:
    """A numeric column where every known value is finite and passes `test`."""
    return pa.Column(
        checks=[
            pa.Check(pd.api.types.is_numeric_dtype, error="must be a number"),
            pa.Check(lambda s: ~np.isinf(s), error="must be finite"),
            pa.Check(test, error=rule),
        ],
        nullable=nullable,
        unique=unique,
    )


def above_0(**options) -> pa.Column:
    return number("must be above 0", lambda s: s > 0, **options)


def at_least_0(**options) -> pa.Column:
    return number("must be 0 or more", lambda s: s >= 0, **options)


def at_least_1(**options) -> pa.Column:
    return number("must be 1 or more", lambda s: s >= 1, **options)


def at_most_0(**options) -> pa.Column:
    return number("must be 0 or less", lambda s: s <= 0, **options)


def any_number(**options) -> pa.Column:
    return number("must be a number", lambda s: s.notna(), **options)


def share(**options) -> pa.Column:
    return number("must be between 0 and 1", lambda s: s.between(0, 1), **options)


def flag() -> pa.Column:
    return number("must be 0 or 1", lambda s: s.isin([0, 1]))


def category(values: list[str]) -> pa.Column:
    return pa.Column(checks=pa.Check.isin(values, error=f"must be one of {values}"))


# ---------- allowed categories ----------
# Exactly the values in the training data, including the odd ones (XNA, Unknown). This strictness
# is for training only: when scoring, an unknown category must lead to a referral, not a crash.

CATEGORIES = {
    "NAME_CONTRACT_TYPE": ["Cash loans", "Revolving loans"],
    "NAME_INCOME_TYPE": [
        "Working",
        "Commercial associate",
        "Pensioner",
        "State servant",
        "Unemployed",
        "Student",
        "Businessman",
        "Maternity leave",
    ],
    "NAME_EDUCATION_TYPE": [
        "Secondary / secondary special",
        "Higher education",
        "Incomplete higher",
        "Lower secondary",
        "Academic degree",
    ],
    "NAME_HOUSING_TYPE": [
        "House / apartment",
        "With parents",
        "Municipal apartment",
        "Rented apartment",
        "Office apartment",
        "Co-op apartment",
    ],
    "NAME_FAMILY_STATUS": [
        "Married",
        "Single / not married",
        "Civil marriage",
        "Separated",
        "Widow",
        "Unknown",
    ],
    "CODE_GENDER": ["F", "M", "XNA"],
}

# Used unchanged from the application form, so the rules are the same before and after the build.
SHARED_COLUMNS = {
    "SK_ID_CURR": above_0(unique=True),
    "TARGET": flag(),
    "AMT_CREDIT": above_0(),
    "AMT_INCOME_TOTAL": above_0(),
    "REGION_RATING_CLIENT": number("must be 1, 2 or 3", lambda s: s.isin([1, 2, 3])),
    "EXT_SOURCE_1": share(nullable=True),
    "EXT_SOURCE_2": share(nullable=True),
    "EXT_SOURCE_3": share(nullable=True),
    **{name: category(values) for name, values in CATEGORIES.items()},
}


# ---------- raw files ----------
# Only the columns we use are checked. Other columns are ignored.

APPLICATION_SCHEMA = pa.DataFrameSchema(
    {
        **SHARED_COLUMNS,
        "AMT_ANNUITY": above_0(nullable=True),
        "AMT_GOODS_PRICE": above_0(nullable=True),
        "CNT_FAM_MEMBERS": at_least_1(nullable=True),
        "DAYS_BIRTH": number(
            "must give an age from 18 to 100 years", lambda s: (-s / 365.25).between(18, 100)
        ),
        "DAYS_EMPLOYED": number(
            f"must be 0 or less, or {NOT_EMPLOYED_CODE} (not employed)",
            lambda s: (s <= 0) | (s == NOT_EMPLOYED_CODE),
        ),
        "FLAG_OWN_CAR": category(["Y", "N"]),
        "FLAG_OWN_REALTY": category(["Y", "N"]),
    }
)

BUREAU_SCHEMA = pa.DataFrameSchema(
    {
        "SK_ID_CURR": above_0(),
        "CREDIT_ACTIVE": category(["Closed", "Active", "Sold", "Bad debt"]),
        "DAYS_CREDIT": at_most_0(),
        # Can be after the application (above 0): the leakage guard removes those rows later.
        "DAYS_CREDIT_UPDATE": any_number(),
        "CREDIT_DAY_OVERDUE": at_least_0(),
        "AMT_CREDIT_MAX_OVERDUE": at_least_0(nullable=True),
        "AMT_CREDIT_SUM": at_least_0(nullable=True),
        # Can be negative (the customer overpaid): the feature code sets those to 0 later.
        "AMT_CREDIT_SUM_DEBT": any_number(nullable=True),
    }
)

INSTALLMENTS_SCHEMA = pa.DataFrameSchema(
    {
        "SK_ID_CURR": above_0(),
        "SK_ID_PREV": above_0(),
        "NUM_INSTALMENT_VERSION": at_least_0(),
        "NUM_INSTALMENT_NUMBER": at_least_1(),
        "DAYS_INSTALMENT": at_most_0(),
        # Missing payment day and amount: the instalment was never paid.
        "DAYS_ENTRY_PAYMENT": at_most_0(nullable=True),
        "AMT_INSTALMENT": at_least_0(),
        "AMT_PAYMENT": at_least_0(nullable=True),
    }
)


# ---------- feature table ----------


def missing_without_history(prefix: str, has_flag: str) -> pa.Check:
    """No history must show as missing values, not as zeros."""

    def test(table: pd.DataFrame) -> bool:
        history = table.loc[table[has_flag] == 0, [c for c in table if c.startswith(prefix)]]
        return bool(history.isna().all(axis=None))

    return pa.Check(test, error=f"{prefix}* columns must be missing when {has_flag} is 0")


FEATURE_SCHEMA = pa.DataFrameSchema(
    {
        **SHARED_COLUMNS,
        "age_years": number("must be from 18 to 100", lambda s: s.between(18, 100)),
        "is_not_employed": flag(),
        "employment_years": at_least_0(nullable=True),
        # Ratios have no upper limit: real debts and repayments can exceed credit and income.
        "credit_to_income": at_least_0(),
        "annuity_to_income": at_least_0(nullable=True),
        "credit_to_goods": at_least_0(nullable=True),
        "income_per_family_member": at_least_0(nullable=True),
        "ext_source_missing_count": number(
            "must be 0, 1, 2 or 3", lambda s: s.isin([0, 1, 2, 3])
        ),
        "owns_car": flag(),
        "owns_realty": flag(),
        "bureau_loan_count": at_least_1(nullable=True),
        "bureau_active_count": at_least_0(nullable=True),
        "bureau_closed_count": at_least_0(nullable=True),
        "bureau_credit_total": at_least_0(nullable=True),
        "bureau_credit_mean": at_least_0(nullable=True),
        "bureau_max_days_overdue": at_least_0(nullable=True),
        "bureau_overdue_known_count": at_least_0(nullable=True),
        "bureau_ever_overdue_share": share(nullable=True),
        "bureau_days_since_last_credit": at_least_0(nullable=True),
        "bureau_debt_total": at_least_0(nullable=True),
        "bureau_debt_to_credit": at_least_0(nullable=True),
        "has_bureau": flag(),
        "inst_count": at_least_1(nullable=True),
        "inst_loan_count": at_least_1(nullable=True),
        "inst_late_share": share(nullable=True),
        "inst_days_late_mean": at_least_0(nullable=True),
        "inst_days_late_max": at_least_0(nullable=True),
        "inst_underpaid_share": share(nullable=True),
        "inst_late_share_12m": share(nullable=True),
        "has_repayment_history": flag(),
        "is_thin_file": pa.Column(bool),
    },
    checks=[
        pa.Check(
            lambda t: bool((t["is_thin_file"] == (t["has_bureau"] == 0)).all()),
            error="is_thin_file must be True exactly when has_bureau is 0",
        ),
        missing_without_history("bureau_", "has_bureau"),
        missing_without_history("inst_", "has_repayment_history"),
    ],
    strict=True,  # exactly these columns: nothing missing, nothing extra
)


# ---------- running the checks ----------


def _describe(error: pa.errors.SchemaError) -> str:
    """One pandera error as 'COLUMN: rule (rows, examples)'."""
    reason = error.reason_code.name
    cases = error.failure_cases
    if reason == "COLUMN_NOT_IN_DATAFRAME":
        return f"{cases}: column is missing"
    if reason == "COLUMN_NOT_IN_SCHEMA":
        return f"{cases}: unexpected column"

    if reason == "SERIES_CONTAINS_DUPLICATES":
        rule = "must be unique"
    elif reason == "SERIES_CONTAINS_NULLS":
        rule = "must not be missing"
    elif reason == "WRONG_DATATYPE":
        rule = f"wrong type ({cases})"
    else:
        rule = error.check.error

    name = f"{error.schema.name}: " if error.schema.name else ""
    if not isinstance(cases, pd.DataFrame):
        return f"{name}{rule}"
    examples = ", ".join(str(v) for v in cases["failure_case"].dropna().unique()[:3])
    return f"{name}{rule} ({len(cases):,} rows{', e.g. ' + examples if examples else ''})"


def validate(df: pd.DataFrame, schema: pa.DataFrameSchema, name: str) -> None:
    """Check every rule, and stop with the full list of problems if any fails."""
    try:
        # lazy: collect all problems. inplace: do not copy the table (no rule changes the data).
        schema.validate(df, lazy=True, inplace=True)
    except pa.errors.SchemaErrors as exc:
        # A check can also crash, e.g. text > 0. That follows from a wrong type or a missing
        # column, which has its own line, so crashes are only listed if nothing else is.
        crashed = [e for e in exc.schema_errors if e.reason_code.name == "CHECK_ERROR"]
        problems = [e for e in exc.schema_errors if e not in crashed] or crashed
        lines = "\n".join(f"- {_describe(e)}" for e in problems)
        raise DataValidationError(f"Validation failed for {name}:\n{lines}") from None
    print(f"Validated {name}: {len(df):,} rows")


def load_validated(path: Path, schema: pa.DataFrameSchema, load: Callable) -> pd.DataFrame:
    """Load a raw file with `load(folder)` and validate it.

    Column names are checked first, because pandas stops with an unclear error if one is missing.
    """
    header = pd.read_csv(path, nrows=0).columns
    missing = [c for c in schema.columns if c not in header]
    if missing:
        lines = "\n".join(f"- {c}: column is missing" for c in missing)
        raise DataValidationError(f"Validation failed for {path.name}:\n{lines}")
    try:
        df = load(path.parent)
    except ValueError as exc:  # a value does not fit the column type; pandas names the column
        raise DataValidationError(f"Validation failed for {path.name}:\n- {exc}") from exc
    validate(df, schema, path.name)
    return df


# ---------- soft checks ----------

DEFAULT_RATE_RANGE = (0.06, 0.10)
THIN_FILE_RANGE = (0.10, 0.20)
MAX_ROW_CHANGE = 0.10


def soft_checks(table: pd.DataFrame, previous_rows: int | None = None) -> list[str]:
    """Warnings for a table that is valid but looks different from what we expect."""
    warnings = []
    for label, value, (low, high) in [
        ("default rate", table["TARGET"].mean(), DEFAULT_RATE_RANGE),
        ("thin-file share", table["is_thin_file"].mean(), THIN_FILE_RANGE),
    ]:
        if not low <= value <= high:
            warnings.append(f"{label} is {value:.1%}, expected {low:.0%} to {high:.0%}")

    if previous_rows:
        change = len(table) / previous_rows - 1
        if abs(change) > MAX_ROW_CHANGE:
            warnings.append(
                f"row count changed by {change:+.1%} since the last build "
                f"({previous_rows:,} to {len(table):,})"
            )
    return warnings
