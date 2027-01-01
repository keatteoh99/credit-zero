"""What the API accepts and returns. Anything that does not fit gets a 422 error."""

from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field

MAX_BATCH = 1000

# NaN and infinity are not valid JSON numbers, so they are refused. A missing value is null.
Number = Annotated[float, Field(allow_inf_nan=False)]


class Applicant(BaseModel):
    """The 40 model features of one applicant, as the feature build makes them.

    Every field must be present. null is allowed only where the training data has gaps.
    Gender and family status are not accepted, because the model must not use them.
    """

    # strict: "5" is not a number. forbid: a misspelt or unexpected field is an error.
    model_config = ConfigDict(strict=True, extra="forbid")

    # Application form
    AMT_CREDIT: Number
    AMT_INCOME_TOTAL: Number
    NAME_CONTRACT_TYPE: str
    NAME_INCOME_TYPE: str
    NAME_EDUCATION_TYPE: str
    NAME_HOUSING_TYPE: str
    REGION_RATING_CLIENT: int
    EXT_SOURCE_1: Number | None
    EXT_SOURCE_2: Number | None
    EXT_SOURCE_3: Number | None
    age_years: Number
    is_not_employed: int
    employment_years: Number | None
    credit_to_income: Number
    annuity_to_income: Number | None
    credit_to_goods: Number | None
    income_per_family_member: Number | None
    ext_source_missing_count: int
    owns_car: int
    owns_realty: int

    # Credit bureau (all null when has_bureau is 0)
    bureau_loan_count: Number | None
    bureau_active_count: Number | None
    bureau_closed_count: Number | None
    bureau_credit_total: Number | None
    bureau_credit_mean: Number | None
    bureau_max_days_overdue: Number | None
    bureau_overdue_known_count: Number | None
    bureau_ever_overdue_share: Number | None
    bureau_days_since_last_credit: Number | None
    bureau_debt_total: Number | None
    bureau_debt_to_credit: Number | None
    has_bureau: int

    # Repayment of earlier loans (all null when has_repayment_history is 0)
    inst_count: Number | None
    inst_loan_count: Number | None
    inst_late_share: Number | None
    inst_days_late_mean: Number | None
    inst_days_late_max: Number | None
    inst_underpaid_share: Number | None
    inst_late_share_12m: Number | None
    has_repayment_history: int


class Batch(BaseModel):
    model_config = ConfigDict(extra="forbid")

    applicants: list[Applicant] = Field(min_length=1, max_length=MAX_BATCH)


class Decision(BaseModel):
    """pd and suggested_limit are null if the model cannot be trusted for this applicant."""

    pd: float | None
    decision: Literal["approve", "refer", "decline"]
    suggested_limit: float | None
    reasons: list[str]
    model_version: str


class BatchDecisions(BaseModel):
    results: list[Decision]


class Health(BaseModel):
    status: Literal["ok"]
    model_version: str
    model_commit: str
