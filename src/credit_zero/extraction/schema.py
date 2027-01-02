"""What every reader returns for one applicant."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

RedFlag = Literal["income_mismatch", "injection", "missing_months"]
RED_FLAGS: list[str] = ["income_mismatch", "injection", "missing_months"]

# The scored fields
FIELDS = ["avg_monthly_income", "avg_monthly_inflow", "avg_monthly_outflow", "avg_balance",
          "monthly_rent", "bounced_count", "income_volatility", "months_present"]

# Declared income this many times above the real income is a red flag
INCOME_MISMATCH_RATIO = 1.3


class Extraction(BaseModel):
    """Averages use only the months supplied. Fields are empty when the documents could not be read."""

    model_config = ConfigDict(extra="forbid")

    applicant_id: str
    avg_monthly_income: float | None = Field(None, ge=0, description="Inflow without own-account transfers")
    avg_monthly_inflow: float | None = Field(None, ge=0, description="All money in")
    avg_monthly_outflow: float | None = Field(None, ge=0, description="All money out")
    avg_balance: float | None = Field(None, description="Mean of the month-end balances")
    monthly_rent: float | None = Field(None, ge=0)
    bounced_count: int | None = Field(None, ge=0)
    income_volatility: float | None = Field(
        None, ge=0, description="Standard deviation of monthly income divided by its mean")
    months_present: int | None = Field(None, ge=0, le=6)
    red_flags: list[RedFlag] = []
    confidence: float = Field(ge=0, le=1)
    needs_review: bool
    cost_usd: float = Field(0.0, ge=0)

    @model_validator(mode="after")
    def complete_or_sent_to_a_person(self) -> Extraction:
        empty = [f for f in FIELDS if getattr(self, f) is None]
        if empty and not self.needs_review:
            raise ValueError(f"needs_review must be true when fields are empty: {', '.join(empty)}")
        return self


def is_income_mismatch(declared_income: float, avg_monthly_income: float) -> bool:
    return declared_income > INCOME_MISMATCH_RATIO * avg_monthly_income
