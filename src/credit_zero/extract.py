"""Document extraction: bank statement text -> structured cash-flow facts.

THIS IS A STAND-IN for the Phase 3 LLM agent (LangGraph + an LLM with structured output).
It is a rule-based parser that understands two bank layouts. It deliberately does NOT
understand the third, scanned-style layout, so the demo shows two things a real agent
must handle:

1. measuring accuracy against ground truth, and
2. sending low-confidence documents to a human instead of guessing.

The interface (text in, `Extraction` out) is the same one the LLM agent will implement.
"""

from __future__ import annotations

import re
from dataclasses import asdict, dataclass

import numpy as np
import pandas as pd

LAYOUT_A = re.compile(
    r"^(\d{4}-\d{2})-\d{2} \| (.+?) \| ([\d,]*\.?\d*) \| ([\d,]*\.?\d*) \| (-?[\d,]+\.\d{2})$")
LAYOUT_B = re.compile(
    r"^\d{2}/(\d{2})/(\d{4})\s+(.+?)\s+([\d,]+\.\d{2}) (CR|DR)\s+(-?[\d,]+\.\d{2})$")
RENT_WORDS = ("SEWA", "RENT")
BOUNCE_WORDS = ("RETURNED ITEM", "INSUFFICIENT FUNDS")
MIN_CONFIDENCE = 0.8
INCOME_MISMATCH_RATIO = 1.3


@dataclass
class Extraction:
    applicant_id: str
    avg_monthly_inflow: float
    avg_monthly_outflow: float
    avg_balance: float
    monthly_rent: float
    bounced_count: float
    inflow_volatility: float
    confidence: float
    needs_review: bool


def _num(s: str) -> float:
    return float(s.replace(",", "")) if s else 0.0


def extract_statement(applicant_id: str, text: str) -> Extraction:
    rows = []  # (month, description, credit, debit, balance)
    body = [ln for ln in text.splitlines()[2:] if ln.strip() and not ln.startswith(("DATE", "TARIKH", "PERIOD"))]
    for line in body:
        if m := LAYOUT_A.match(line):
            month, desc, debit, credit, bal = m.groups()
            rows.append((month, desc, _num(credit), _num(debit), _num(bal)))
        elif m := LAYOUT_B.match(line):
            mm, yyyy, desc, amt, side, bal = m.groups()
            a = _num(amt)
            rows.append((f"{yyyy}-{mm}", desc, a if side == "CR" else 0.0, a if side == "DR" else 0.0, _num(bal)))

    confidence = len(rows) / max(len(body), 1)
    if confidence < MIN_CONFIDENCE:
        nan = float("nan")
        return Extraction(applicant_id, nan, nan, nan, nan, nan, nan, round(confidence, 3), True)

    df = pd.DataFrame(rows, columns=["month", "desc", "credit", "debit", "balance"])
    by_month = df.groupby("month")
    inflow = by_month["credit"].sum()
    rent_lines = df[df["desc"].str.contains("|".join(RENT_WORDS))]
    return Extraction(
        applicant_id=applicant_id,
        avg_monthly_inflow=float(inflow.mean()),
        avg_monthly_outflow=float(by_month["debit"].sum().mean()),
        avg_balance=float(df["balance"].mean()),
        monthly_rent=float(rent_lines.groupby("month")["debit"].sum().mean()) if len(rent_lines) else 0.0,
        bounced_count=float(df["desc"].str.contains("|".join(BOUNCE_WORDS)).sum()),
        inflow_volatility=float(inflow.std(ddof=0) / inflow.mean()),
        confidence=round(confidence, 3),
        needs_review=False,
    )


def extract_all(texts: dict[str, str]) -> pd.DataFrame:
    return pd.DataFrame([asdict(extract_statement(k, v)) for k, v in texts.items()])


def income_red_flag(declared_income: pd.Series, extracted_inflow: pd.Series) -> pd.Series:
    """Declared income is far above what actually arrives in the account."""
    return declared_income > INCOME_MISMATCH_RATIO * extracted_inflow


def evaluate_extraction(extracted: pd.DataFrame, truth: pd.DataFrame, tolerance: float = 0.02) -> dict:
    """Field-level accuracy against ground truth, overall and by statement layout."""
    m = extracted.merge(truth, on="applicant_id", suffixes=("", "_true"))
    parsed = m[~m["needs_review"]]
    fields = ["avg_monthly_inflow", "avg_monthly_outflow", "avg_balance", "monthly_rent", "inflow_volatility"]
    field_acc = {}
    for f in fields:
        t, p = parsed[f + "_true"], parsed[f]
        ok = np.isclose(p, t, rtol=tolerance, atol=1.0 if f != "inflow_volatility" else 0.005)
        field_acc[f] = float(ok.mean())
    field_acc["bounced_count"] = float((parsed["bounced_count"] == parsed["bounced_count_true"]).mean())
    by_layout = (m.groupby("layout")["needs_review"].agg(documents="size", sent_to_human="mean")
                 .reset_index().to_dict("records"))
    return {
        "documents": int(len(m)),
        "auto_processed_share": float(1 - m["needs_review"].mean()),
        "sent_to_human_share": float(m["needs_review"].mean()),
        "field_accuracy": field_acc,
        "by_layout": by_layout,
    }
