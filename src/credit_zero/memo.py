"""Credit memo for the underwriter, plus a check that it invents no numbers.

THIS IS A STAND-IN for the Phase 4 LLM memo agent. It fills a template from the facts.
The important part is `unsupported_numbers`: the same check will run on the LLM's memo,
so any number that is not in the facts gets caught before an underwriter sees it.
"""

from __future__ import annotations

import math
import re

NUMBER = re.compile(r"\d[\d,]*\.?\d*")


def _rm(x: float) -> str:
    return f"-RM{abs(x):,.0f}" if x < 0 else f"RM{x:,.0f}"


def allowed_numbers(facts: dict) -> set[str]:
    """Every number the memo is allowed to state, in the formats the memo uses."""
    allowed = set()
    for v in facts.values():
        if isinstance(v, bool) or not isinstance(v, (int, float)) or (isinstance(v, float) and math.isnan(v)):
            continue
        v = abs(v)
        allowed |= {f"{v:,.0f}", f"{v:,.1f}", f"{v:,.2f}", f"{v * 100:.1f}", f"{v * 100:.0f}", str(int(v))}
    return {a.replace(",", "") for a in allowed}


def unsupported_numbers(memo: str, facts: dict) -> list[str]:
    ok = allowed_numbers(facts)
    memo = memo.replace(str(facts.get("applicant_id", "")), "")
    found = [n.rstrip(".").replace(",", "") for n in NUMBER.findall(memo)]
    return [n for n in found if n not in ok]


def write_memo(f: dict) -> str:
    lines = [
        (f"Applicant {f['applicant_id']}, {f['age']} years old, {f['employment_label']}, "
         f"requests {_rm(f['loan_amount'])} over {f['tenure_months']} months "
         f"(instalment {_rm(f['installment'])} a month)."),
        "Credit history: none on the credit bureau (thin-file)." if f["is_thin_file"] else
        f"Credit history: {f['n_prior_loans']} past loans, {f['bureau_late_ratio'] * 100:.1f}% of payments late.",
    ]
    if f["needs_review"]:
        lines.append("Bank statement could not be read automatically; an underwriter must review it.")
    else:
        lines.append(
            f"Bank statement: average inflow {_rm(f['avg_monthly_inflow'])} a month against declared income "
            f"{_rm(f['declared_income'])}; average balance {_rm(f['avg_balance'])}; "
            f"{f['bounced_count']:.0f} bounced payment{'' if f['bounced_count'] == 1 else 's'} in six months.")
    if f["red_flag"]:
        lines.append(f"Red flag: declared income is {f['income_gap']:.1f} times the actual inflow.")
    lines.append(f"Model estimate: {f['pd'] * 100:.1f}% probability of default. "
                 f"Main risk drivers: {', '.join(f['reasons_up']) or 'none'}. "
                 f"Mitigating: {', '.join(f['reasons_down']) or 'none'}.")
    rec = f"Recommendation: {f['decision']}"
    if f["decision"] == "Refer" and f["suggested_amount"] < f["loan_amount"]:
        rec += f", with a reduced limit of {_rm(f['suggested_amount'])}"
    lines.append(rec + ".")
    return "\n".join(lines)
