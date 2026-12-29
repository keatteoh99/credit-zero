"""Simulated lending data for the CREDIT-ZERO demo.

Real training data (Home Credit) cannot be downloaded in every environment, so this module
creates a realistic stand-in:

* an applicant table (application form + credit bureau summary), and
* six months of bank statement text per applicant, written in three different bank layouts,
* the true values behind every statement (ground truth), so the extraction step can be scored,
* a default outcome driven by the applicant's real financial behaviour.

Everything here is synthetic. No real person or bank is represented.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

MONTHS = ["2026-01", "2026-02", "2026-03", "2026-04", "2026-05", "2026-06"]
EMPLOYMENT = ["salaried", "gig", "self_employed"]
INCOME_SOURCES = {
    "salaried": ["GAJI / SALARY PAYROLL", "SALARY CREDIT"],
    "gig": ["DUITNOW TRF FROM GRAB", "DUITNOW TRF FROM FOODPANDA", "LALAMOVE PAYOUT"],
    "self_employed": ["DUITNOW QR SALES", "CASH DEPOSIT CDM", "IBG TRF FROM CUSTOMER"],
}
SPENDING = ["TNB ELECTRICITY", "MAXIS POSTPAID", "TNG EWALLET RELOAD", "PETRONAS FUEL",
            "SHOPEE PURCHASE", "99 SPEEDMART", "ATM WITHDRAWAL"]


def _sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-x))


def simulate_applicants(n: int = 20_000, seed: int = 7) -> pd.DataFrame:
    """Applicant-level table with true behaviour and a default outcome."""
    rng = np.random.default_rng(seed)

    employment = rng.choice(EMPLOYMENT, n, p=[0.45, 0.30, 0.25])
    age = rng.integers(21, 61, n)

    # Thin-file is more common for young and gig / self-employed applicants
    p_thin = 0.18 + 0.25 * (employment != "salaried") + 0.20 * (age < 28)
    has_bureau = rng.random(n) > np.clip(p_thin, 0, 0.85)

    base_income = {"salaried": 4200, "gig": 3300, "self_employed": 3800}
    true_income = np.array([base_income[e] for e in employment]) * rng.lognormal(0, 0.40, n)
    true_income = np.clip(true_income, 1500, 25_000).round(-1)

    volatility = np.where(employment == "salaried", rng.uniform(0.02, 0.10, n),
                          rng.uniform(0.10, 0.45, n))
    rent = np.where(rng.random(n) < 0.75, (true_income * rng.uniform(0.15, 0.35, n)).round(-1), 0)
    spend_ratio = rng.uniform(0.55, 0.98, n)
    avg_balance = np.clip(true_income * rng.lognormal(-0.6, 0.8, n) * (1.05 - spend_ratio) * 4,
                          50, None).round(2)
    bounced = rng.poisson(np.where(spend_ratio > 0.9, 1.4, 0.25))

    # 15% of applicants overstate income on the form
    inflates = rng.random(n) < 0.15
    declared_income = np.where(inflates, true_income * rng.uniform(1.35, 2.2, n),
                               true_income * rng.uniform(0.95, 1.08, n)).round(-2)

    loan_amount = (np.clip(true_income * rng.uniform(1.5, 8, n), 3000, 80_000) / 500).round() * 500
    tenure = rng.choice([12, 24, 36, 48, 60], n, p=[0.15, 0.30, 0.30, 0.15, 0.10])
    monthly_rate = 0.12 / 12
    installment = (loan_amount * monthly_rate / (1 - (1 + monthly_rate) ** -tenure)).round(2)

    bureau_late_ratio = np.where(has_bureau, rng.beta(1.2, 9, n), np.nan)
    n_prior_loans = np.where(has_bureau, rng.poisson(2.2, n) + 1, 0)
    ext_score = np.where(rng.random(n) < np.where(has_bureau, 0.95, 0.45),
                         rng.beta(5, 3, n), np.nan)

    # Default risk depends on real behaviour, not on what the applicant declared
    dsr = (installment + rent) / true_income
    logit = (
        -2.45
        + 3.2 * (dsr - 0.45)
        + 0.55 * np.minimum(bounced, 4)
        + 2.6 * (volatility - 0.15)
        - 0.45 * np.log1p(avg_balance / 1000)
        + np.where(has_bureau, 4.0 * (np.nan_to_num(bureau_late_ratio) - 0.12), 0.45)
        - np.where(np.isnan(ext_score), 0, 2.2 * (np.nan_to_num(ext_score) - 0.62))
        + 0.55 * inflates
        - 0.012 * (age - 35)
        + rng.normal(0, 0.35, n)
    )
    default = rng.random(n) < _sigmoid(logit)

    return pd.DataFrame({
        "applicant_id": [f"A{i:05d}" for i in range(n)],
        "age": age,
        "employment_type": employment,
        "has_bureau": has_bureau,
        "is_thin_file": ~has_bureau,
        "bureau_late_ratio": bureau_late_ratio.round(3),
        "n_prior_loans": n_prior_loans,
        "ext_score": np.round(ext_score, 3),
        "declared_income": declared_income,
        "loan_amount": loan_amount,
        "tenure_months": tenure,
        "installment": installment,
        # ground truth behind the bank statements (the model never sees these columns directly)
        "true_income": true_income,
        "true_rent": rent,
        "true_volatility": volatility.round(3),
        "true_avg_balance": avg_balance,
        "true_bounced": bounced,
        "inflates_income": inflates,
        "default": default.astype(int),
    })


def _fmt(x: float) -> str:
    return f"{x:,.2f}"


def write_statement(row: pd.Series, rng: np.random.Generator) -> tuple[str, dict]:
    """Six months of statement text in one of three bank layouts, plus the truth behind it."""
    layout = rng.choice(["A", "B", "C"], p=[0.55, 0.38, 0.07])
    sources = INCOME_SOURCES[row.employment_type]
    lines: list[tuple[str, str, float, str]] = []  # (date, description, amount, CR/DR)

    inflows, outflows = [], []
    bounces_left = int(row.true_bounced)
    for m, month in enumerate(MONTHS):
        income = max(row.true_income * (1 + rng.normal(0, row.true_volatility)), 300)
        n_credits = 1 if row.employment_type == "salaried" else int(rng.integers(3, 7))
        parts = rng.dirichlet(np.ones(n_credits)) * income
        for p in parts:
            day = int(rng.integers(1, 28))
            lines.append((f"{month}-{day:02d}", str(rng.choice(sources)), round(p, 2), "CR"))
        month_out = 0.0
        if row.true_rent > 0:
            lines.append((f"{month}-05", "SEWA RUMAH / RENT", float(row.true_rent), "DR"))
            month_out += row.true_rent
        spend = income * rng.uniform(0.5, 0.9) - row.true_rent
        for item in rng.permutation(SPENDING)[: int(rng.integers(4, 8))]:
            amt = round(max(spend / 6 * rng.uniform(0.4, 1.6), 5), 2)
            lines.append((f"{month}-{int(rng.integers(1, 28)):02d}", str(item), amt, "DR"))
            month_out += amt
        if bounces_left > 0 and (rng.random() < 0.4 or m == len(MONTHS) - 1):
            last = m == len(MONTHS) - 1
            k = bounces_left if last else min(bounces_left, int(rng.integers(1, 3)))
            for _ in range(k):
                lines.append((f"{month}-{int(rng.integers(1, 28)):02d}",
                              "RETURNED ITEM - INSUFFICIENT FUNDS", 10.00, "DR"))
                month_out += 10
            bounces_left -= k
        inflows.append(sum(parts))
        outflows.append(month_out)

    # Layout B is a Malay-first bank: some rent and bounce lines use local wording only
    if layout == "B":
        rent_word = "BAYARAN TUAN RUMAH" if rng.random() < 0.3 else None
        bounce_word = "CEK DIKEMBALIKAN" if rng.random() < 0.3 else None
        lines = [(d, rent_word if (rent_word and t == "SEWA RUMAH / RENT") else
                  bounce_word if (bounce_word and t.startswith("RETURNED ITEM")) else t, a, s)
                 for d, t, a, s in lines]

    lines.sort(key=lambda r: r[0])
    balance = float(row.true_avg_balance)
    out = []
    if layout == "A":
        out += ["BANK STATEMENT", f"ACCOUNT HOLDER: APPLICANT {row.applicant_id}",
                "PERIOD: 2026-01-01 TO 2026-06-30",
                "DATE | DESCRIPTION | DEBIT | CREDIT | BALANCE"]
    elif layout == "B":
        out += ["PENYATA AKAUN / ACCOUNT STATEMENT", f"NAMA / NAME: APPLICANT {row.applicant_id}",
                "TARIKH  KETERANGAN                               AMAUN          BAKI"]
    else:  # layout C: scanned-looking, amounts prefixed with RM and no column structure
        out += ["e-Statement (scanned copy)", f"Customer: APPLICANT {row.applicant_id}"]

    balances = []
    for date, desc, amt, side in lines:
        balance += amt if side == "CR" else -amt
        balances.append(balance)
        if layout == "A":
            debit, credit = ("", _fmt(amt)) if side == "CR" else (_fmt(amt), "")
            out.append(f"{date} | {desc} | {debit} | {credit} | {_fmt(balance)}")
        elif layout == "B":
            d = f"{date[8:10]}/{date[5:7]}/{date[0:4]}"
            out.append(f"{d}  {desc:<40} {_fmt(amt):>12} {side}  {_fmt(balance):>12}")
        else:
            d = f"{date[8:10]}.{date[5:7]}.{date[2:4]}"
            sign = "+" if side == "CR" else "-"
            out.append(f"{d} {desc.title()} {sign}RM{amt:.2f} bal RM{balance:.2f}")

    truth = {
        "avg_monthly_inflow": float(np.mean(inflows)),
        "avg_monthly_outflow": float(np.mean(outflows)),
        "avg_balance": float(np.mean(balances)),
        "monthly_rent": float(row.true_rent),
        "bounced_count": int(row.true_bounced),
        "inflow_volatility": float(np.std(inflows) / np.mean(inflows)),
        "layout": str(layout),
    }
    return "\n".join(out), truth


def simulate_statements(apps: pd.DataFrame, seed: int = 11) -> tuple[dict[str, str], pd.DataFrame]:
    """Statement text keyed by applicant, and a ground-truth table for scoring extraction."""
    rng = np.random.default_rng(seed)
    texts, truths = {}, []
    for row in apps.itertuples(index=False):
        text, truth = write_statement(row, rng)
        texts[row.applicant_id] = text
        truths.append({"applicant_id": row.applicant_id, **truth})
    return texts, pd.DataFrame(truths)
