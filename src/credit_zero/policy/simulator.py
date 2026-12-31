"""Turn probabilities of default into lending decisions, and find the best cutoff.

Expected profit per loan:
    (1 - PD) * margin * amount  -  PD * LGD * amount
where `margin` is the net interest earned over the loan's life (after funding and operating
costs) and `LGD` is the share of the loan lost when a borrower defaults. Both are ASSUMPTIONS
and should be replaced with a lender's own figures.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class PolicyAssumptions:
    margin: float = 0.08   # net margin over the life of the loan
    lgd: float = 0.60      # loss given default

    @property
    def break_even_pd(self) -> float:
        return self.margin / (self.margin + self.lgd)


def loan_profit(defaulted: np.ndarray, amount: np.ndarray, a: PolicyAssumptions) -> np.ndarray:
    """Realised profit per loan given the actual outcome."""
    return np.where(defaulted == 1, -a.lgd * amount, a.margin * amount)


def sweep_cutoffs(pd_hat: np.ndarray, defaulted: np.ndarray, amount: np.ndarray,
                  thin: np.ndarray, a: PolicyAssumptions, cutoffs=None) -> pd.DataFrame:
    """Approve everyone with PD below the cutoff; measure what happens at each cutoff."""
    cutoffs = np.round(np.arange(0.01, 0.401, 0.005), 3) if cutoffs is None else cutoffs
    profit = loan_profit(defaulted, amount, a)
    rows = []
    for c in cutoffs:
        ok = pd_hat < c
        n_ok = ok.sum()
        rows.append({
            "cutoff": float(c),
            "approval_rate": float(ok.mean()),
            "thin_file_approval_rate": float(ok[thin].mean()),
            "default_rate_approved": float(defaulted[ok].mean()) if n_ok else 0.0,
            "profit": float(profit[ok].sum()),
            "loss": float((a.lgd * amount * defaulted)[ok].sum()),
            "approved": int(n_ok),
        })
    return pd.DataFrame(rows)


def rule_based_policy(df: pd.DataFrame) -> np.ndarray:
    """A typical traditional rule: bureau history required, clean record, declared DSR under 40%."""
    return ((df["has_bureau"] == 1) & (df["bureau_late_ratio"] < 0.15) & (df["dsr_declared"] < 0.40)).to_numpy()


@dataclass(frozen=True)
class DecisionRules:
    approve_below: float
    decline_from: float
    refer_limit_share: float = 0.5   # referred applicants get a smaller suggested amount

    def decide(self, pd_hat: float, amount: float, needs_review: bool, red_flag: bool) -> dict:
        if pd_hat >= self.decline_from:
            return {"decision": "Decline", "suggested_amount": 0.0}
        if needs_review or red_flag or pd_hat >= self.approve_below:
            limit = amount * self.refer_limit_share if pd_hat >= self.approve_below else amount
            return {"decision": "Refer", "suggested_amount": float(round(limit / 500) * 500)}
        return {"decision": "Approve", "suggested_amount": float(amount)}


# --- Policies as "share of the requested amount lent": 1 = in full, 0.5 = referred with a
# --- smaller limit, 0 = declined. Used for the real-data policy comparison.


def referral_shares(
    pd_hat: np.ndarray, approve_below: float, decline_from: float, refer_share: float = 0.5
) -> np.ndarray:
    """Lend in full below `approve_below`, nothing from `decline_from`, part in between."""
    return np.select([pd_hat < approve_below, pd_hat < decline_from], [1.0, refer_share], 0.0)


def policy_summary(
    share: np.ndarray, defaulted: np.ndarray, amount: np.ndarray, a: PolicyAssumptions
) -> dict:
    """Approvals (in full and reduced), defaults, profit and loss for one policy."""
    lent = share > 0
    good = defaulted == 0
    return {
        "approval_rate": float(lent.mean()),
        "full_rate": float((share == 1).mean()),
        "reduced_rate": float((lent & (share < 1)).mean()),
        "good_approval_rate": float(lent[good].mean()),
        "good_full_rate": float((share == 1)[good].mean()),
        "default_rate_approved": float(defaulted[lent].mean()) if lent.any() else 0.0,
        "profit": float(loan_profit(defaulted, amount * share, a).sum()),
        "loss": float((a.lgd * amount * share * defaulted).sum()),
    }


def bootstrap_profit_gain(
    profit_new: np.ndarray, profit_old: np.ndarray, n_rounds: int = 2000, seed: int = 42
) -> dict:
    """95% interval for total profit(new) - total profit(old), per-applicant profits as input.

    Each round redraws the applicants with replacement, the same draw for both policies.
    """
    difference = profit_new - profit_old
    rng = np.random.default_rng(seed)
    n = len(difference)
    totals = [difference[rng.integers(0, n, n)].sum() for _ in range(n_rounds)]
    low, high = np.percentile(totals, [2.5, 97.5])
    return {"gain": float(difference.sum()), "low": float(low), "high": float(high)}
