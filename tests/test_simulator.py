import numpy as np
import pytest

from credit_zero.policy.simulator import (
    PolicyAssumptions,
    bootstrap_profit_gain,
    loan_profit,
    policy_summary,
    referral_shares,
    sweep_cutoffs,
)

A = PolicyAssumptions(margin=0.08, lgd=0.60)


def test_break_even_pd():
    assert A.break_even_pd == pytest.approx(0.08 / 0.68)


def test_referral_shares_at_the_edges():
    pds = np.array([0.05, 0.10, 0.15, 0.20])

    assert referral_shares(pds, approve_below=0.10, decline_from=0.20).tolist() == [1, 0.5, 0.5, 0]


def test_no_referral_band_gives_a_plain_cutoff():
    assert referral_shares(np.array([0.05, 0.10]), 0.10, 0.10).tolist() == [1, 0]


def test_policy_summary_on_hand_checked_values():
    share = np.array([1.0, 0.5, 0.5, 0.0])
    defaulted = np.array([0, 0, 1, 0])
    amount = np.array([100.0, 200.0, 200.0, 100.0])

    out = policy_summary(share, defaulted, amount, A)

    assert (out["approval_rate"], out["full_rate"], out["reduced_rate"]) == (0.75, 0.25, 0.5)
    assert out["good_approval_rate"] == pytest.approx(2 / 3)
    assert out["good_full_rate"] == pytest.approx(1 / 3)
    assert out["default_rate_approved"] == pytest.approx(1 / 3)
    assert out["profit"] == pytest.approx(100 * 0.08 + 100 * 0.08 - 100 * 0.60)
    assert out["loss"] == pytest.approx(60)


def test_policy_summary_agrees_with_the_cutoff_sweep():
    pds = np.array([0.05, 0.08, 0.30])
    defaulted = np.array([0, 1, 1])
    amount = np.array([100.0, 50.0, 80.0])
    thin = np.array([True, False, False])

    sweep = sweep_cutoffs(pds, defaulted, amount, thin, A, cutoffs=[0.10]).iloc[0]
    summary = policy_summary((pds < 0.10).astype(float), defaulted, amount, A)

    for column in ["approval_rate", "default_rate_approved", "profit", "loss"]:
        assert sweep[column] == pytest.approx(summary[column])


def test_bootstrap_profit_gain():
    old = loan_profit(np.array([0, 1] * 50), np.full(100, 10.0), A)

    assert bootstrap_profit_gain(old, old, n_rounds=20) == {"gain": 0, "low": 0, "high": 0}
    better = bootstrap_profit_gain(old + 1, old, n_rounds=20)
    assert better["gain"] == pytest.approx(100)
    assert better["low"] == pytest.approx(100)
