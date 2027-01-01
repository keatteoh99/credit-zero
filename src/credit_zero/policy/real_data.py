"""Compare lending policies on the real test set, using the champion model.

Every cutoff is chosen on the validation set; every result is measured on the test set.
"""

import json
from pathlib import Path

import matplotlib as mpl

mpl.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from credit_zero.models.champion import POLICY_FILE, PDModel, model_label, write_json
from credit_zero.models.real import age_band, data_fingerprint
from credit_zero.paths import Paths
from credit_zero.policy.simulator import (
    PolicyAssumptions,
    bootstrap_profit_gain,
    loan_profit,
    policy_summary,
    referral_shares,
    sweep_cutoffs,
)

REFER_SHARE = 0.5  # referred applicants are offered half the loan

SIMPLIFICATIONS = [
    "Net margin (8%) and loss given default (60%) are assumptions, the same for every loan.",
    "Every referred applicant accepts the smaller loan.",
    "Default risk does not change with loan size.",
    "Underwriter review costs nothing and catches nothing extra.",
    (
        "Outcomes are known only for loans Home Credit approved, so all policies are compared "
        "on people who had already passed an earlier screening."
    ),
]


def traditional_rule(df: pd.DataFrame) -> np.ndarray:
    """Bureau record required, nothing overdue now, and instalments under 35% of income."""
    return (
        (df["has_bureau"] == 1)
        & (df["bureau_max_days_overdue"] == 0)
        & (df["annuity_to_income"] < 0.35)
    ).to_numpy()


def best_cutoff(df: pd.DataFrame, a: PolicyAssumptions) -> float:
    sweep = sweep_cutoffs(*sweep_inputs(df), a)
    return float(sweep.loc[sweep["profit"].idxmax(), "cutoff"])


def sweep_inputs(df: pd.DataFrame) -> tuple:
    columns = ["pd", "TARGET", "AMT_CREDIT", "is_thin_file"]
    return tuple(df[c].to_numpy() for c in columns)


class ChampionDataMismatch(ValueError):
    """The champion was trained on a different split, so its test results would not be honest."""


def run_policies(paths: Paths) -> dict:
    """Write reports/policy_results.json and reports/profit_by_cutoff.png.

    Also save the inclusive referral cutoffs next to the champion, for the scoring API.
    """
    model, metadata = PDModel.load(paths.champion), PDModel.metadata(paths.champion)
    table = pd.read_parquet(paths.features)
    splits = pd.read_parquet(paths.splits)
    table = table.merge(splits, on="SK_ID_CURR", validate="one_to_one")
    table = table[table["split"] != "train"].copy()

    # If the applicants changed, some of the champion's training data may now be in the test set.
    if data_fingerprint(table[table["split"] != "test"]) != metadata.get("validation_data"):
        raise ChampionDataMismatch(
            "the applicants have changed since the champion was trained, so testing it on them "
            "would not be fair"
        )

    table["score"] = model.raw_score(table)
    table["pd"] = model.calibrate(table["score"])
    table["rule"] = traditional_rule(table)
    test = table[table["split"] == "test"]
    valid = table[table["split"] != "test"]

    a = PolicyAssumptions()
    _, y, amount, thin = sweep_inputs(test)
    pds = test["pd"].to_numpy()

    # Cutoffs, all chosen on validation.
    best = best_cutoff(valid, a)
    # Equal approval uses the uncalibrated score: calibration gives many applicants the same PD,
    # so a PD cutoff cannot always hit an exact approval rate. The ranking is the same.
    equal_score = float(np.quantile(valid["score"], valid["rule"].mean()))

    shares = {
        "Traditional rule": test["rule"].to_numpy().astype(float),
        "Model, best cutoff": referral_shares(pds, best, best),
        "Model, equal approval": (test["score"].to_numpy() < equal_score).astype(float),
        "Cautious referral": referral_shares(pds, 0.7 * best, best, REFER_SHARE),
        "Inclusive referral": referral_shares(pds, best, 1.5 * best, REFER_SHARE),
    }
    bands = age_band(test["age_years"]).to_numpy()
    profits = {name: loan_profit(y, amount * share, a) for name, share in shares.items()}
    policies = {}
    for name, share in shares.items():
        groups = {"thin_file": thin, "with_history": ~thin}
        groups |= {b: bands == b for b in ["under 30", "30-39", "40-49", "50-59", "60+"]}
        policies[name] = {
            "overall": policy_summary(share, y, amount, a),
            "groups": {
                g: policy_summary(share[mask], y[mask], amount[mask], a)
                for g, mask in groups.items()
            },
            "profit_vs_rule": bootstrap_profit_gain(profits[name], profits["Traditional rule"]),
            "profit_vs_best_cutoff": bootstrap_profit_gain(
                profits[name], profits["Model, best cutoff"]
            ),
        }

    sensitivity = []
    for margin in [0.05, 0.08, 0.12]:
        for lgd in [0.45, 0.60, 0.75]:
            s = PolicyAssumptions(margin=margin, lgd=lgd)
            cutoff = best_cutoff(valid, s)
            sensitivity.append(
                {
                    "margin": margin,
                    "lgd": lgd,
                    "break_even_pd": s.break_even_pd,
                    "best_cutoff": cutoff,
                    "approval_rate": float((pds < cutoff).mean()),
                    "profit": float(loan_profit(y, amount * (pds < cutoff), s).sum()),
                    "rule_profit": float(
                        loan_profit(y, amount * shares["Traditional rule"], s).sum()
                    ),
                }
            )

    sweep = sweep_cutoffs(*sweep_inputs(test), a)
    results = {
        "model": model_label(metadata),
        "currency": "currency units (the Home Credit currency is not disclosed)",
        "n_test": len(test),
        "assumptions": {"margin": a.margin, "lgd": a.lgd, "break_even_pd": a.break_even_pd},
        "simplifications": SIMPLIFICATIONS,
        "cutoffs_from_validation": {
            "best": best,
            "equal_approval_uncalibrated_score": equal_score,
            "cautious": [0.7 * best, best],
            "inclusive": [best, 1.5 * best],
        },
        "best_cutoff_on_test_for_reference": best_cutoff(test, a),
        "policies": policies,
        "sensitivity": sensitivity,
        "test_sweep": sweep.to_dict("records"),
    }
    write_json(
        paths.champion / POLICY_FILE,
        {
            "model_version": metadata["version"],
            "policy": "Inclusive referral",
            "approve_below": best,
            "decline_from": 1.5 * best,
            "refer_share": REFER_SHARE,
        },
    )
    paths.reports.mkdir(exist_ok=True)
    paths.policy_results.write_text(json.dumps(results, indent=1), encoding="utf-8")
    draw_chart(sweep, best, policies["Traditional rule"]["overall"]["profit"], paths.profit_chart)
    return results


def draw_chart(sweep: pd.DataFrame, best: float, rule_profit: float, path: Path) -> None:
    blue, ink, grey, grid = "#257de0", "#191919", "#666666", "#e6e6e6"
    x, profit = sweep["cutoff"] * 100, sweep["profit"] / 1e6
    at_best = profit[np.isclose(sweep["cutoff"], best)].iloc[0]

    fig, ax = plt.subplots(figsize=(9, 5), dpi=150)
    ax.grid(axis="y", color=grid, linewidth=0.8)
    ax.set_axisbelow(True)
    ax.axhline(0, color=grey, linewidth=0.8)
    ax.axhline(rule_profit / 1e6, color=grey, linewidth=1.5, linestyle=(0, (6, 4)))
    ax.plot(x, profit, color=blue, linewidth=2, solid_capstyle="round")
    ax.plot(best * 100, at_best, "o", color=blue, markersize=9, mec="white", mew=2)

    ax.annotate(
        f"Chosen cutoff {best:.1%}: {at_best:,.0f}M",
        (best * 100, at_best),
        xytext=(0, -20),
        textcoords="offset points",
        ha="center",
        color=ink,
        weight="bold",
    )
    ax.annotate(
        f"Traditional rule: {rule_profit / 1e6:,.0f}M",
        (40, rule_profit / 1e6),
        xytext=(0, 6),
        textcoords="offset points",
        ha="right",
        color=ink,
    )
    ax.set_title("Profit by approval cutoff, test set", loc="left", color=ink, weight="bold")
    ax.set_xlabel("Approve applicants with a predicted default risk below (%)", color=grey)
    ax.set_ylabel("Profit (million currency units)", color=grey)
    ax.set_xlim(0, 40.5)
    ax.set_ylim(min(0, profit.min() * 1.1), profit.max() * 1.1)
    ax.yaxis.set_major_formatter("{x:,.0f}")
    ax.tick_params(colors=grey, length=0)
    ax.spines[:].set_visible(False)
    fig.text(
        0.01, 0.01,
        "Assumes 8% net margin and 60% loss given default. Cutoff chosen on validation data, so it is not the exact peak here.",
        color=grey, fontsize=8,
    )  # fmt: skip
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    fig.savefig(path)
    plt.close(fig)


def print_results(results: dict) -> None:
    print("Assumptions:", results["assumptions"])
    print("Cutoffs chosen on validation:", results["cutoffs_from_validation"])
    print("Best cutoff on test, for reference:", results["best_cutoff_on_test_for_reference"])

    rows = []
    for name, p in results["policies"].items():
        o, gain = p["overall"], p["profit_vs_rule"]
        rows.append(
            {
                "policy": name,
                "approved": o["approval_rate"],
                "in full": o["full_rate"],
                "reduced": o["reduced_rate"],
                "good approved": o["good_approval_rate"],
                "thin approved": p["groups"]["thin_file"]["approval_rate"],
                "thin good": p["groups"]["thin_file"]["good_approval_rate"],
                "default rate": o["default_rate_approved"],
                "profit M": o["profit"] / 1e6,
                "loss M": o["loss"] / 1e6,
                "vs rule M": gain["gain"] / 1e6,
                "low": gain["low"] / 1e6,
                "high": gain["high"] / 1e6,
            }
        )
    print("\nPolicies on the test set (M = million currency units):")
    print(pd.DataFrame(rows).round(3).to_string(index=False))

    print("\nProfit against the model at its best cutoff (M, 95% interval):")
    for name, p in results["policies"].items():
        gain, low, high = (p["profit_vs_best_cutoff"][k] / 1e6 for k in ["gain", "low", "high"])
        print(f"  {name:<24}{gain:+8.1f}  [{low:+.1f}, {high:+.1f}]")

    for title, column in {
        "Approved, in full or reduced": "approval_rate",
        "Approved in full": "full_rate",
        "Good borrowers approved, in full or reduced": "good_approval_rate",
        "Good borrowers approved in full": "good_full_rate",
    }.items():
        by_group = {
            name: {g: s[column] for g, s in p["groups"].items()}
            for name, p in results["policies"].items()
        }
        print(f"\n{title}:")
        print(pd.DataFrame(by_group).round(3).to_string())

    print("\nSensitivity (cutoff chosen on validation, profit in M on test):")
    grid = pd.DataFrame(results["sensitivity"])
    grid[["profit", "rule_profit"]] /= 1e6
    print(grid.round(3).to_string(index=False))
    print("\nSimplifications:")
    for s in results["simplifications"]:
        print(" -", s)
