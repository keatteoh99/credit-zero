"""Run the whole CREDIT-ZERO flow end to end and save the results for the demo page.

    uv run python scripts/run_demo.py

Steps: simulate data -> extract statements -> train PD models -> calibrate -> explain ->
policy simulator -> decisions -> credit memos -> demo/demo_data.json
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from credit_zero.extract import evaluate_extraction, extract_all, income_red_flag  # noqa: E402
from credit_zero.memo import unsupported_numbers, write_memo  # noqa: E402
from credit_zero.models.train import (FEATURES, LABELS, STATEMENT, TRADITIONAL, build_features,  # noqa: E402
                                      calibrate, calibration_table, global_importance, metrics,
                                      reason_codes, train_baseline, train_lgbm)
from credit_zero.policy.simulator import (DecisionRules, PolicyAssumptions, loan_profit,  # noqa: E402
                                          rule_based_policy, sweep_cutoffs)
from credit_zero.simulate import simulate_applicants, simulate_statements  # noqa: E402

OUT = ROOT / "demo"
EMPLOYMENT_LABEL = {"salaried": "salaried employee", "gig": "gig worker", "self_employed": "self-employed"}


def main(n: int = 20_000) -> None:
    OUT.mkdir(exist_ok=True)
    print("1/7 Simulating applicants and bank statements ...")
    apps = simulate_applicants(n)
    texts, truth = simulate_statements(apps)

    print("2/7 Extracting facts from statements ...")
    ex = extract_all(texts)
    extraction_eval = evaluate_extraction(ex, truth)
    df = apps.merge(ex, on="applicant_id")
    df["red_flag"] = income_red_flag(df["declared_income"], df["avg_monthly_inflow"])
    rf = df[~df["needs_review"]]
    tp = (rf["red_flag"] & rf["inflates_income"]).sum()
    extraction_eval["red_flag"] = {
        "recall": float(tp / rf["inflates_income"].sum()),
        "precision": float(tp / max(rf["red_flag"].sum(), 1)),
    }
    df = build_features(df)

    print("3/7 Splitting 60/20/20 and training models ...")
    rng = np.random.default_rng(3)
    split = rng.choice(["train", "valid", "test"], len(df), p=[0.6, 0.2, 0.2])
    train, valid, test = df[split == "train"], df[split == "valid"], df[split == "test"].copy()

    baseline = train_baseline(train)
    lgb_trad = train_lgbm(train, valid, TRADITIONAL)
    lgb_full = train_lgbm(train, valid, FEATURES)
    iso = calibrate(lgb_full.predict(valid[FEATURES]), valid["default"].to_numpy())

    y, thin = test["default"].to_numpy(), test["is_thin_file"].to_numpy()
    raw_full = lgb_full.predict(test[FEATURES])
    test["pd"] = iso.predict(raw_full)
    preds = {
        "Logistic regression, form + bureau only": baseline(test),
        "LightGBM, form + bureau only": lgb_trad.predict(test[TRADITIONAL]),
        "LightGBM + bank statement data": test["pd"].to_numpy(),
    }
    model_table = []
    for name, p in preds.items():
        model_table.append({"model": name, "overall": metrics(y, p), "thin_file": metrics(y[thin], p[thin]),
                            "with_history": metrics(y[~thin], p[~thin])})

    print("4/7 Explaining predictions with SHAP ...")
    importance = global_importance(lgb_full, test)

    print("5/7 Policy simulator ...")
    a = PolicyAssumptions()
    amount = test["loan_amount"].to_numpy()
    sweep = sweep_cutoffs(test["pd"].to_numpy(), y, amount, thin, a)
    best = sweep.loc[sweep["profit"].idxmax()]
    rules = DecisionRules(approve_below=round(float(best["cutoff"]) * 0.7, 3), decline_from=float(best["cutoff"]))
    rb = rule_based_policy(test)
    profit = loan_profit(y, amount, a)
    rule_summary = {
        "approval_rate": float(rb.mean()), "thin_file_approval_rate": float(rb[thin].mean()),
        "default_rate_approved": float(y[rb].mean()), "profit": float(profit[rb].sum()),
    }

    print("6/7 Decisions and credit memos ...")
    reasons = reason_codes(lgb_full, test)
    decisions, memos_checked, memo_issues = [], 0, 0
    for (_, r), rc in zip(test.iterrows(), reasons):
        d = rules.decide(r["pd"], r["loan_amount"], bool(r["needs_review"]), bool(r["red_flag"]))
        facts = {
            "applicant_id": r["applicant_id"], "age": int(r["age"]),
            "employment_label": EMPLOYMENT_LABEL[r["employment_type"]],
            "loan_amount": float(r["loan_amount"]), "tenure_months": int(r["tenure_months"]),
            "installment": float(r["installment"]), "is_thin_file": bool(r["is_thin_file"]),
            "n_prior_loans": int(r["n_prior_loans"]), "bureau_late_ratio": float(r["bureau_late_ratio"]),
            "needs_review": bool(r["needs_review"]), "avg_monthly_inflow": float(r["avg_monthly_inflow"]),
            "declared_income": float(r["declared_income"]), "avg_balance": float(r["avg_balance"]),
            "bounced_count": float(r["bounced_count"]), "red_flag": bool(r["red_flag"]),
            "income_gap": float(r["income_gap"]), "pd": float(r["pd"]),
            "reasons_up": list(dict.fromkeys(x["label"].lower() for x in rc["raises_risk"])),
            "reasons_down": list(dict.fromkeys(x["label"].lower() for x in rc["lowers_risk"])),
            **d,
        }
        memo = write_memo(facts)
        bad = unsupported_numbers(memo, facts)
        memos_checked += 1
        memo_issues += bool(bad)
        if bad:
            print("   memo check flagged", r["applicant_id"], bad)
        decisions.append({"facts": facts, "memo": memo, "unsupported": bad, "shap": rc,
                          "default": int(r["default"])})

    dec = pd.DataFrame([{**x["facts"], "default": x["default"]} for x in decisions])
    decision_summary = (dec.groupby("decision").agg(applications=("default", "size"),
                        actual_default_rate=("default", "mean")).reset_index().to_dict("records"))

    print("7/7 Picking showcase applicants and saving ...")
    showcase = pick_showcase(decisions)
    for s in showcase:
        aid = s["facts"]["applicant_id"]
        s["statement_excerpt"] = "\n".join(texts[aid].splitlines()[:16])
        s["truth"] = {k: (float(v) if isinstance(v, (int, float, np.floating, np.integer)) else v)
                      for k, v in truth.set_index("applicant_id").loc[aid].items()}
        row = test.set_index("applicant_id").loc[aid]
        s["inflates_income"] = bool(row["inflates_income"])
        s["extracted"] = {k: float(row[k]) for k in ["avg_monthly_inflow", "avg_monthly_outflow", "avg_balance",
                                                     "monthly_rent", "bounced_count", "inflow_volatility",
                                                     "confidence"]}

    result = {
        "data": {"applicants": int(len(df)), "default_rate": float(df["default"].mean()),
                 "thin_file_share": float(df["is_thin_file"].mean()),
                 "default_rate_thin": float(df.loc[df["is_thin_file"], "default"].mean()),
                 "default_rate_history": float(df.loc[~df["is_thin_file"], "default"].mean()),
                 "train": int(len(train)), "valid": int(len(valid)), "test": int(len(test))},
        "extraction": extraction_eval,
        "models": model_table,
        "calibration": {"raw": calibration_table(y, raw_full), "calibrated": calibration_table(y, test["pd"].to_numpy())},
        "importance": importance,
        "policy": {"assumptions": {"margin": a.margin, "lgd": a.lgd, "break_even_pd": a.break_even_pd},
                   "sweep": sweep.to_dict("records"), "best_cutoff": float(best["cutoff"]),
                   "rules": {"approve_below": rules.approve_below, "decline_from": rules.decline_from},
                   "rule_based": rule_summary, "decision_summary": decision_summary},
        "memo_check": {"memos": memos_checked, "with_unsupported_numbers": memo_issues},
        "statement_features": STATEMENT, "labels": LABELS,
        "showcase": showcase,
    }
    (OUT / "demo_data.json").write_text(json.dumps(result, indent=1, default=float))
    print(json.dumps({k: result[k] for k in ["data", "extraction", "memo_check"]}, indent=1, default=float))
    for m in model_table:
        print(f"{m['model']:<45} AUC {m['overall']['auc']:.3f}  thin-file AUC {m['thin_file']['auc']:.3f}  "
              f"KS {m['overall']['ks']:.3f}  Brier {m['overall']['brier']:.4f}")
    print("best cutoff", best.to_dict())
    print("rule-based", rule_summary)
    print("decisions", decision_summary)


def pick_showcase(decisions: list[dict]) -> list[dict]:
    """A handful of varied applicants that show every path through the system."""
    picks, used = [], set()

    def take(cond, k=1):
        for d in decisions:
            f = d["facts"]
            if f["applicant_id"] not in used and cond(f, d):
                picks.append(d)
                used.add(f["applicant_id"])
                k -= 1
                if k == 0:
                    return

    take(lambda f, d: f["decision"] == "Approve" and f["is_thin_file"] and d["default"] == 0)
    take(lambda f, d: f["decision"] == "Approve" and not f["is_thin_file"] and d["default"] == 0)
    take(lambda f, d: f["red_flag"] and not f["needs_review"] and f["decision"] == "Refer")
    take(lambda f, d: f["decision"] == "Refer" and not f["red_flag"] and not f["needs_review"])
    take(lambda f, d: f["needs_review"] and f["decision"] == "Refer")
    take(lambda f, d: f["decision"] == "Decline" and f["is_thin_file"] and d["default"] == 1)
    take(lambda f, d: f["decision"] == "Decline" and not f["is_thin_file"])
    take(lambda f, d: f["decision"] == "Approve" and d["default"] == 1)
    return picks


if __name__ == "__main__":
    main()
