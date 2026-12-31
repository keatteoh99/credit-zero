"""What happens to accuracy and fairness if model c does not see age_years?

    uv run python scripts/age_ablation.py      (run scripts/train_real.py first)

Reuses the saved split and the saved model c. Writes reports/age_ablation.json.
"""

import json
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from credit_zero.features.application import EXT_SOURCES
from credit_zero.features.build import FEATURES_PATH
from credit_zero.models.real import (
    age_band,
    bootstrap_auc_gain,
    group_report,
    metrics_by_segment,
    shap_importance,
    text_to_category,
    train_lightgbm,
)
from credit_zero.models.train import calibrate

CUTOFF = 0.10


def main() -> None:
    table = text_to_category(pd.read_parquet(FEATURES_PATH))
    splits = pd.read_parquet(FEATURES_PATH.parent / "splits.parquet")
    table = table.merge(splits, on="SK_ID_CURR", validate="one_to_one")
    train, stop, calib, test = (
        table[table["split"] == s] for s in ["train", "valid_stop", "valid_calib", "test"]
    )
    y, thin = test["TARGET"].to_numpy(), test["is_thin_file"].to_numpy()

    model_c = joblib.load(ROOT / "models" / "real_pd_model.joblib")
    no_age = [f for f in model_c["features"] if f != "age_years"]
    booster = train_lightgbm(train, stop, no_age)
    calibrator = calibrate(booster.predict(calib[no_age]), calib["TARGET"].to_numpy())

    raw = {
        "with_age": model_c["booster"].predict(test[model_c["features"]]),
        "without_age": booster.predict(test[no_age]),
    }
    pds = {
        "with_age": model_c["calibrator"].predict(raw["with_age"]),
        "without_age": calibrator.predict(raw["without_age"]),
    }

    # The same PD cutoff approves a different number of people in each model. For a like-for-like
    # comparison, also find the cutoff where the model without age approves equally many.
    approval_with_age = (pds["with_age"] < CUTOFF).mean()
    matched_cutoff = float(np.quantile(raw["without_age"], approval_with_age))

    gender = test["CODE_GENDER"].astype(str)
    known = (gender != "XNA").to_numpy()
    no_bureau, no_repayment = table["has_bureau"] == 0, table["has_repayment_history"] == 0
    neither = no_bureau & no_repayment
    results = {
        "cutoff": CUTOFF,
        "boosting_rounds_without_age": booster.best_iteration,
        "metrics": {m: metrics_by_segment(y, p, thin) for m, p in raw.items()},
        "auc_change_without_age": {
            s: bootstrap_auc_gain(y[mask], raw["without_age"][mask], raw["with_age"][mask])
            for s, mask in {"overall": thin | ~thin, "thin_file": thin}.items()
        },
        "fairness": {
            m: {
                "gender": group_report(y[known], p[known], gender[known], CUTOFF),
                "age_band": group_report(y, p, age_band(test["age_years"]), CUTOFF),
            }
            for m, p in pds.items()
        },
        "overall_approval_rate": {m: float((p < CUTOFF).mean()) for m, p in pds.items()},
        "fairness_without_age_at_equal_approval": {
            "gender": group_report(
                y[known], raw["without_age"][known], gender[known], matched_cutoff
            ),
            "age_band": group_report(
                y, raw["without_age"], age_band(test["age_years"]), matched_cutoff
            ),
        },
        "ext_source_available": {
            "thin_file": table.loc[no_bureau, EXT_SOURCES].notna().mean().to_dict(),
            "with_history": table.loc[~no_bureau, EXT_SOURCES].notna().mean().to_dict(),
        },
        "top_features_thin_file": shap_importance(model_c["booster"], test[thin], top=5),
        "no_bureau_and_no_repayment_history": {
            "n": int(neither.sum()),
            "share": float(neither.mean()),
            "default_rate": float(table.loc[neither, "TARGET"].mean()),
        },
    }
    path = ROOT / "reports" / "age_ablation.json"
    path.write_text(json.dumps(results, indent=1), encoding="utf-8")
    print_results(results)


def print_results(results: dict) -> None:
    print("Boosting rounds without age:", results["boosting_rounds_without_age"])
    print("\nAUC with and without age_years, change with 95% bootstrap interval:")
    for s, g in results["auc_change_without_age"].items():
        with_age, without = (results["metrics"][m][s]["auc"] for m in ["with_age", "without_age"])
        print(
            f"  {s:<10}{with_age:.4f} -> {without:.4f}  "
            f"{g['gain']:+.4f} [{g['low']:+.4f}, {g['high']:+.4f}]"
        )
    print("\nOverall approval rate:", results["overall_approval_rate"])
    tables = {
        **results["fairness"],
        "without_age at equal approval": results["fairness_without_age_at_equal_approval"],
    }
    for m, checks in tables.items():
        for check, rows in checks.items():
            print(f"\n{m}, by {check}:")
            print(pd.DataFrame(rows).round(4).to_string(index=False))
    print("\nShare of applicants with each external score:")
    print(pd.DataFrame(results["ext_source_available"]).round(3).to_string())
    print("\nTop features for thin-file applicants (model c):")
    print(pd.DataFrame(results["top_features_thin_file"]).round(4).to_string(index=False))
    print("\nNeither bureau nor repayment history:", results["no_bureau_and_no_repayment_history"])


if __name__ == "__main__":
    main()
