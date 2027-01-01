"""Train and evaluate the PD models on the real Home Credit features.

    uv run python scripts/train_real.py      (run scripts/build_features.py first)

Writes data/processed/splits.parquet, models/real_pd_model.joblib and
reports/model_results.json. Also records the run in MLflow (mlflow.db and mlruns/), registers the
calibrated model and, if it passes the promotion rule, exports it to models/champion/.
"""

import json
import sys
from pathlib import Path

import joblib
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from credit_zero.features.build import FEATURES_PATH
from credit_zero.models.champion import AUC_METRIC, PDModel
from credit_zero.models.real import (
    LGBM_PARAMS,
    SEED,
    age_band,
    bootstrap_auc_gain,
    data_fingerprint,
    feature_sets,
    group_report,
    make_splits,
    metrics_by_segment,
    shap_importance,
    text_to_category,
    train_lightgbm,
    train_logistic,
    validation_metrics,
)
from credit_zero.models.registry import (
    git_state,
    log_and_register,
    print_result,
    typical_applicant,
)
from credit_zero.models.train import calibrate, calibration_table

SPLITS_PATH = FEATURES_PATH.parent / "splits.parquet"
MODEL_PATH = ROOT / "models" / "real_pd_model.joblib"
RESULTS_PATH = ROOT / "reports" / "model_results.json"

CUTOFF = 0.10
SUSPICIOUS_AUC = 0.80

NAMES = {
    "a": "Logistic, application",
    "b": "LightGBM, application",
    "c": "LightGBM, all features",
    "d": "LightGBM, all except EXT_SOURCE",
    "e": "LightGBM, application + bureau",
    "c_calibrated": "Model c, calibrated",
}


def main() -> None:
    git = git_state(ROOT)  # before this script writes any file
    if git["dirty"]:
        print("WARNING: uncommitted changes, so the commit hash does not fully describe this run\n")

    table = text_to_category(pd.read_parquet(FEATURES_PATH))
    splits = make_splits(table)
    splits.to_parquet(SPLITS_PATH, index=False)
    table = table.merge(splits, on="SK_ID_CURR", validate="one_to_one")
    train, stop, calib, test = (
        table[table["split"] == s] for s in ["train", "valid_stop", "valid_calib", "test"]
    )
    y, thin = test["TARGET"].to_numpy(), test["is_thin_file"].to_numpy()

    features = feature_sets(list(table.columns.drop("split")))
    logistic = train_logistic(train, features["a"])
    predictions = {"a": logistic.predict_proba(test[features["a"]])[:, 1]}
    boosters = {}
    for m in "bcde":
        boosters[m] = train_lightgbm(train, stop, features[m])
        predictions[m] = boosters[m].predict(test[features[m]])

    iso = calibrate(boosters["c"].predict(calib[features["c"]]), calib["TARGET"].to_numpy())
    pd_final = iso.predict(predictions["c"])
    predictions["c_calibrated"] = pd_final

    scores = {m: metrics_by_segment(y, p, thin) for m, p in predictions.items()}
    print_scores(scores)
    rounds = {m: b.best_iteration for m, b in boosters.items()}
    print("\nBoosting rounds used:", rounds)

    suspicious = [m for m in scores if scores[m]["overall"]["auc"] > SUSPICIOUS_AUC]
    if suspicious:
        sys.exit(f"STOP: AUC above {SUSPICIOUS_AUC} for {suspicious}. Check for leakage.")

    segments = {"overall": thin | ~thin, "thin_file": thin, "with_history": ~thin}
    # The three bootstraps are independent, so run them side by side to save time.
    gains = joblib.Parallel(n_jobs=3)(
        joblib.delayed(bootstrap_auc_gain)(
            y[mask], predictions["c"][mask], predictions["e"][mask]
        )
        for mask in segments.values()
    )
    gain = dict(zip(segments, gains, strict=True))
    known_gender = (test["CODE_GENDER"] != "XNA").to_numpy()
    fairness = {
        "gender": group_report(
            y[known_gender],
            pd_final[known_gender],
            test.loc[known_gender, "CODE_GENDER"].astype(str),
            CUTOFF,
        ),
        "age_band": group_report(y, pd_final, age_band(test["age_years"]), CUTOFF),
    }
    results = {
        "seed": SEED,
        "lightgbm_params": LGBM_PARAMS,
        "split_sizes": splits["split"].value_counts().to_dict(),
        "models": {
            m: {
                "name": NAMES[m],
                "n_features": len(features[m[0]]),
                "boosting_rounds": rounds.get(m[0]),
                **scores[m],
            }
            for m in scores
        },
        "repayment_history_auc_gain": gain,
        "calibration_by_segment": {
            s: {
                "n": int(mask.sum()),
                "predicted_raw": float(predictions["c"][mask].mean()),
                "predicted": float(pd_final[mask].mean()),
                "actual": float(y[mask].mean()),
            }
            for s, mask in segments.items()
        },
        "calibration_bins": {
            s: calibration_table(y[mask], pd_final[mask]) for s, mask in segments.items()
        },
        "top_features": shap_importance(boosters["c"], test),
        "fairness": {"cutoff": CUTOFF, **fairness},
    }

    RESULTS_PATH.parent.mkdir(exist_ok=True)
    RESULTS_PATH.write_text(json.dumps(results, indent=1), encoding="utf-8")
    MODEL_PATH.parent.mkdir(exist_ok=True)
    joblib.dump({"booster": boosters["c"], "calibrator": iso, "features": features["c"]}, MODEL_PATH)
    print_details(results)

    model = PDModel.from_training(boosters["c"], iso, train)
    valid = validation_metrics(stop, calib, model.predict)
    result = log_and_register(
        ROOT,
        model,
        example=typical_applicant(train, model),
        params={
            "model_type": "LightGBM + isotonic calibration",
            **{f"lgbm_{k}": v for k, v in LGBM_PARAMS.items()},
            "boosting_rounds": rounds["c"],
            "split_seed": SEED,
            "features": ", ".join(features["c"]),
            "n_features": len(features["c"]),
            "rows_total": len(table),
            **{f"rows_{name}": n for name, n in results["split_sizes"].items()},
            "validation_data": data_fingerprint(stop, calib),
        },
        metrics={
            **valid,
            **{
                f"test_{metric}_{s}": scores["c_calibrated"][s][metric]
                for s in segments
                for metric in ["auc", "ks", "brier"]
            },
        },
        texts={
            "calibration_table.csv": pd.concat(
                {s: pd.DataFrame(rows) for s, rows in results["calibration_bins"].items()},
                names=["segment", "bin"],
            ).to_csv(),
            "top_features.csv": pd.DataFrame(results["top_features"]).to_csv(index=False),
        },
        files=[RESULTS_PATH, ROOT / "docs" / "model_card.md"],
        git=git,
    )
    print_result(result, valid[AUC_METRIC])


def print_scores(scores: dict) -> None:
    print(f"{'Test set':<38}{'overall':^24}{'thin-file':^24}{'with history':^24}")
    print(" " * 38 + f"{'AUC':>7}{'KS':>7}{'Brier':>8}  " * 3)
    for m, by_segment in scores.items():
        label = NAMES[m] if m == "c_calibrated" else f"{m}. {NAMES[m]}"
        cells = "".join(
            f"{s['auc']:>7.3f}{s['ks']:>7.3f}{s['brier']:>8.4f}  " for s in by_segment.values()
        )
        print(f"{label:<38}{cells}")


def print_details(results: dict) -> None:
    print("\nAUC gain from repayment history (c minus e), 95% bootstrap interval:")
    for s, g in results["repayment_history_auc_gain"].items():
        print(f"  {s:<14}{g['gain']:+.4f}  [{g['low']:+.4f}, {g['high']:+.4f}]")
    print("\nCalibration by segment:")
    print(pd.DataFrame(results["calibration_by_segment"]).T.round(4).to_string())
    for s in ["overall", "thin_file"]:
        print(f"\nCalibration bins, {s}:")
        print(pd.DataFrame(results["calibration_bins"][s]).round(4).to_string())
    print("\nTop 15 features:")
    print(pd.DataFrame(results["top_features"]).round(4).to_string())
    for check in ["gender", "age_band"]:
        print(f"\nFairness by {check} (approve if PD < {results['fairness']['cutoff']:.0%}):")
        print(pd.DataFrame(results["fairness"][check]).round(4).to_string(index=False))


if __name__ == "__main__":
    main()
