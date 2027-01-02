"""What changes if the PD may only move in the sensible direction for some features?

Trains model c twice on the same split, with and without the constraints in real.MONOTONE.
"""

import json

import joblib
import numpy as np
import pandas as pd

from credit_zero.models.champion import PDModel, decide_promotion, model_label
from credit_zero.models.real import (
    MONOTONE,
    age_band,
    bootstrap_auc_gain,
    feature_sets,
    group_report,
    metrics_by_segment,
    text_to_category,
    train_lightgbm,
    validation_metrics,
)
from credit_zero.models.train import calibrate
from credit_zero.paths import Paths

CUTOFF = 0.10
N_APPLICANTS = 5000

# How much to raise each feature, and the highest value it may reach.
RAISES = [
    ("EXT_SOURCE_1", 0.05, 0.85),
    ("EXT_SOURCE_2", 0.05, 0.85),
    ("EXT_SOURCE_2", 0.10, 0.85),
    ("EXT_SOURCE_2", 0.20, 0.85),
    ("EXT_SOURCE_3", 0.05, 0.85),
    ("inst_late_share", 0.10, 1),
    ("inst_late_share_12m", 0.10, 1),
    ("inst_days_late_mean", 5, np.inf),
    ("inst_days_late_max", 10, np.inf),
    ("bureau_max_days_overdue", 30, np.inf),
]


def wrong_way(
    model: PDModel, applicants: pd.DataFrame, feature: str, raise_by: float, highest: float
) -> dict:
    """Raise one feature for everyone who has it. How often does the PD move the wrong way?"""
    known = applicants[applicants[feature].notna()]
    values = known[feature].astype(float)
    before = model.predict(known.assign(**{feature: values.clip(upper=highest)}))
    after = model.predict(known.assign(**{feature: (values + raise_by).clip(upper=highest)}))
    wrong = (before - after) * MONOTONE[feature]  # positive means the wrong direction
    return {
        "feature": feature,
        "raised_by": raise_by,
        "n": len(known),
        "wrong_way": float((wrong > 1e-9).mean()),
        "wrong_way_over_1_point": float((wrong > 0.01).mean()),
        "largest_wrong_move": float(wrong.clip(0).max()) + 0.0,  # never show -0.0
    }


def run_monotone_check(paths: Paths) -> dict:
    """Compare the two models. Writes reports/monotone_check.json, and changes no model."""
    raw_table = pd.read_parquet(paths.features)
    table = text_to_category(raw_table)
    splits = pd.read_parquet(paths.splits)
    table = table.merge(splits, on="SK_ID_CURR", validate="one_to_one")
    train, stop, calib, test = (
        table[table["split"] == s] for s in ["train", "valid_stop", "valid_calib", "test"]
    )
    features = feature_sets(list(table.columns.drop("split")))["c"]

    models = {}
    for name, monotone in {"unconstrained": {}, "constrained": MONOTONE}.items():
        booster = train_lightgbm(train, stop, features, monotone)
        calibrator = calibrate(booster.predict(calib[features]), calib["TARGET"].to_numpy())
        models[name] = PDModel.from_training(booster, calibrator, train)

    valid = {m: validation_metrics(stop, calib, model.predict) for m, model in models.items()}
    passes, reasons = decide_promotion(valid["constrained"], valid["unconstrained"])

    y, thin = test["TARGET"].to_numpy(), test["is_thin_file"].to_numpy()
    raw = {m: model.raw_score(test) for m, model in models.items()}
    pds = {m: model.calibrate(raw[m]) for m, model in models.items()}
    segments = {"overall": thin | ~thin, "thin_file": thin, "with_history": ~thin}

    # Paired bootstraps, on the validation half that did not choose the number of trees and on test.
    comparisons = {}
    for part, rows in {"validation": calib, "test": test}.items():
        target, is_thin = rows["TARGET"].to_numpy(), rows["is_thin_file"].to_numpy()
        new, old = (models[m].raw_score(rows) for m in ["constrained", "unconstrained"])
        for s, mask in {"overall": is_thin | ~is_thin, "thin_file": is_thin}.items():
            comparisons[part, s] = (target[mask], new[mask], old[mask])
    gains = joblib.Parallel(n_jobs=4)(
        joblib.delayed(bootstrap_auc_gain)(*c) for c in comparisons.values()
    )
    auc_change = {"validation": {}, "test": {}}
    for (part, s), gain in zip(comparisons, gains, strict=True):
        auc_change[part][s] = gain

    champion = PDModel.load(paths.champion)
    champion_pd = champion.predict(test)
    # The same people as when the problem was first noticed (2027-01-02).
    sample = raw_table.sample(min(N_APPLICANTS, len(raw_table)), random_state=0)
    approval = (pds["unconstrained"] < CUTOFF).mean()
    bands = age_band(test["age_years"])
    results = {
        "compared_with": model_label(PDModel.metadata(paths.champion)),
        "same_as_champion": {m: bool(np.array_equal(p, champion_pd)) for m, p in pds.items()},
        "constraints": MONOTONE,
        "boosting_rounds": {m: model.booster.num_trees() for m, model in models.items()},
        "validation": valid,
        "passes_promotion_rule": passes,
        "promotion_checks": reasons,
        "test": {m: metrics_by_segment(y, p, thin) for m, p in raw.items()},
        "auc_change": auc_change,
        "calibration_by_segment": {
            s: {
                "n": int(mask.sum()),
                **{m: float(p[mask].mean()) for m, p in pds.items()},
                "actual": float(y[mask].mean()),
            }
            for s, mask in segments.items()
        },
        "wrong_way": {
            m: [wrong_way(model, sample, *r) for r in RAISES] for m, model in models.items()
        },
        # Each model's own cutoff approves the same share of applicants overall.
        "age_band_at_equal_approval": {
            m: group_report(y, p, bands, float(np.quantile(p, approval))) for m, p in raw.items()
        },
    }
    paths.reports.mkdir(exist_ok=True)
    paths.monotone_results.write_text(json.dumps(results, indent=1), encoding="utf-8")
    return results


def print_results(results: dict) -> None:
    print("Same predictions as the champion:", results["same_as_champion"])
    print("Boosting rounds:", results["boosting_rounds"])
    print("\nPromotion rule (validation only):", "PASS" if results["passes_promotion_rule"] else "FAIL")
    for reason in results["promotion_checks"]:
        print(f"  - {reason}")
    print("\nAUC change from the constraints, with 95% bootstrap interval:")
    for part, by_segment in results["auc_change"].items():
        for s, g in by_segment.items():
            print(f"  {part:<12}{s:<11}{g['gain']:+.4f} [{g['low']:+.4f}, {g['high']:+.4f}]")
    print("\nTest metrics (raw score):")
    for m, by_segment in results["test"].items():
        print(f"\n{m}:")
        print(pd.DataFrame(by_segment).T.round(4).to_string())
    print("\nMean calibrated PD against the actual default rate, test:")
    print(pd.DataFrame(results["calibration_by_segment"]).T.round(4).to_string())
    for m, rows in results["wrong_way"].items():
        print(f"\nShare of applicants whose PD moves the wrong way, {m}:")
        print(pd.DataFrame(rows).round(4).to_string(index=False))
    for m, rows in results["age_band_at_equal_approval"].items():
        print(f"\nBy age at equal overall approval, {m}:")
        print(pd.DataFrame(rows).round(4).to_string(index=False))
