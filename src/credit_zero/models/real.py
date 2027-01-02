"""Probability-of-default (PD) models on the real Home Credit feature table."""

import hashlib

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.compose import make_column_transformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from credit_zero.features.application import EXT_SOURCES
from credit_zero.features.build import NON_FEATURE_COLUMNS
from credit_zero.models.train import metrics

SEED = 42

LGBM_PARAMS = {
    "objective": "binary",
    "learning_rate": 0.05,
    "num_leaves": 31,
    "min_child_samples": 200,
    "feature_fraction": 0.8,
    "bagging_fraction": 0.8,
    "bagging_freq": 1,
    "lambda_l2": 5.0,
    "deterministic": True,
    "force_row_wise": True,
    "seed": SEED,
    "verbose": -1,
}

# Features that may move the PD in one direction only, all else equal:
# -1 = a higher value can only lower the PD, 1 = a higher value can only raise it.
MONOTONE = {
    "EXT_SOURCE_1": -1,
    "EXT_SOURCE_2": -1,
    "EXT_SOURCE_3": -1,
    "inst_late_share": 1,
    "inst_late_share_12m": 1,
    "inst_days_late_mean": 1,
    "inst_days_late_max": 1,
    "bureau_max_days_overdue": 1,
}


def make_splits(table: pd.DataFrame, seed: int = SEED) -> pd.DataFrame:
    """Assign every applicant to one split, stratified on TARGET.

    70% train, 15% test, and 15% validation cut into two halves: one for early stopping
    (valid_stop) and one for fitting the calibration (valid_calib).
    """
    ids, target = table["SK_ID_CURR"], table["TARGET"]
    train, rest = train_test_split(ids, test_size=0.30, stratify=target, random_state=seed)
    valid, test = train_test_split(
        rest, test_size=0.50, stratify=target[rest.index], random_state=seed
    )
    stop, calib = train_test_split(
        valid, test_size=0.50, stratify=target[valid.index], random_state=seed
    )
    parts = {"train": train, "valid_stop": stop, "valid_calib": calib, "test": test}
    return pd.concat(
        [pd.DataFrame({"SK_ID_CURR": part, "split": name}) for name, part in parts.items()],
        ignore_index=True,
    )


def feature_source(feature: str) -> str:
    """Which raw table a feature comes from."""
    if feature.startswith("bureau_") or feature == "has_bureau":
        return "bureau"
    if feature.startswith("inst_") or feature == "has_repayment_history":
        return "installments"
    return "application"


def feature_sets(columns: list[str]) -> dict[str, list[str]]:
    """The features each model (a-e) may use."""
    features = [c for c in columns if c not in NON_FEATURE_COLUMNS]
    application = [f for f in features if feature_source(f) == "application"]
    # The count of missing external scores also comes from them, so model d drops it too.
    external = [*EXT_SOURCES, "ext_source_missing_count"]
    return {
        "a": application,
        "b": application,
        "c": features,
        "d": [f for f in features if f not in external],
        "e": [f for f in features if feature_source(f) != "installments"],
    }


def text_to_category(table: pd.DataFrame) -> pd.DataFrame:
    """LightGBM handles text columns directly once they have pandas' category type."""
    text_columns = [c for c in table.columns if pd.api.types.is_string_dtype(table[c])]
    return table.astype(dict.fromkeys(text_columns, "category"))


def train_logistic(train: pd.DataFrame, features: list[str]) -> Pipeline:
    """Baseline: medians for missing numbers, scaling, one column per category."""
    categories = [f for f in features if isinstance(train[f].dtype, pd.CategoricalDtype)]
    numbers = [f for f in features if f not in categories]
    preprocess = make_column_transformer(
        (make_pipeline(SimpleImputer(strategy="median"), StandardScaler()), numbers),
        (OneHotEncoder(handle_unknown="ignore"), categories),
    )
    model = make_pipeline(preprocess, LogisticRegression(max_iter=2000))
    return model.fit(train[features], train["TARGET"])


def train_lightgbm(
    train: pd.DataFrame, stop: pd.DataFrame, features: list[str], monotone: dict = MONOTONE
) -> lgb.Booster:
    """Add trees until the early-stopping set has not improved for 100 rounds.

    `monotone` holds the features with a fixed direction; {} trains without constraints.
    """
    params = dict(LGBM_PARAMS)
    if monotone:
        params["monotone_constraints"] = [monotone.get(f, 0) for f in features]  # 0 = free
    train_data = lgb.Dataset(train[features], train["TARGET"])
    stop_data = lgb.Dataset(stop[features], stop["TARGET"], reference=train_data)
    return lgb.train(
        params,
        train_data,
        num_boost_round=3000,
        valid_sets=[stop_data],
        callbacks=[lgb.early_stopping(100, verbose=False)],
    )


def metrics_by_segment(y: np.ndarray, p: np.ndarray, thin: np.ndarray) -> dict:
    return {
        "overall": metrics(y, p),
        "thin_file": metrics(y[thin], p[thin]),
        "with_history": metrics(y[~thin], p[~thin]),
    }


def validation_metrics(stop: pd.DataFrame, calib: pd.DataFrame, predict) -> dict:
    """Validation metrics, each measured on the half that did not influence it.

    The calibration half played no part in choosing the number of trees, so it gives AUC and KS.
    The early-stopping half played no part in fitting the calibration, so it gives the Brier
    score and the calibration gap (the distance between the predicted and actual default rate).
    """
    def by_segment(part: pd.DataFrame, p: np.ndarray) -> dict:
        return metrics_by_segment(
            part["TARGET"].to_numpy(), p, part["is_thin_file"].to_numpy()
        )

    p_stop, thin = predict(stop), stop["is_thin_file"].to_numpy()
    ranking, accuracy = by_segment(calib, predict(calib)), by_segment(stop, p_stop)
    mean_pd = {
        "overall": p_stop.mean(),
        "thin_file": p_stop[thin].mean(),
        "with_history": p_stop[~thin].mean(),
    }
    out = {}
    for s, predicted in mean_pd.items():
        out[f"valid_auc_{s}"] = ranking[s]["auc"]
        out[f"valid_ks_{s}"] = ranking[s]["ks"]
        out[f"valid_brier_{s}"] = accuracy[s]["brier"]
        out[f"valid_calibration_gap_{s}"] = float(abs(predicted - accuracy[s]["default_rate"]))
    return out


def table_hash(table: pd.DataFrame) -> str:
    """Short code that changes if any value or column name in the table changes."""
    rows = pd.util.hash_pandas_object(table, index=False).to_numpy()
    names = ",".join(table.columns).encode()
    return hashlib.sha256(names + rows.tobytes()).hexdigest()[:12]


def data_fingerprint(*parts: pd.DataFrame) -> str:
    """Short code that changes if the applicants or their outcomes change."""
    rows = pd.concat(parts)[["SK_ID_CURR", "TARGET"]].sort_values("SK_ID_CURR")
    return table_hash(rows)


def bootstrap_auc_gain(
    y: np.ndarray, p_new: np.ndarray, p_old: np.ndarray, n_rounds: int = 1000, seed: int = SEED
) -> dict:
    """95% interval for AUC(new) - AUC(old).

    Each round redraws the applicants with replacement and scores BOTH models on the same
    draw (paired), so luck in who was drawn mostly cancels out of the difference.
    """
    rng = np.random.default_rng(seed)
    gains = []
    for _ in range(n_rounds):
        i = rng.integers(0, len(y), len(y))
        gains.append(roc_auc_score(y[i], p_new[i]) - roc_auc_score(y[i], p_old[i]))
    low, high = np.percentile(gains, [2.5, 97.5])
    gain = roc_auc_score(y, p_new) - roc_auc_score(y, p_old)
    return {"gain": float(gain), "low": float(low), "high": float(high), "rounds": n_rounds}


def group_report(y: np.ndarray, p: np.ndarray, group: pd.Series, cutoff: float = 0.10) -> list:
    """Per group: actual and predicted default rate, and who gets approved (PD below cutoff)."""
    df = pd.DataFrame({"y": y, "p": p, "group": group.array, "approved": p < cutoff})
    rows = []
    for name, g in df.groupby("group", observed=True):
        rows.append(
            {
                "group": str(name),
                "n": len(g),
                "default_rate": float(g["y"].mean()),
                "mean_pd": float(g["p"].mean()),
                "approval_rate": float(g["approved"].mean()),
                # Of the people who did repay, how many would have been approved?
                "approval_rate_good_borrowers": float(g.loc[g["y"] == 0, "approved"].mean()),
            }
        )
    return rows


def age_band(age_years: pd.Series) -> pd.Series:
    return pd.cut(
        age_years,
        bins=[0, 30, 40, 50, 60, 120],
        right=False,
        labels=["under 30", "30-39", "40-49", "50-59", "60+"],
    )


def shap_importance(booster: lgb.Booster, rows: pd.DataFrame, top: int = 15) -> list[dict]:
    """Mean absolute SHAP value per feature (LightGBM computes exact SHAP values itself)."""
    features = booster.feature_name()
    # The last column is the base value, not a feature.
    contributions = booster.predict(rows[features], pred_contrib=True)[:, :-1]
    importance = pd.Series(np.abs(contributions).mean(axis=0), index=features)
    return [
        {"feature": f, "source": feature_source(f), "mean_abs_shap": float(v)}
        for f, v in importance.nlargest(top).items()
    ]
