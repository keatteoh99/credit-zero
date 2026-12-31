"""Probability-of-default (PD) model: baseline, LightGBM, calibration, evaluation, reason codes."""

from __future__ import annotations

import lightgbm as lgb
import numpy as np
import pandas as pd
import shap
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, roc_auc_score, roc_curve
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

# What a lender sees without bank statements: the form and the credit bureau
TRADITIONAL = ["age", "is_gig", "is_self_employed", "has_bureau", "bureau_late_ratio",
               "n_prior_loans", "ext_score", "declared_income", "loan_amount", "tenure_months",
               "installment", "dsr_declared"]
# What the extraction step adds from the bank statements
STATEMENT = ["avg_monthly_inflow", "avg_balance", "monthly_rent", "bounced_count",
             "inflow_volatility", "dsr_actual", "income_gap"]
FEATURES = TRADITIONAL + STATEMENT

LABELS = {
    "age": "Age", "is_gig": "Gig worker", "is_self_employed": "Self-employed",
    "has_bureau": "Has credit bureau history", "bureau_late_ratio": "Late payments in bureau history",
    "n_prior_loans": "Number of past loans", "ext_score": "External credit score",
    "declared_income": "Declared income", "loan_amount": "Loan amount", "tenure_months": "Loan tenure",
    "installment": "Monthly instalment", "dsr_declared": "Debt service ratio (declared income)",
    "avg_monthly_inflow": "Average monthly inflow", "avg_balance": "Average account balance",
    "monthly_rent": "Monthly rent", "bounced_count": "Bounced payments",
    "inflow_volatility": "Income volatility", "dsr_actual": "Debt service ratio (actual inflow)",
    "income_gap": "Declared vs actual income gap",
}


def build_features(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    out["is_gig"] = (out["employment_type"] == "gig").astype(int)
    out["is_self_employed"] = (out["employment_type"] == "self_employed").astype(int)
    out["has_bureau"] = out["has_bureau"].astype(int)
    out["dsr_declared"] = out["installment"] / out["declared_income"]
    out["dsr_actual"] = (out["installment"] + out["monthly_rent"]) / out["avg_monthly_inflow"]
    out["income_gap"] = out["declared_income"] / out["avg_monthly_inflow"]
    return out


def ks_stat(y: np.ndarray, p: np.ndarray) -> float:
    fpr, tpr, _ = roc_curve(y, p)
    return float(np.max(tpr - fpr))


def metrics(y: np.ndarray, p: np.ndarray) -> dict:
    return {"auc": float(roc_auc_score(y, p)), "ks": float(ks_stat(y, p)),
            "brier": float(brier_score_loss(y, p)), "n": len(y), "default_rate": float(np.mean(y))}


def train_baseline(train: pd.DataFrame):
    """Logistic regression on traditional data only (what many lenders start with)."""
    X = train[TRADITIONAL].fillna(train[TRADITIONAL].median())
    model = make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000))
    model.fit(X, train["default"])
    medians = train[TRADITIONAL].median()
    return lambda df: model.predict_proba(df[TRADITIONAL].fillna(medians))[:, 1]


def train_lgbm(train: pd.DataFrame, valid: pd.DataFrame, features: list[str], seed: int = 7):
    params = {
        "objective": "binary", "learning_rate": 0.03, "num_leaves": 15, "min_child_samples": 60,
        "feature_fraction": 0.8, "bagging_fraction": 0.8, "bagging_freq": 1, "lambda_l2": 5.0,
        "verbose": -1, "seed": seed,
    }
    dtrain = lgb.Dataset(train[features], train["default"])
    dvalid = lgb.Dataset(valid[features], valid["default"])
    booster = lgb.train(params, dtrain, num_boost_round=2000, valid_sets=[dvalid],
                        callbacks=[lgb.early_stopping(100, verbose=False)])
    return booster


def calibrate(raw_valid: np.ndarray, y_valid: np.ndarray) -> IsotonicRegression:
    """Isotonic calibration fitted on the validation set, so PDs match observed default rates."""
    iso = IsotonicRegression(out_of_bounds="clip", y_min=0.001, y_max=0.999)
    iso.fit(raw_valid, y_valid)
    return iso


def calibration_table(y: np.ndarray, p: np.ndarray, bins: int = 10) -> list[dict]:
    q = pd.qcut(p, bins, labels=False, duplicates="drop")
    t = pd.DataFrame({"y": y, "p": p, "bin": q}).groupby("bin").agg(
        predicted=("p", "mean"), observed=("y", "mean"), n=("y", "size"))
    return t.reset_index(drop=True).to_dict("records")


def describe(feature: str, value) -> str:
    """Plain-language reason that respects the applicant's actual value."""
    missing = value is None or (isinstance(value, float) and np.isnan(value))
    if feature in ("bureau_late_ratio", "n_prior_loans", "has_bureau") and (missing or value == 0):
        return "No credit bureau history"
    if feature == "ext_score" and missing:
        return "No external credit score"
    if feature == "bounced_count" and value == 0:
        return "No bounced payments"
    if missing:
        return f"{LABELS[feature]} not available"
    return LABELS[feature]


def reason_codes(booster, X: pd.DataFrame, top: int = 3) -> list[dict]:
    """SHAP contributions per applicant -> top risk-raising and risk-lowering reasons."""
    names = booster.feature_name()
    explainer = shap.TreeExplainer(booster)
    values = explainer.shap_values(X[names])
    rows = X[names].to_dict("records")
    out = []
    for i in range(len(X)):
        contrib = pd.Series(values[i], index=names)
        contrib = contrib[contrib.abs() > 1e-6]
        up = contrib.sort_values(ascending=False).head(top)
        down = contrib.sort_values().head(top)

        def label(f: str, row: dict = rows[i]) -> str:
            return describe(f, row[f])

        out.append({
            "raises_risk": [{"feature": f, "label": label(f), "impact": round(float(v), 3)}
                            for f, v in up.items() if v > 0],
            "lowers_risk": [{"feature": f, "label": label(f), "impact": round(float(v), 3)}
                            for f, v in down.items() if v < 0],
            "all": {f: round(float(v), 4) for f, v in contrib.items()},
        })
    return out


def global_importance(booster, X: pd.DataFrame) -> list[dict]:
    values = shap.TreeExplainer(booster).shap_values(X[booster.feature_name()])
    imp = pd.Series(np.abs(values).mean(axis=0), index=booster.feature_name()).sort_values(ascending=False)
    return [{"feature": f, "label": LABELS[f], "mean_abs_shap": round(float(v), 4),
             "source": "Bank statement" if f in STATEMENT else "Form + bureau"} for f, v in imp.items()]
