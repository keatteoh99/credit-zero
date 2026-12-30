"""Features from the application form (application_train.csv): one row per applicant."""

import pandas as pd

# Home Credit writes 365243 (about 1,000 years) in DAYS_EMPLOYED for people without a job.
NOT_EMPLOYED_CODE = 365243

EXT_SOURCES = ["EXT_SOURCE_1", "EXT_SOURCE_2", "EXT_SOURCE_3"]

RAW_FEATURES = [
    "AMT_CREDIT",
    "AMT_INCOME_TOTAL",
    "NAME_CONTRACT_TYPE",
    "NAME_INCOME_TYPE",
    "NAME_EDUCATION_TYPE",
    "NAME_HOUSING_TYPE",
    "REGION_RATING_CLIENT",
]

# Kept in the table to check outcomes across groups, never used as model inputs.
FAIRNESS_ONLY_COLUMNS = ["CODE_GENDER", "NAME_FAMILY_STATUS"]


def build_application_features(apps: pd.DataFrame) -> pd.DataFrame:
    """Return application features, plus the fairness-only columns, keyed by SK_ID_CURR."""
    out = apps[["SK_ID_CURR"] + RAW_FEATURES + EXT_SOURCES + FAIRNESS_ONLY_COLUMNS].copy()

    out["age_years"] = -apps["DAYS_BIRTH"] / 365.25

    not_employed = apps["DAYS_EMPLOYED"] == NOT_EMPLOYED_CODE
    out["is_not_employed"] = not_employed.astype(int)
    out["employment_years"] = -apps["DAYS_EMPLOYED"].mask(not_employed) / 365.25

    out["credit_to_income"] = apps["AMT_CREDIT"] / apps["AMT_INCOME_TOTAL"]
    out["annuity_to_income"] = apps["AMT_ANNUITY"] / apps["AMT_INCOME_TOTAL"]
    out["credit_to_goods"] = apps["AMT_CREDIT"] / apps["AMT_GOODS_PRICE"]
    out["income_per_family_member"] = apps["AMT_INCOME_TOTAL"] / apps["CNT_FAM_MEMBERS"]

    out["ext_source_missing_count"] = apps[EXT_SOURCES].isna().sum(axis=1)

    out["owns_car"] = (apps["FLAG_OWN_CAR"] == "Y").astype(int)
    out["owns_realty"] = (apps["FLAG_OWN_REALTY"] == "Y").astype(int)
    return out
