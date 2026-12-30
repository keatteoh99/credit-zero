import pandas as pd
import pytest

from credit_zero.features.application import build_application_features


@pytest.fixture
def apps():
    return pd.DataFrame(
        {
            "SK_ID_CURR": [1, 2, 3],
            "DAYS_BIRTH": [-14610, -7305, -21915],  # 40, 20 and 60 years
            "DAYS_EMPLOYED": [-1461, 0, 365243],
            "AMT_CREDIT": [200.0, 100.0, 300.0],
            "AMT_INCOME_TOTAL": [100.0, 50.0, 100.0],
            "AMT_ANNUITY": [20.0, 5.0, None],
            "AMT_GOODS_PRICE": [160.0, 100.0, None],
            "CNT_FAM_MEMBERS": [4.0, 1.0, 2.0],
            "EXT_SOURCE_1": [0.1, None, None],
            "EXT_SOURCE_2": [0.2, 0.5, None],
            "EXT_SOURCE_3": [0.3, None, None],
            "NAME_CONTRACT_TYPE": ["Cash loans"] * 3,
            "NAME_INCOME_TYPE": ["Working", "Working", "Pensioner"],
            "NAME_EDUCATION_TYPE": ["Higher education"] * 3,
            "NAME_HOUSING_TYPE": ["House / apartment"] * 3,
            "REGION_RATING_CLIENT": [1, 2, 3],
            "FLAG_OWN_CAR": ["Y", "N", "N"],
            "FLAG_OWN_REALTY": ["N", "Y", "Y"],
            "CODE_GENDER": ["F", "M", "F"],
            "NAME_FAMILY_STATUS": ["Married", "Single / not married", "Widow"],
        }
    )


def test_age_and_employment(apps):
    out = build_application_features(apps)

    assert out["age_years"].tolist() == [40, 20, 60]
    assert out["employment_years"][:2].tolist() == [4, 0]


def test_365243_becomes_missing_with_a_flag(apps):
    out = build_application_features(apps)

    assert out["employment_years"].isna().tolist() == [False, False, True]
    assert out["is_not_employed"].tolist() == [0, 0, 1]


def test_ratios(apps):
    first = build_application_features(apps).iloc[0]

    assert first["credit_to_income"] == 2.0
    assert first["annuity_to_income"] == 0.2
    assert first["credit_to_goods"] == 1.25
    assert first["income_per_family_member"] == 25.0


def test_missing_ext_sources_are_counted_and_flags_are_numeric(apps):
    out = build_application_features(apps)

    assert out["ext_source_missing_count"].tolist() == [0, 2, 3]
    assert out["owns_car"].tolist() == [1, 0, 0]
    assert out["owns_realty"].tolist() == [0, 1, 1]
