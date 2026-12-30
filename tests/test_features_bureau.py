import pandas as pd
import pytest

from credit_zero.features.bureau import build_bureau_features


@pytest.fixture
def bureau():
    # Applicant 1 has three loans, applicant 2 has one loan with mostly unknown values.
    return pd.DataFrame(
        {
            "SK_ID_CURR": [1, 1, 1, 2],
            "CREDIT_ACTIVE": ["Active", "Closed", "Sold", "Active"],
            "DAYS_CREDIT": [-100, -500, -900, -50],
            "DAYS_CREDIT_UPDATE": [-10, -400, -800, -5],
            "CREDIT_DAY_OVERDUE": [0, 7, 0, 0],
            "AMT_CREDIT_MAX_OVERDUE": [0.0, 50.0, None, None],
            "AMT_CREDIT_SUM": [1000.0, 500.0, 1500.0, 0.0],
            "AMT_CREDIT_SUM_DEBT": [300.0, -20.0, None, None],
        }
    )


def features_by_id(bureau):
    return build_bureau_features(bureau).set_index("SK_ID_CURR")


def test_counts_amounts_and_recency(bureau):
    one = features_by_id(bureau).loc[1]

    assert one["bureau_loan_count"] == 3
    assert one["bureau_active_count"] == 1
    assert one["bureau_closed_count"] == 1
    assert one["bureau_credit_total"] == 3000
    assert one["bureau_credit_mean"] == 1000
    assert one["bureau_max_days_overdue"] == 7
    assert one["bureau_days_since_last_credit"] == 100
    assert one["has_bureau"] == 1


def test_debt_clips_negatives_and_ratio_uses_only_loans_with_known_debt(bureau):
    one = features_by_id(bureau).loc[1]

    assert one["bureau_debt_total"] == 300  # -20 counts as 0
    assert one["bureau_debt_to_credit"] == pytest.approx(300 / 1500)


def test_overdue_share_only_uses_loans_where_it_is_known(bureau):
    out = features_by_id(bureau)

    assert out.loc[1, "bureau_overdue_known_count"] == 2
    assert out.loc[1, "bureau_ever_overdue_share"] == 0.5
    assert out.loc[2, "bureau_overdue_known_count"] == 0
    assert pd.isna(out.loc[2, "bureau_ever_overdue_share"])


def test_unknown_debt_stays_missing(bureau):
    two = features_by_id(bureau).loc[2]

    assert pd.isna(two["bureau_debt_total"])
    assert pd.isna(two["bureau_debt_to_credit"])


def test_zero_credit_gives_missing_ratio_not_infinity(bureau):
    bureau["AMT_CREDIT_SUM_DEBT"] = 10.0

    assert pd.isna(features_by_id(bureau).loc[2, "bureau_debt_to_credit"])


def test_rows_updated_after_application_are_removed(bureau):
    bureau.loc[0, "DAYS_CREDIT_UPDATE"] = 3

    assert features_by_id(bureau).loc[1, "bureau_loan_count"] == 2
