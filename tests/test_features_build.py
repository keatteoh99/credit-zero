import pandas as pd
import pytest

from credit_zero.data.load import drop_post_application_rows
from credit_zero.features.build import NON_FEATURE_COLUMNS, join_features


def test_join_keeps_every_applicant_and_leaves_missing_history_missing():
    application = pd.DataFrame({"SK_ID_CURR": [1, 2, 3]})
    bureau = pd.DataFrame({"SK_ID_CURR": [1], "bureau_loan_count": [4], "has_bureau": [1]})
    installments = pd.DataFrame(
        {"SK_ID_CURR": [2, 99], "inst_count": [7, 1], "has_repayment_history": [1, 1]}
    )

    out = join_features(application, bureau, installments)

    assert out["SK_ID_CURR"].tolist() == [1, 2, 3]
    assert out["has_bureau"].tolist() == [1, 0, 0]
    assert out["is_thin_file"].tolist() == [False, True, True]
    assert out["has_repayment_history"].tolist() == [0, 1, 0]
    assert out["bureau_loan_count"].isna().tolist() == [False, True, True]


def test_join_rejects_duplicate_applicants():
    application = pd.DataFrame({"SK_ID_CURR": [1]})
    bureau = pd.DataFrame({"SK_ID_CURR": [1, 1], "has_bureau": [1, 1]})
    installments = pd.DataFrame({"SK_ID_CURR": [1], "has_repayment_history": [1]})

    with pytest.raises(pd.errors.MergeError):
        join_features(application, bureau, installments)


def test_fairness_columns_label_and_id_are_not_features():
    assert {"CODE_GENDER", "NAME_FAMILY_STATUS", "TARGET", "SK_ID_CURR"} <= set(
        NON_FEATURE_COLUMNS
    )


def test_leakage_guard_drops_future_rows_keeps_missing_dates_and_reports(capsys):
    df = pd.DataFrame({"day": [-1.0, 0.0, 1.0, None]})

    out = drop_post_application_rows(df, ["day"], "demo")

    assert out.index.tolist() == [0, 1, 3]
    assert "removed 1 of 4 rows" in capsys.readouterr().out
