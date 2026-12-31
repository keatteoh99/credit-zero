import numpy as np
import pandas as pd
import pytest

from credit_zero.models.real import (
    age_band,
    bootstrap_auc_gain,
    feature_sets,
    group_report,
    make_splits,
    metrics_by_segment,
)
from credit_zero.models.train import metrics


@pytest.fixture
def table():
    # 1,000 applicants, 10% default. The index does not start at 0, as after filtering.
    return pd.DataFrame(
        {"SK_ID_CURR": range(5000, 6000), "TARGET": [1] * 100 + [0] * 900},
        index=range(200, 1200),
    )


def test_split_covers_everyone_once_with_the_right_sizes(table):
    splits = make_splits(table)

    assert not splits["SK_ID_CURR"].duplicated().any()
    assert set(splits["SK_ID_CURR"]) == set(table["SK_ID_CURR"])
    assert splits["split"].value_counts().to_dict() == {
        "train": 700,
        "test": 150,
        "valid_stop": 75,
        "valid_calib": 75,
    }


def test_split_is_stratified_and_repeatable(table):
    splits = make_splits(table)
    default_rates = splits.merge(table).groupby("split")["TARGET"].mean()

    assert default_rates.between(0.09, 0.11).all()
    pd.testing.assert_frame_equal(splits, make_splits(table))


def test_metrics_on_hand_checked_values():
    y = np.array([0, 0, 1, 1])

    perfect = metrics(y, np.array([0.0, 0.0, 1.0, 1.0]))
    assert (perfect["auc"], perfect["ks"], perfect["brier"]) == (1.0, 1.0, 0.0)

    # 3 of the 4 good/bad pairs are in the right order.
    mixed = metrics(y, np.array([0.1, 0.4, 0.3, 0.8]))
    assert mixed["auc"] == 0.75
    assert mixed["ks"] == 0.5


def test_metrics_by_segment_uses_the_right_rows():
    y = np.array([0, 1, 0, 1])
    p = np.array([0.1, 0.9, 0.9, 0.1])  # right for the first two, wrong for the last two
    thin = np.array([True, True, False, False])

    out = metrics_by_segment(y, p, thin)

    assert (out["thin_file"]["auc"], out["with_history"]["auc"]) == (1.0, 0.0)


def test_feature_sets():
    columns = [
        "SK_ID_CURR", "TARGET", "is_thin_file", "CODE_GENDER", "NAME_FAMILY_STATUS",
        "age_years", "EXT_SOURCE_1", "EXT_SOURCE_2", "EXT_SOURCE_3", "ext_source_missing_count",
        "has_bureau", "bureau_loan_count", "has_repayment_history", "inst_late_share",
    ]  # fmt: skip
    sets = feature_sets(columns)

    assert sets["a"] == sets["b"] == columns[5:10]
    assert sets["c"] == columns[5:]
    assert sets["d"] == ["age_years", *columns[10:]]
    assert sets["e"] == columns[5:12]


def test_bootstrap_gain_is_zero_for_equal_models_and_positive_for_a_better_one():
    rng = np.random.default_rng(0)
    y = np.array([0, 1] * 100)
    noise = rng.random(200)

    same = bootstrap_auc_gain(y, noise, noise, n_rounds=50)
    assert (same["gain"], same["low"], same["high"]) == (0, 0, 0)

    better = bootstrap_auc_gain(y, y + noise, noise, n_rounds=50)
    assert better["low"] > 0


def test_group_report():
    y = np.array([0, 0, 1, 0])
    p = np.array([0.05, 0.20, 0.30, 0.10])

    a, b = group_report(y, p, pd.Series(["A", "A", "A", "B"]), cutoff=0.10)

    assert a["n"] == 3
    assert a["default_rate"] == pytest.approx(1 / 3)
    assert a["approval_rate"] == pytest.approx(1 / 3)
    assert a["approval_rate_good_borrowers"] == 0.5
    assert b["approval_rate"] == 0  # exactly at the cutoff is not approved


def test_age_band_edges():
    assert age_band(pd.Series([29.9, 30.0, 60.0])).tolist() == ["under 30", "30-39", "60+"]
