"""Monotonic constraints, on made-up applicants whose data sometimes points the wrong way."""

import numpy as np
import pandas as pd
import pytest

from credit_zero.models.champion import PDModel
from credit_zero.models.monotone_check import RAISES, wrong_way
from credit_zero.models.real import MONOTONE, train_lightgbm
from credit_zero.models.train import calibrate

FEATURES = ["NAME_INCOME_TYPE", "EXT_SOURCE_2", "inst_late_share"]


@pytest.fixture(scope="module")
def table():
    """Risk mostly falls as the score rises, but jumps back up between 0.5 and 0.6."""
    rng = np.random.default_rng(0)
    n = 6000
    score, late = rng.random(n), rng.random(n)
    risk = 0.7 - 0.5 * score + 0.3 * ((score > 0.5) & (score < 0.6)) + 0.2 * late
    table = pd.DataFrame(
        {
            "NAME_INCOME_TYPE": pd.Categorical(rng.choice(["Working", "Pensioner"], n)),
            "EXT_SOURCE_2": np.where(rng.random(n) < 0.1, np.nan, score),
            "inst_late_share": late,
        }
    )
    return table.assign(TARGET=(rng.random(n) < risk).astype(int))


def train_model(table: pd.DataFrame, monotone: dict) -> PDModel:
    train, stop = table[:4000], table[4000:]
    booster = train_lightgbm(train, stop, FEATURES, monotone)
    calibrator = calibrate(booster.predict(stop[FEATURES]), stop["TARGET"].to_numpy())
    return PDModel.from_training(booster, calibrator, train)


def test_constraints_stop_the_pd_from_moving_the_wrong_way(table):
    free, constrained = train_model(table, {}), train_model(table, MONOTONE)

    assert wrong_way(free, table, "EXT_SOURCE_2", 0.1, 0.85)["wrong_way"] > 0.05
    for feature in ["EXT_SOURCE_2", "inst_late_share"]:
        assert wrong_way(constrained, table, feature, 0.1, 1)["wrong_way"] == 0


def test_wrong_way_counts_only_applicants_with_a_value(table):
    result = wrong_way(train_model(table, {}), table, "EXT_SOURCE_2", 0.1, 0.85)

    assert result["n"] == table["EXT_SOURCE_2"].notna().sum()


class FakeModel:
    """The PD equals the feature, so it rises when the feature rises."""

    def __init__(self, feature):
        self.feature = feature

    def predict(self, applicants):
        return applicants[self.feature].to_numpy()


def test_direction_matters():
    people = pd.DataFrame({"EXT_SOURCE_2": [0.1, 0.845], "inst_late_share": [0.1, 0.5]})

    score = wrong_way(FakeModel("EXT_SOURCE_2"), people, "EXT_SOURCE_2", 0.05, 0.85)
    late = wrong_way(FakeModel("inst_late_share"), people, "inst_late_share", 0.05, 1)

    assert (score["wrong_way"], score["wrong_way_over_1_point"]) == (1, 0.5)
    assert score["largest_wrong_move"] == pytest.approx(0.05)
    assert (late["wrong_way"], late["largest_wrong_move"]) == (0, 0)


def test_every_constrained_feature_is_checked():
    assert {feature for feature, *_ in RAISES} == set(MONOTONE)
