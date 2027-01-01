"""The promotion rule, the exported model files and the MLflow registry (all local, no server)."""

import json
import subprocess
import sys

import lightgbm as lgb
import numpy as np
import pandas as pd
import pytest

from credit_zero.models.champion import PDModel, decide_promotion
from credit_zero.models.real import data_fingerprint, validation_metrics
from credit_zero.models.train import calibrate


def fake_metrics(auc: float, gap: float) -> dict:
    return {"valid_auc_overall": auc, "valid_calibration_gap_thin_file": gap}


CHAMPION = fake_metrics(auc=0.770, gap=0.010)
FEATURES = ["income", "loans", "job"]


# ---------- promotion rule ----------


@pytest.mark.parametrize(
    ("auc", "gap", "expected"),
    [
        (0.780, 0.005, True),  # better on both
        (0.770, 0.010, True),  # the same
        (0.769, 0.010, True),  # slightly lower AUC
        (0.768, 0.012, True),  # exactly on both limits
        (0.767, 0.010, False),  # AUC too low
        (0.780, 0.013, False),  # better AUC, but calibration too much worse
        (0.700, 0.050, False),  # worse on both
    ],
)
def test_promotion_rule(auc, gap, expected):
    promoted, reasons = decide_promotion(fake_metrics(auc, gap), CHAMPION)

    assert promoted is expected
    assert any("FAILED" in r for r in reasons) is not expected


def test_first_version_is_promoted():
    assert decide_promotion(fake_metrics(0.6, 0.1), None) == (True, ["there is no champion yet"])


def test_promotion_ignores_test_metrics():
    new = {**CHAMPION, "test_auc_overall": 0.1}

    assert decide_promotion(new, {**CHAMPION, "test_auc_overall": 0.9})[0]


# ---------- the model files ----------


@pytest.fixture(scope="module")
def trained():
    """A tiny model with decimals, whole numbers, text and missing values.

    Returns the model, the training table, the applicants as plain rows and their expected PDs.
    """
    rng = np.random.default_rng(0)
    table = pd.DataFrame(
        {
            "income": rng.normal(size=600).round(3),
            "loans": rng.integers(0, 5, 600),
            "job": pd.Categorical(rng.choice(["Student", "Working"], 600)),
        }
    )
    risk = -table["income"] + (table["job"] == "Student")
    table["TARGET"] = (risk + rng.normal(size=600) > 1).astype(int)
    table.loc[::10, "income"] = np.nan
    booster = lgb.train(
        {"objective": "binary", "verbose": -1, "num_leaves": 4, "seed": 1},
        lgb.Dataset(table[FEATURES], table["TARGET"]),
        num_boost_round=10,
    )
    raw = booster.predict(table[FEATURES])
    calibrator = calibrate(raw, table["TARGET"].to_numpy())
    model = PDModel.from_training(booster, calibrator, table)
    applicants = table[FEATURES].astype({"job": str})
    return model, table, applicants, calibrator.predict(raw)


def test_plain_model_matches_lightgbm_and_sklearn(trained):
    model, _, applicants, expected = trained

    np.testing.assert_allclose(model.predict(applicants), expected, rtol=0, atol=1e-12)


def test_unknown_category_is_scored_as_missing(trained):
    model, *_ = trained
    rows = pd.DataFrame({"income": [0.5, 0.5], "loans": [1, 1], "job": ["Astronaut", None]})

    unknown, missing = model.predict(rows)

    assert unknown == missing


def test_exported_folder_works_without_mlflow(trained, tmp_path):
    model, _, applicants, _ = trained
    model.save(tmp_path / "champion", {"version": "7"})
    applicants.to_json(tmp_path / "applicants.json", orient="records")
    # A fresh Python where "import mlflow" fails, as in the Docker image.
    code = """
import json, sys
from pathlib import Path
sys.modules["mlflow"] = None
import pandas as pd
from credit_zero.models.champion import PDModel
folder = Path(sys.argv[1])
rows = pd.DataFrame(json.loads((folder / "applicants.json").read_text()))
print(json.dumps(PDModel.load(folder / "champion").predict(rows).tolist()))
"""
    run = subprocess.run(
        [sys.executable, "-c", code, str(tmp_path)], capture_output=True, text=True, check=False
    )

    assert run.returncode == 0, run.stderr
    assert json.loads(run.stdout) == model.predict(applicants).tolist()
    assert PDModel.load(tmp_path / "champion").ranges == model.ranges
    assert sorted(f.name for f in (tmp_path / "champion").iterdir()) == [
        "calibration.json",
        "features.json",
        "metadata.json",
        "model.txt",
    ]


# ---------- validation metrics ----------


def test_each_validation_metric_uses_the_right_half():
    stop = pd.DataFrame({"TARGET": [0, 1] * 2, "is_thin_file": [True] * 2 + [False] * 2})
    calib = stop.copy()
    stop["p"] = [0.5, 0.9, 0.5, 0.5]  # thin-file: predicted 0.7, actual 0.5
    calib["p"] = [0.1, 0.9, 0.9, 0.1]  # right order for thin-file, wrong for the others

    out = validation_metrics(stop, calib, lambda part: part["p"].to_numpy())

    assert (out["valid_auc_thin_file"], out["valid_auc_with_history"]) == (1.0, 0.0)
    assert out["valid_calibration_gap_thin_file"] == pytest.approx(0.2)
    assert out["valid_calibration_gap_with_history"] == 0


def test_fingerprint_ignores_order_but_not_outcomes():
    a = pd.DataFrame({"SK_ID_CURR": [1, 2], "TARGET": [0, 1]})

    assert data_fingerprint(a) == data_fingerprint(a[::-1])
    assert data_fingerprint(a) != data_fingerprint(a.assign(TARGET=[1, 1]))


# ---------- MLflow registry, in a temporary folder ----------


def test_register_promote_and_keep_the_champion(trained, tmp_path, capsys):
    mlflow = pytest.importorskip("mlflow")
    from credit_zero.models.champion import typical_applicant
    from credit_zero.models.registry import print_result, register_run
    from credit_zero.models.training import TrainingRun
    from credit_zero.paths import Paths

    model, table, applicants, _ = trained

    def register(metrics, data="same", model_code="code1"):
        run = TrainingRun(
            model=model,
            example=typical_applicant(table, model),
            params={"validation_data": data},
            metrics=metrics,
            results={"calibration_bins": {"overall": [{"n": 1}]}, "top_features": [{"n": 1}]},
            data_hash=data,
            settings={"trees": 10},
        )
        git = {"commit": "abc123", "dirty": True, "model_code": model_code}
        return register_run(Paths(tmp_path), run, git)

    first = register(CHAMPION)
    second = register(fake_metrics(auc=0.5, gap=0.2), data="other")

    assert (first["promoted"], first["champion_version"]) == (True, "1")
    assert (second["promoted"], second["version"], second["champion_version"]) == (False, "2", "1")
    assert second["best_auc"] == 0.770
    assert "different validation data" in second["reasons"][-1]

    print_result(second)
    assert "NOT PROMOTED" in capsys.readouterr().out

    repeat = register(CHAMPION)
    assert (repeat["version"], repeat["promoted"], repeat["champion_version"]) == (None, False, "1")
    unsaved_code = register(CHAMPION, model_code=None)  # cannot be proven identical
    assert (unsaved_code["version"], unsaved_code["promoted"]) == ("3", True)

    tags = mlflow.get_run(first["run_id"]).data.tags
    assert (tags["git_commit"], tags["uncommitted_changes"]) == ("abc123", "True")
    metadata = PDModel.metadata(tmp_path / "models" / "champion")
    assert (metadata["version"], metadata["git_commit"]) == ("3", "abc123")
    assert metadata["validation_metrics"] == CHAMPION

    reloaded = mlflow.pyfunc.load_model("models:/credit-zero-pd@champion")
    np.testing.assert_array_equal(reloaded.predict(applicants), model.predict(applicants))


def test_git_state(tmp_path):
    pytest.importorskip("mlflow")
    from credit_zero.models.registry import git_state

    def git(*args):
        subprocess.run(
            ["git", "-c", "user.name=t", "-c", "user.email=t@example.com", *args],
            cwd=tmp_path, check=True, capture_output=True,
        )  # fmt: skip

    git("init")
    (tmp_path / "a.txt").write_text("1")
    git("add", ".")
    git("commit", "-m", "first")
    clean = git_state(tmp_path)
    (tmp_path / "a.txt").write_text("2")

    assert len(clean["commit"]) == 40
    assert clean["dirty"] is False
    assert git_state(tmp_path) == {"commit": clean["commit"], "dirty": True, "model_code": None}


def test_model_code_commit_ignores_other_files(tmp_path):
    pytest.importorskip("mlflow")
    from credit_zero.models.registry import git_state

    def commit(file, text):
        path = tmp_path / file
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text)
        for args in (["add", "."], ["commit", "-m", file]):
            subprocess.run(
                ["git", "-c", "user.name=t", "-c", "user.email=t@example.com", *args],
                cwd=tmp_path, check=True, capture_output=True,
            )  # fmt: skip
        return git_state(tmp_path)

    subprocess.run(["git", "init"], cwd=tmp_path, check=True, capture_output=True)
    model = commit("src/credit_zero/models/a.py", "1")
    readme = commit("README.md", "text")
    changed = commit("src/credit_zero/models/a.py", "2")

    assert model["model_code"] == model["commit"]
    assert readme["model_code"] == model["commit"] != readme["commit"]
    assert changed["model_code"] == changed["commit"]
