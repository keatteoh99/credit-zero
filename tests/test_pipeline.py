"""The whole pipeline on small made-up files in a temporary folder."""

import shutil
import subprocess

import numpy as np
import pandas as pd
import pytest

pytest.importorskip("mlflow")

from credit_zero import pipeline
from credit_zero.data.schemas import CATEGORIES
from credit_zero.models import registry
from credit_zero.models.champion import read_json
from credit_zero.paths import Paths

N = 3000


def write_raw_files(folder) -> None:
    """Random applicants whose default risk depends a little on income and late payments."""
    rng = np.random.default_rng(0)
    ids = np.arange(1, N + 1)
    score = rng.uniform(0.05, 0.95, N)
    risk = 1 / (1 + np.exp(1.2 + 1.5 * (score - 0.5)))
    credit = rng.uniform(1e5, 1e6, N).round()
    apps = pd.DataFrame(
        {
            "SK_ID_CURR": ids,
            "TARGET": (rng.random(N) < risk).astype(int),
            "AMT_CREDIT": credit,
            "AMT_INCOME_TOTAL": rng.uniform(5e4, 5e5, N).round(),
            "AMT_ANNUITY": (credit / 20).round(),
            "AMT_GOODS_PRICE": credit,
            "REGION_RATING_CLIENT": rng.integers(1, 4, N),
            "EXT_SOURCE_1": np.where(rng.random(N) < 0.5, np.nan, score),
            "EXT_SOURCE_2": score,
            "EXT_SOURCE_3": rng.random(N),
            "CNT_FAM_MEMBERS": rng.integers(1, 5, N).astype(float),
            "DAYS_BIRTH": -rng.integers(21 * 366, 69 * 365, N),
            "DAYS_EMPLOYED": -rng.integers(0, 5000, N),
            "FLAG_OWN_CAR": rng.choice(["Y", "N"], N),
            "FLAG_OWN_REALTY": rng.choice(["Y", "N"], N),
            **{name: rng.choice(values[:2], N) for name, values in CATEGORIES.items()},
        }
    )
    has_bureau = ids[rng.random(N) < 0.7]
    bureau = pd.DataFrame(
        {
            "SK_ID_CURR": has_bureau,
            "CREDIT_ACTIVE": rng.choice(["Active", "Closed"], len(has_bureau)),
            "DAYS_CREDIT": -rng.integers(1, 2000, len(has_bureau)),
            "DAYS_CREDIT_UPDATE": -1,
            "CREDIT_DAY_OVERDUE": 0,
            "AMT_CREDIT_MAX_OVERDUE": 0.0,
            "AMT_CREDIT_SUM": 1000.0,
            "AMT_CREDIT_SUM_DEBT": rng.uniform(0, 1000, len(has_bureau)).round(),
        }
    )
    installments = pd.DataFrame(
        {
            "SK_ID_CURR": ids,
            "SK_ID_PREV": ids,
            "NUM_INSTALMENT_VERSION": 1.0,
            "NUM_INSTALMENT_NUMBER": 1,
            "DAYS_INSTALMENT": -60.0,
            "DAYS_ENTRY_PAYMENT": -60.0 + rng.integers(-5, 6, N),
            "AMT_INSTALMENT": 100.0,
            "AMT_PAYMENT": 100.0,
        }
    )
    folder.mkdir(parents=True, exist_ok=True)
    apps.to_csv(folder / "application_train.csv", index=False)
    bureau.to_csv(folder / "bureau.csv", index=False)
    installments.to_csv(folder / "installments_payments.csv", index=False)


def git(root, *args) -> None:
    subprocess.run(
        ["git", "-c", "user.name=t", "-c", "user.email=t@example.com", *args],
        cwd=root, check=True, capture_output=True,
    )  # fmt: skip


def summary(capsys) -> dict[str, str]:
    """Step name -> its line in the summary, plus the last lines."""
    lines = capsys.readouterr().out.split("=== Summary ===")[1].splitlines()
    return {line[:20].strip().split(":")[0]: line for line in lines if line}


def result_files(paths: Paths) -> dict[str, bytes]:
    files = [paths.model_results, paths.age_results, paths.policy_results, paths.readme]
    return {f.name: f.read_bytes() for f in [*files, paths.demo / "index.html"]}


@pytest.fixture(scope="module")
def project(tmp_path_factory) -> Paths:
    """A small copy of the project, as its own git repository."""
    paths = Paths(tmp_path_factory.mktemp("project"))
    real = Paths()
    write_raw_files(paths.raw)
    (paths.root / "data" / "processed").mkdir()
    paths.demo.mkdir()
    for file in ["demo/index.template.html", "demo/demo_data.json", "README.md", ".gitignore"]:
        shutil.copy(real.root / file, paths.root / file)
    code = paths.root / "src" / "credit_zero" / "models" / "code.py"
    code.parent.mkdir(parents=True)
    code.write_text("# stands for the model code")
    git(paths.root, "init")
    git(paths.root, "add", ".")
    git(paths.root, "commit", "-m", "code")
    return paths


# These tests run in order on the same project, as a person would use it.


def test_first_run_builds_everything(project, capsys):
    assert pipeline.run_pipeline(project)

    lines = summary(capsys)
    assert "PROMOTED to champion" in lines["Register"]
    assert "credit-zero-pd v1" in lines["Champion"]
    versions = [
        read_json(p)["model"]["version"]
        for p in (project.model_results, project.age_results, project.policy_results)
    ]
    assert versions == ["1", "1", "1"]
    assert read_json(project.champion / "policy.json")["model_version"] == "1"
    commit = read_json(project.policy_results)["model"]["commit"]
    assert commit in (project.demo / "index.html").read_text(encoding="utf-8")
    assert commit[:7] in project.readme.read_text(encoding="utf-8")


def test_resume_skips_everything_that_is_up_to_date(project, capsys):
    assert pipeline.run_pipeline(project, resume=True)

    lines = summary(capsys)
    for step in ["Validate raw data", "Build features", "Train and evaluate", "Register"]:
        assert "skipped" in lines[step]
    assert "skipped" in lines["Policy simulator"]
    assert lines["Changed"] == "Changed: nothing"


def test_identical_model_is_not_registered_again(project, capsys):
    # Committing results must not make the same model look new.
    git(project.root, "add", ".")
    git(project.root, "commit", "-m", "results")

    assert pipeline.run_pipeline(project)

    lines = summary(capsys)
    assert "identical to the champion" in lines["Register"]
    assert "fairness results are reused" in lines["Age check"]
    assert "credit-zero-pd v1" in lines["Champion"]
    assert lines["Changed"] == "Changed: nothing"


def test_model_that_is_not_promoted_changes_no_results(project, capsys, monkeypatch):
    before = result_files(project)
    code = project.root / "src" / "credit_zero" / "models" / "code.py"
    code.write_text("# changed model code")
    monkeypatch.setattr(registry, "decide_promotion", lambda new, old: (False, ["FAILED: worse"]))

    assert pipeline.run_pipeline(project, skip_demo=True)

    lines = summary(capsys)
    assert "v2 trained but NOT PROMOTED; champion stays v1" in lines["Register"]
    assert "using champion v1" in lines["Policy simulator"]
    assert "--skip-demo" in lines["Rebuild demo page"]
    assert result_files(project) == before


def test_bad_data_stops_the_pipeline(project, capsys):
    before = result_files(project)
    file = project.raw / "application_train.csv"
    apps = pd.read_csv(file)
    apps.assign(TARGET=2).to_csv(file, index=False)

    assert not pipeline.run_pipeline(project)

    lines = summary(capsys)
    assert "FAILED" in lines["Validate raw data"]
    assert "not run" in lines["Rebuild demo page"]
    assert result_files(project) == before


# ---------- small pieces ----------


def test_is_fresh(tmp_path):
    import os

    old, new = tmp_path / "old", tmp_path / "new"
    for file, time in [(old, 100), (new, 200)]:
        file.write_text("x")
        os.utime(file, (time, time))

    assert pipeline.is_fresh([new], [old])
    assert not pipeline.is_fresh([old], [new])
    assert not pipeline.is_fresh([tmp_path / "missing"], [old])
