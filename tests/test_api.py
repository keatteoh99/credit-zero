"""The scoring API, with a tiny model trained on made-up applicants."""

import json
import subprocess
import sys

import lightgbm as lgb
import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

from credit_zero.api.app import create_app
from credit_zero.api.reasons import LABELS, top_reasons
from credit_zero.api.schemas import Applicant
from credit_zero.data.schemas import CATEGORIES, FEATURE_SCHEMA
from credit_zero.features.build import NON_FEATURE_COLUMNS
from credit_zero.models.champion import POLICY_FILE, PDModel, read_json, write_json
from credit_zero.models.train import calibrate
from credit_zero.paths import Paths

FEATURES = list(Applicant.model_fields)
WHOLE_NUMBERS = [f for f in FEATURES if Applicant.model_fields[f].annotation is int]
EXAMPLES = Paths().root / "examples" / "applicants.json"


def save_policy(folder, approve_below: float, decline_from: float, version: str = "9") -> None:
    policy = {"approve_below": approve_below, "decline_from": decline_from, "refer_share": 0.5}
    write_json(folder / POLICY_FILE, {"model_version": version, **policy})


@pytest.fixture(scope="module")
def champion(tmp_path_factory):
    """A champion folder with a tiny model. Risk rises as EXT_SOURCE_2 falls."""
    rng = np.random.default_rng(0)
    n = 400
    table = pd.DataFrame({f: rng.uniform(0, 1, n) for f in FEATURES})
    table["AMT_CREDIT"] = rng.uniform(1000, 9000, n)
    for f in WHOLE_NUMBERS:
        table[f] = rng.integers(0, 2, n)
    for f in CATEGORIES.keys() & set(FEATURES):
        table[f] = pd.Categorical(rng.choice(CATEGORIES[f][:2], n))
    target = (rng.random(n) > table["EXT_SOURCE_2"]).astype(int)
    booster = lgb.train(
        {"objective": "binary", "verbose": -1, "num_leaves": 4, "seed": 1},
        lgb.Dataset(table, target),
        num_boost_round=20,
    )
    calibrator = calibrate(booster.predict(table), target.to_numpy())
    folder = tmp_path_factory.mktemp("model") / "champion"
    metadata = {"model_name": "tiny", "version": "9", "git_commit": "abc"}
    PDModel.from_training(booster, calibrator, table).save(folder, metadata)
    save_policy(folder, 0.3, 0.6)
    return folder


@pytest.fixture(scope="module")
def client(champion):
    return TestClient(create_app(champion))


@pytest.fixture
def applicant() -> dict:
    values = dict.fromkeys(FEATURES, 0.5)
    values |= dict.fromkeys(WHOLE_NUMBERS, 0)
    values |= {f: CATEGORIES[f][0] for f in CATEGORIES.keys() & set(FEATURES)}
    return values | {"AMT_CREDIT": 4000.0, "has_bureau": 1, "has_repayment_history": 1}


# ---------- decisions ----------


def test_health(client):
    expected = {"status": "ok", "model_version": "tiny v9", "model_commit": "abc"}

    assert client.get("/health").json() == expected


@pytest.mark.parametrize(
    ("approve_below", "decline_from", "decision", "limit", "effect"),
    [
        (1.0, 1.0, "approve", 4000, "lowered the risk"),
        (0.0, 1.0, "refer", 2000, "raised the risk"),
        (0.0, 0.0, "decline", 0, "raised the risk"),
    ],
)
def test_decision_limit_and_reasons(
    champion, applicant, approve_below, decline_from, decision, limit, effect
):
    save_policy(champion, approve_below, decline_from)
    try:
        answer = TestClient(create_app(champion)).post("/score", json=applicant).json()
    finally:
        save_policy(champion, 0.3, 0.6)

    assert (answer["decision"], answer["suggested_limit"]) == (decision, limit)
    assert answer["model_version"] == "tiny v9"
    assert 1 <= len(answer["reasons"]) <= 3
    assert all(effect in reason for reason in answer["reasons"])


def test_pd_matches_the_model_exactly(client, champion, applicant):
    expected = PDModel.load(champion).predict(pd.DataFrame([applicant]))[0]

    assert client.post("/score", json=applicant).json()["pd"] == expected


def test_null_is_accepted_where_training_had_gaps(client, applicant):
    answer = client.post("/score", json=applicant | {"EXT_SOURCE_1": None})

    assert answer.status_code == 200
    assert answer.json()["pd"] is not None


# ---------- unusual values: refer, never crash ----------


@pytest.mark.parametrize(
    ("change", "expected"),
    [
        ({"NAME_INCOME_TYPE": "Pilot"}, "Income type: 'Pilot' was not seen in training"),
        ({"AMT_CREDIT": 1e9}, "Loan size: 1,000,000,000 is outside the training range"),
        ({"credit_to_income": -1.0}, "Loan size compared with income: -1 is outside"),
        ({"owns_car": 7}, "Owns a car: 7 is outside the training range (no to yes)"),
    ],
)
def test_values_the_model_never_saw_are_referred(client, applicant, change, expected):
    response = client.post("/score", json=applicant | change)
    answer = response.json()

    assert response.status_code == 200
    assert (answer["decision"], answer["pd"], answer["suggested_limit"]) == ("refer", None, None)
    assert len(answer["reasons"]) == 1
    assert expected in answer["reasons"][0]


# ---------- invalid input: 422 ----------


@pytest.mark.parametrize(
    ("change", "field"),
    [
        ({"AMT_CREDIT": "4000"}, "AMT_CREDIT"),
        ({"AMT_CREDIT": None}, "AMT_CREDIT"),
        ({"owns_car": True}, "owns_car"),
        ({"NAME_INCOME_TYPE": 3}, "NAME_INCOME_TYPE"),
        ({"CODE_GENDER": "F"}, "CODE_GENDER"),
    ],
)
def test_invalid_input_names_the_field(client, applicant, change, field):
    response = client.post("/score", json=applicant | change)

    assert response.status_code == 422
    assert [d["field"] for d in response.json()["detail"]] == [["body", field]]


def test_missing_field_is_invalid(client, applicant):
    del applicant["age_years"]
    response = client.post("/score", json=applicant)

    assert response.status_code == 422
    assert response.json()["detail"][0]["field"] == ["body", "age_years"]


def test_nan_is_invalid(client, applicant):
    body = json.dumps(applicant | {"AMT_CREDIT": float("nan")})  # Python writes NaN, not null
    response = client.post("/score", content=body, headers={"Content-Type": "application/json"})

    assert response.status_code == 422


# ---------- batch ----------


def test_batch_keeps_the_order_and_mixes_referrals(client, applicant):
    odd = applicant | {"NAME_INCOME_TYPE": "Pilot"}
    low = applicant | {"EXT_SOURCE_2": 0.05}
    answer = client.post("/score/batch", json={"applicants": [applicant, odd, low]})
    first, second, third = answer.json()["results"]

    assert first == client.post("/score", json=applicant).json()
    assert second["pd"] is None
    assert third == client.post("/score", json=low).json()


def test_batch_size_limits(client, applicant):
    assert client.post("/score/batch", json={"applicants": [applicant] * 1000}).status_code == 200
    assert client.post("/score/batch", json={"applicants": [applicant] * 1001}).status_code == 422
    assert client.post("/score/batch", json={"applicants": []}).status_code == 422


# ---------- reasons ----------


def test_one_reason_for_all_fields_of_a_missing_history(applicant):
    applicant |= {"has_bureau": 0, "bureau_loan_count": None, "bureau_debt_total": None}
    contributions = {
        "has_bureau": 0.1,
        "bureau_loan_count": 0.2,
        "bureau_debt_total": 0.2,
        "EXT_SOURCE_2": 0.3,
        "age_years": -0.9,
    }

    assert top_reasons(applicant, contributions, raising=True) == [
        "No credit bureau record (raised the risk)",
        "External score 2: 0.5 (raised the risk)",
    ]


# ---------- keeping the parts in step ----------


def test_api_fields_match_the_feature_table():
    """Same features, and null allowed exactly where the feature table allows it."""
    expected = {
        name: column.nullable
        for name, column in FEATURE_SCHEMA.columns.items()
        if name not in NON_FEATURE_COLUMNS
    }
    actual = {
        name: type(None) in getattr(field.annotation, "__args__", ())
        for name, field in Applicant.model_fields.items()
    }

    assert actual == expected
    assert set(LABELS) == set(expected)


def test_refuses_to_start_with_cutoffs_of_another_model(champion):
    save_policy(champion, 0.3, 0.6, version="8")
    try:
        with pytest.raises(ValueError, match="belong to another model"):
            create_app(champion)
    finally:
        save_policy(champion, 0.3, 0.6)


def test_api_does_not_import_heavy_packages():
    """These are not in the Docker image."""
    blocked = ["mlflow", "sklearn", "shap", "pandera", "matplotlib", "pyarrow", "jupyterlab"]
    code = f"import sys; sys.modules.update(dict.fromkeys({blocked})); import credit_zero.api.app"
    run = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=False)

    assert run.returncode == 0, run.stderr


def test_examples_are_valid():
    for example in read_json(EXAMPLES)["applicants"]:
        Applicant.model_validate(example)
