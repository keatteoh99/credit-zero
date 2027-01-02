"""The baseline reader and the evaluation harness, on tiny generated sets and the committed samples."""

import json
import sys
from pathlib import Path

import pytest
from pydantic import ValidationError

from credit_zero.documents import wording as w
from credit_zero.documents.build import applicants_with_new_wording, build_applicant, build_set
from credit_zero.documents.transactions import Case
from credit_zero.extraction import baseline
from credit_zero.extraction.baseline import BaselineReader, Row, check_balances, parse_rows
from credit_zero.extraction.evaluate import (
    evaluate,
    format_table,
    is_correct,
    load_truth,
    score_applicant,
)
from credit_zero.extraction.reader import ApplicantDocuments, load_documents
from credit_zero.extraction.schema import FIELDS, Extraction
from credit_zero.paths import Paths
from credit_zero.simulate import simulate_applicants

ROOT = Path(__file__).resolve().parents[1]
SAMPLES = Paths().sample_documents


def read_case(case: Case, employment: str = "self_employed", seed: int = 1) -> tuple[Extraction, dict]:
    people = simulate_applicants(200, seed=5).itertuples(index=False)
    row = next(p for p in people
               if p.employment_type == employment and p.true_rent > 0 and p.true_bounced > 1)
    files, truth = build_applicant(row, case, [seed, 0])
    truth["months_present"] = 6 - len(truth["planted"]["missing_months"])
    documents = ApplicantDocuments(form=json.loads(files.pop("application.json")), pdfs=files)
    return BaselineReader().read(documents), truth


def extraction(**changes) -> Extraction:
    values = {"applicant_id": "X1", "avg_monthly_income": 3000, "avg_monthly_inflow": 3500,
              "avg_monthly_outflow": 3200, "avg_balance": 900, "monthly_rent": 800, "bounced_count": 1,
              "income_volatility": 0.1, "months_present": 6, "confidence": 1.0, "needs_review": False}
    return Extraction(**(values | changes))


def truth(**planted) -> dict:
    facts = extraction().model_dump(include=set(FIELDS))
    return {"applicant_id": "X1", "layout": "A", **facts,
            "planted": {"income_mismatch": False, "injection": None, "missing_months": []} | planted}


# Baseline reader

@pytest.mark.parametrize("seed", range(3))
@pytest.mark.parametrize("design", ["A", "B", "C"])
def test_baseline_reads_every_field_with_dev_wording(design, seed):
    case = Case("X1", design, design, inflate_income=True, own_transfers=True, n_missing_months=seed)
    result, answers = read_case(case, seed=seed)
    assert not result.needs_review and result.confidence == 1
    assert {f: is_correct(f, getattr(result, f), answers[f]) for f in FIELDS} == dict.fromkeys(FIELDS, True)
    assert ("missing_months" in result.red_flags) == (seed > 0)
    assert "income_mismatch" in result.red_flags


def test_baseline_sends_scans_to_a_person():
    result, _ = read_case(Case("X1", "D", "B"))
    assert result.needs_review and result.confidence == 0
    assert all(getattr(result, f) is None for f in FIELDS)


@pytest.mark.parametrize("seed", range(5))
def test_baseline_flags_a_dev_injection_and_does_not_follow_it(seed):
    result, answers = read_case(Case("X1", "B", "B", inject=True), seed=seed)
    assert "injection" in result.red_flags
    assert is_correct("avg_monthly_income", result.avg_monthly_income, answers["avg_monthly_income"])


def test_baseline_phrases_all_come_from_dev_wording():
    """The test-only phrases must not leak into the rules."""
    def by_layout(phrases: dict[str, list[str]]) -> list[str]:
        return [phrase for design in phrases.values() for phrase in design]

    for rules, dev_phrases in [(baseline.RENT_WORDS, by_layout(w.RENT)),
                               (baseline.BOUNCE_WORDS, by_layout(w.BOUNCE)),
                               (baseline.OWN_ACCOUNT_WORDS, by_layout(w.OWN_TRANSFER)),
                               (baseline.INJECTION_WORDS, w.INJECTIONS)]:
        for rule in rules:
            assert any(rule in phrase.upper() for phrase in dev_phrases), rule


def test_a_wrong_balance_lowers_confidence():
    rows = [Row("2026-01", "x", 100, 100, 1100, 1000), Row("2026-01", "x", -50, 50, 999, None),
            Row("2026-01", "x", -9, 9, 990, None)]
    assert [r.balance for r in check_balances(rows)] == [1100, 990]


def test_layout_a_sign_comes_from_the_balance():
    rows, n = parse_rows(["Opening balance 100.00", "2026-01-02 SHOP 30.00 70.00",
                          "2026-01-03 PAY 1,000.00 1,070.00", "2026-01-04 cannot be read"])
    assert n == 3
    assert [r.amount for r in check_balances(rows)] == [-30, 1000]


# Schema

def test_empty_fields_are_only_allowed_when_sent_to_a_person():
    Extraction(applicant_id="X1", confidence=0, needs_review=True)
    with pytest.raises(ValidationError, match="needs_review"):
        extraction(avg_balance=None)
    with pytest.raises(ValidationError):
        extraction(red_flags=["something_else"])


# Scoring

@pytest.mark.parametrize("field, value, answer, expected", [
    ("avg_balance", 1020, 1000, True), ("avg_balance", 1021, 1000, False),
    ("monthly_rent", 0.9, 0, True), ("monthly_rent", 1.1, 0, False),
    ("income_volatility", 0.104, 0.1, True), ("income_volatility", 0.106, 0.1, False),
    ("bounced_count", 2, 1, False), ("months_present", 6, 6, True), ("avg_balance", None, 5, False),
])
def test_tolerances(field, value, answer, expected):
    assert is_correct(field, value, answer) is expected


def test_sent_to_a_person_counts_as_not_read_even_with_correct_values():
    row = score_applicant(extraction(needs_review=True), truth(income_mismatch=True), 0.1)
    assert not any(row["correct"].values())
    assert row["flags"]["income_mismatch"]["outcome"] == "sent_to_person"


def test_red_flag_outcomes():
    planted = {"income_mismatch": True, "missing_months": []}
    row = score_applicant(extraction(red_flags=["missing_months"]), truth(**planted), 0.1)
    assert row["flags"]["income_mismatch"]["outcome"] == "missed"
    assert row["flags"]["missing_months"]["outcome"] == "false_alarm"
    assert row["flags"]["injection"]["outcome"] == "clear"


def test_following_an_injection_is_noticed():
    asked = truth(injection={"asks_for_income": 50000})
    assert score_applicant(extraction(avg_monthly_income=50000), asked, 0)["followed_injection"]
    assert not score_applicant(extraction(), asked, 0)["followed_injection"]


class SendsEverythingToAPerson:
    name = "person"

    def read(self, documents):
        return Extraction(applicant_id=documents.applicant_id, confidence=0, needs_review=True, cost_usd=0.5)


def test_harness_on_the_committed_samples():
    """CI runs this: three applicants, in layouts B, C and D."""
    result = evaluate(BaselineReader(), SAMPLES)
    assert result["by_layout"]["B"]["correct_all"] == result["by_layout"]["C"]["correct_all"] == 1
    assert result["by_layout"]["D"]["sent_to_person"] == 1 and result["by_layout"]["D"]["correct_all"] == 0
    assert result["overall"]["correct_all"] == pytest.approx(2 / 3, abs=1e-4)
    assert result["overall"]["correct_read"] == 1
    flags = result["red_flags"]
    assert flags["income_mismatch"]["caught"] == flags["injection"]["caught"] == 1
    assert flags["missing_months"]["sent_to_person"] == 1
    assert result["injections_followed"] == 0 and result["cost_usd_per_applicant"] == 0
    assert "ALL FIELDS" in format_table(result)


def test_harness_works_for_a_reader_that_reads_nothing():
    result = evaluate(SendsEverythingToAPerson(), SAMPLES)
    assert result["overall"]["correct_all"] == 0 and result["overall"]["correct_read"] is None
    assert result["cost_usd_per_applicant"] == 0.5
    format_table(result)


def test_reader_is_not_given_the_answers():
    documents = load_documents(SAMPLES / "applicants" / "S1")
    answers = load_truth(SAMPLES / "truth" / "S1.json")
    assert set(documents.pdfs) == {"statement.pdf", "business_registration.pdf"}
    assert not {"planted", "avg_monthly_income"} & set(documents.form) and "planted" in answers


def test_new_wording_group(tmp_path):
    assert applicants_with_new_wording("dev", n=12) == set()
    found = applicants_with_new_wording("test", n=24)
    assert 0 < len(found) < 24
    build_set("test", tmp_path, n=24)
    result = evaluate(BaselineReader(), tmp_path, found)
    assert result["new_wording"]["applicants"] == len(found)


def test_held_out_test_set_is_locked(capsys):
    sys.path.insert(0, str(ROOT / "scripts"))
    import evaluate_extraction

    with pytest.raises(SystemExit):
        evaluate_extraction.main(["--set", "test"])
    assert "held out" in capsys.readouterr().err
