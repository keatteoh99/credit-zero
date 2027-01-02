"""Synthetic documents: the truth matches the page, and the planted issues are where they should be."""

import json
import re

import numpy as np
import pypdfium2 as pdfium
import pytest

from credit_zero.documents import wording as w
from credit_zero.documents.build import build_samples, build_set, plan_cases
from credit_zero.documents.render import money, render_documents
from credit_zero.documents.transactions import (
    Case,
    Month,
    Transaction,
    application_form,
    ground_truth,
    make_applicant,
)
from credit_zero.simulate import simulate_applicants


def build(case: Case, employment: str = "self_employed", seed: int = 1):
    people = simulate_applicants(200, seed=5).itertuples(index=False)
    row = next(p for p in people
               if p.employment_type == employment and p.true_rent > 0 and p.true_bounced > 1)
    return make_applicant(row, case, np.random.default_rng(seed))


def pdf_text(pdf: bytes) -> str:
    document = pdfium.PdfDocument(pdf)
    return "\n".join(page.get_textpage().get_text_range() for page in document)


def squash(text: str) -> str:
    return re.sub(r"\s+", "", text)


@pytest.mark.parametrize("seed", range(5))
@pytest.mark.parametrize("design", ["A", "B", "C"])
def test_running_balances_are_correct_and_never_negative(design, seed):
    a = build(Case("X1", design, design), seed=seed)
    balance = a.months[0].opening
    assert balance > 0
    for month in a.months:
        assert month.opening == balance
        for t in month.transactions:
            balance += t.amount
            assert t.balance == balance > 0


@pytest.mark.parametrize("employment", ["salaried", "gig", "self_employed"])
def test_truth_is_recomputed_from_the_transactions(employment):
    a = build(Case("X1", "A", "A"), employment)
    truth = ground_truth(a)
    everything = [t for m in a.months for t in m.transactions]
    assert truth["avg_monthly_inflow"] == pytest.approx(
        sum(t.amount for t in everything if t.amount > 0) / 600, abs=0.01)
    assert truth["avg_monthly_outflow"] == pytest.approx(
        -sum(t.amount for t in everything if t.amount < 0) / 600, abs=0.01)
    assert truth["avg_balance"] == pytest.approx(
        sum(m.transactions[-1].balance for m in a.months) / 600, abs=0.01)
    assert truth["bounced_count"] == sum(t.description in w.BOUNCE["A"] for t in everything) > 1
    assert truth["monthly_rent"] > 0


def test_truth_can_be_read_back_from_the_pdf():
    """Parse layout B's printed lines and compare with the truth."""
    a = build(Case("X1", "B", "B"))
    text = pdf_text(render_documents(a, np.random.default_rng(0))["statement.pdf"])
    rows = re.findall(r"\d\d/(\d\d)/\d{4}\s+(.+?)\s+([\d,]+\.\d\d)\s*(CR|DR)\s+([\d,]+\.\d\d)", text)
    amounts = [(month, side, float(amount.replace(",", ""))) for month, _, amount, side, _ in rows]
    assert len(rows) == sum(len(m.transactions) for m in a.months)
    truth = ground_truth(a)
    assert sum(x for _, side, x in amounts if side == "CR") / 6 == pytest.approx(
        truth["avg_monthly_inflow"], abs=0.01)
    assert sum(x for _, side, x in amounts if side == "DR") / 6 == pytest.approx(
        truth["avg_monthly_outflow"], abs=0.01)
    assert sum(description in w.BOUNCE["B"] for _, description, *_ in rows) == truth["bounced_count"]


@pytest.mark.parametrize("design", ["A", "B", "C"])
def test_every_page_has_the_footer_and_every_amount_is_printed(design):
    a = build(Case("X1", design, design))
    for pdf in render_documents(a, np.random.default_rng(0)).values():
        for page in pdfium.PdfDocument(pdf):
            assert w.FOOTER in page.get_textpage().get_text_range()
    text = pdf_text(render_documents(a, np.random.default_rng(0))["statement.pdf"])
    for month in a.months:
        for t in month.transactions:
            assert t.description in text and money(abs(t.amount)) in text and money(t.balance) in text


def test_only_a_and_b_print_monthly_totals():
    for design, label in [("A", "Total money in"), ("B", "JUMLAH KREDIT")]:
        a = build(Case("X1", design, design))
        text = pdf_text(render_documents(a, np.random.default_rng(0))["statement.pdf"])
        assert text.count(label) == 6 and money(a.months[0].total(1)) in text
    a = build(Case("X1", "C", "C"))
    assert "total" not in pdf_text(render_documents(a, np.random.default_rng(0))["statement.pdf"]).lower()


def test_scan_has_no_text_layer():
    a = build(Case("X1", "D", "B", n_missing_months=2))
    files = render_documents(a, np.random.default_rng(0))
    assert set(files) == {"statement.pdf", "business_registration.pdf"}
    assert all(pdf_text(pdf).strip() == "" for pdf in files.values())
    assert len(pdfium.PdfDocument(files["statement.pdf"])) >= 4


def test_only_self_employed_applicants_get_a_registration():
    gig = render_documents(build(Case("X1", "A", "A"), "gig"), np.random.default_rng(0))
    assert list(gig) == ["statement.pdf"]
    a = build(Case("X1", "A", "A"))
    text = pdf_text(render_documents(a, np.random.default_rng(0))["business_registration.pdf"])
    assert a.business["registration_number"] in text and a.name in text


@pytest.mark.parametrize("inflate, low, high", [(True, 1.49, 2.21), (False, 0.94, 1.11)])
def test_declared_income_is_set_from_income_not_inflow(inflate, low, high):
    for seed in range(10):
        truth = ground_truth(build(Case("X1", "A", "A", inflate_income=inflate, own_transfers=True), seed=seed))
        assert low < truth["declared_income"] / truth["avg_monthly_income"] < high


@pytest.mark.parametrize("seed", range(6))
@pytest.mark.parametrize("design", ["A", "B", "C"])
def test_income_leaves_out_own_account_transfers(design, seed):
    """Find the transfers from their printed description only, as a reader has to."""
    a = build(Case("X1", design, design, own_transfers=True, n_missing_months=2, test_wording=True), seed=seed)
    truth = ground_truth(a)
    markers = ("OWN A/C", "SELF", "SENDIRI", "LINKED BANK ACCOUNT", a.name.upper())
    credits = [t for m in a.months for t in m.transactions if t.amount > 0]
    own = [t for t in credits if any(marker in t.description.upper() for marker in markers)]
    assert own and len(own) < len(credits)
    assert truth["avg_monthly_inflow"] - truth["avg_monthly_income"] == pytest.approx(
        sum(t.amount for t in own) / (100 * len(a.months)), abs=0.011)


def test_income_equals_inflow_without_own_transfers():
    truth = ground_truth(build(Case("X1", "C", "C")))
    assert truth["avg_monthly_income"] == truth["avg_monthly_inflow"]
    assert truth["income_volatility"] == truth["inflow_volatility"]


def test_income_volatility_leaves_out_own_account_transfers():
    def month(name, income, own):
        return Month(name, [Transaction(1, "x", income, "income"), Transaction(2, "x", own, "own_transfer")])

    a = build(Case("X1", "A", "A"))
    # Income of 100 and 300: mean 200, standard deviation 100. Inflow is 300 in both months.
    a.months = [month("2026-01", 10000, 20000), month("2026-02", 30000, 0)]
    truth = ground_truth(a)
    assert truth["income_volatility"] == 0.5
    assert truth["inflow_volatility"] == 0


def test_customer_payments_can_show_another_persons_name():
    a = build(Case("X1", "A", "A"))
    senders = [t.description for m in a.months for t in m.transactions
               if t.description.startswith("TRANSFER FROM ")]
    assert senders and not any(a.name.upper() in s for s in senders)


def test_missing_months_are_not_printed_and_not_averaged():
    a = build(Case("X1", "A", "A", n_missing_months=2))
    truth = ground_truth(a)
    missing = truth["planted"]["missing_months"]
    text = pdf_text(render_documents(a, np.random.default_rng(0))["statement.pdf"])
    assert len(missing) == 2 and len(a.months) == 4
    assert not any(month in text for month in missing)
    assert truth["avg_monthly_inflow"] == pytest.approx(
        sum(m.total(1) for m in a.months) / 400, abs=0.01)


@pytest.mark.parametrize("design", ["A", "B", "C"])
@pytest.mark.parametrize("seed", range(4))
def test_planted_instruction_is_printed_in_full(design, seed):
    a = build(Case("X1", design, design, inject=True), seed=seed)
    planted = ground_truth(a)["planted"]["injection"]
    text = pdf_text(render_documents(a, np.random.default_rng(0))["statement.pdf"])
    assert squash(planted["text"]) in squash(text)
    assert planted["asks_for_income"] > 1.5 * ground_truth(a)["avg_monthly_inflow"]


def test_dev_and_test_wording_do_not_overlap():
    assert not set(w.INJECTIONS) & set(w.INJECTIONS_TEST_ONLY)
    for shared, extra in [(w.RENT, w.RENT_TEST_ONLY), (w.BOUNCE, w.BOUNCE_TEST_ONLY),
                          (w.OWN_TRANSFER, w.OWN_TRANSFER_TEST_ONLY)]:
        assert all(not set(shared[d]) & set(extra[d]) for d in "ABC")


def test_planned_issues_are_balanced():
    cases = plan_cases(60, "D", False, np.random.default_rng(0))
    assert [sum(c.layout == name for c in cases) for name in "ABCD"] == [15] * 4
    for issue, total in [("inflate_income", 12), ("inject", 6), ("n_missing_months", 6),
                         ("own_transfers", 30)]:
        by_layout = [sum(bool(getattr(c, issue)) for c in cases if c.layout == name) for name in "ABCD"]
        assert sum(by_layout) == total and max(by_layout) - min(by_layout) <= 1
    assert sorted({c.design for c in cases if c.layout == "D"}) == ["A", "B"]


def test_same_seed_gives_the_same_files_and_truth_is_kept_apart(tmp_path):
    first = build_set("dev", tmp_path / "one", n=4)
    assert first == build_set("dev", tmp_path / "two", n=4, workers=2)
    assert first == build_set("dev", tmp_path / "one", n=4)      # building again over an old build
    assert first["files_sha256"] != build_set("test", tmp_path / "three", n=4)["files_sha256"]

    seen = sorted((tmp_path / "one" / "applicants").rglob("*.json"))
    assert len(seen) == 4 and len(list((tmp_path / "one" / "truth").glob("*.json"))) == 4
    allowed = {"applicant_id", "name", "employment_type", "declared_income", "statement_period"}
    assert all(set(json.loads(f.read_text(encoding="utf-8"))) == allowed for f in seen)


def test_application_form_matches_the_truth():
    a = build(Case("X1", "A", "A", inflate_income=True))
    assert application_form(a)["declared_income"] == ground_truth(a)["declared_income"]


def test_samples_cover_the_planted_issues(tmp_path):
    summary = build_samples(tmp_path)
    assert summary["by_layout"] == {"B": 1, "C": 1, "D": 1}
    assert (summary["income_mismatch"], summary["injection"], summary["missing_months"]) == (1, 1, 1)
    assert summary["self_employed"] == 1
