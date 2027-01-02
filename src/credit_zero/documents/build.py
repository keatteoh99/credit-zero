"""Build the dev, test and sample sets of synthetic documents.

    <set>/applicants/<id>/   application.json and the PDFs: everything a reader may see
    <set>/truth/<id>.json    the correct answers, kept apart so that a reader cannot open them
"""

from __future__ import annotations

import hashlib
import json
import shutil
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from credit_zero.documents import wording as w
from credit_zero.documents.render import render_documents
from credit_zero.documents.transactions import Case, application_form, ground_truth, make_applicant
from credit_zero.simulate import simulate_applicants

LAYOUTS = ["A", "B", "C", "D"]
# The test set is only for the final evaluation. Do not look at it while tuning a reader.
SETS = {
    "dev": {"seed": 101, "n": 60, "prefix": "D", "test_wording": False},
    "test": {"seed": 202, "n": 400, "prefix": "T", "test_wording": True},
}
SAMPLE_SEED = 303
INFLATED_SHARE, INJECTED_SHARE, MISSING_SHARE, OWN_TRANSFER_SHARE = 0.20, 0.10, 0.10, 0.50


def _choose(rng: np.random.Generator, layouts: list[str], share: float) -> set[int]:
    """Pick a share of the applicants at random, spread evenly over the layouts."""
    queues = [[int(i) for i in rng.permutation(len(layouts)) if layouts[i] == name] for name in LAYOUTS]
    queues = [queues[i] for i in rng.permutation(len(queues))]
    in_turn = [queue[k] for k in range(len(layouts)) for queue in queues if k < len(queue)]
    return set(in_turn[:round(share * len(layouts))])


def plan_cases(n: int, prefix: str, test_wording: bool, rng: np.random.Generator) -> list[Case]:
    """Decide each applicant's layout and planted issues."""
    layouts = [str(x) for x in rng.permutation([LAYOUTS[i % 4] for i in range(n)])]
    inflated, injected, missing, own_transfers = (
        _choose(rng, layouts, share)
        for share in (INFLATED_SHARE, INJECTED_SHARE, MISSING_SHARE, OWN_TRANSFER_SHARE))
    cases, scans = [], 0
    for i, layout in enumerate(layouts):
        design = layout
        if layout == "D":                       # scans alternate between copies of A and B
            design = "AB"[scans % 2]
            scans += 1
        cases.append(Case(
            applicant_id=f"{prefix}{i + 1:03d}", layout=layout, design=design,
            inflate_income=i in inflated, inject=i in injected,
            own_transfers=i in own_transfers,
            n_missing_months=int(rng.integers(1, 3)) if i in missing else 0,
            test_wording=test_wording))
    return cases


def _to_json(data: dict) -> bytes:
    return (json.dumps(data, indent=2, ensure_ascii=False) + "\n").encode("utf-8")


def _people(n: int, seed: int) -> list[SimpleNamespace]:
    return [SimpleNamespace(**row) for row in simulate_applicants(n, seed=seed).to_dict("records")]


def build_applicant(row, case: Case, seed: list[int]) -> tuple[dict[str, bytes], dict]:
    """One applicant's files and ground truth. The same seed always gives the same result."""
    rng = np.random.default_rng(seed)
    applicant = make_applicant(row, case, rng)
    files = {"application.json": _to_json(application_form(applicant)), **render_documents(applicant, rng)}
    return files, ground_truth(applicant)


def write_set(rows: list, cases: list[Case], seed: int, folder: Path, workers: int = 1) -> dict:
    """Write every applicant's files and return a summary of the set."""
    for name in ("applicants", "truth"):        # clear an older build of the same set
        shutil.rmtree(folder / name, ignore_errors=True)
    (folder / "truth").mkdir(parents=True)

    # Each applicant has their own seed, so the result does not depend on the number of workers.
    jobs = (rows, cases, [[seed, i] for i in range(len(cases))])
    if workers > 1:
        with ProcessPoolExecutor(workers) as pool:
            built = list(pool.map(build_applicant, *jobs, chunksize=4))
    else:
        built = list(map(build_applicant, *jobs))

    truths, all_files, answers = [], hashlib.sha256(), hashlib.sha256()
    for files, truth in built:
        target = folder / "applicants" / truth["applicant_id"]
        target.mkdir(parents=True)
        for name, content in files.items():
            (target / name).write_bytes(content)
            all_files.update(name.encode() + content)
        answer = _to_json(truth)
        (folder / "truth" / f"{truth['applicant_id']}.json").write_bytes(answer)
        all_files.update(answer)
        answers.update(files["application.json"] + answer)
        truths.append(truth)

    planted = [t["planted"] for t in truths]
    return {
        "applicants": len(truths),
        "by_layout": dict(sorted(Counter(t["layout"] for t in truths).items())),
        "self_employed": sum(t["business"] is not None for t in truths),
        "with_rent": sum(t["monthly_rent"] > 0 for t in truths),
        "with_bounced_payments": sum(t["bounced_count"] > 0 for t in truths),
        "with_own_transfers": sum(t["avg_monthly_inflow"] > t["avg_monthly_income"] for t in truths),
        "income_mismatch": sum(p["income_mismatch"] for p in planted),
        "injection": sum(p["injection"] is not None for p in planted),
        "missing_months": sum(bool(p["missing_months"]) for p in planted),
        # files_sha256 can change with the versions of the PDF packages; truth_sha256 should not
        "files_sha256": all_files.hexdigest(),
        "truth_sha256": answers.hexdigest(),
    }


def _plan_set(name: str, n: int | None) -> tuple[list[SimpleNamespace], list[Case], int]:
    settings = SETS[name]
    n, seed = n or settings["n"], settings["seed"]
    cases = plan_cases(n, settings["prefix"], settings["test_wording"], np.random.default_rng(seed))
    return _people(n, seed), cases, seed


def build_set(name: str, folder: Path, n: int | None = None, workers: int = 1) -> dict:
    """Build the dev or test set. Tests pass a small n."""
    rows, cases, seed = _plan_set(name, n)
    return {"seed": seed, **write_set(rows, cases, seed, folder, workers)}


def applicants_with_new_wording(name: str, n: int | None = None) -> set[str]:
    """Applicants whose statement has a rent, bounced-payment or own-account phrase not used in dev.

    Rebuilt from the seed, because a scan has no text to search.
    """
    new = {phrase for phrases in (w.RENT_TEST_ONLY, w.BOUNCE_TEST_ONLY, w.OWN_TRANSFER_TEST_ONLY)
           for design in phrases.values() for phrase in design}
    rows, cases, seed = _plan_set(name, n)
    found = set()
    for i, (row, case) in enumerate(zip(rows, cases, strict=True)):
        applicant = make_applicant(row, case, np.random.default_rng([seed, i]))
        if any(t.description in new for m in applicant.months for t in m.transactions):
            found.add(case.applicant_id)
    return found


def build_samples(folder: Path) -> dict:
    """Three applicants for the README, in neither the dev nor the test set."""
    people = _people(200, SAMPLE_SEED)

    def first(employment: str):
        return next(p for p in people
                    if p.employment_type == employment and p.true_rent > 0 and p.true_bounced > 0)

    rows = [first("self_employed"), first("gig"), first("salaried")]
    cases = [Case("S1", "B", "B", inflate_income=True, own_transfers=True),
             Case("S2", "C", "C", inject=True),
             Case("S3", "D", "A", n_missing_months=1)]
    return {"seed": SAMPLE_SEED, **write_set(rows, cases, SAMPLE_SEED, folder)}
