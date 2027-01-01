"""Build the demo page from the real-data reports and the simulated walkthrough.

Reads   reports/*.json (real results) and demo/demo_data.json (simulated applicants)
Writes  demo/real_results.json and demo/index.html (from demo/index.template.html)
"""

import json

from credit_zero.models.champion import read_json
from credit_zero.paths import Paths

PLACEHOLDER = "/*DATA*/"

# The parts of the simulated run that the page still shows.
SIMULATED_KEYS = [
    "data", "extraction", "memo_check", "policy", "labels", "statement_features", "showcase",
]  # fmt: skip

FEATURE_LABELS = {
    "EXT_SOURCE_1": "External score 1",
    "EXT_SOURCE_2": "External score 2",
    "EXT_SOURCE_3": "External score 3",
    "credit_to_goods": "Loan size vs price of goods",
    "employment_years": "Years in current job",
    "bureau_debt_to_credit": "Debt vs credit on bureau loans",
    "inst_late_share_12m": "Late instalments, last 12 months",
    "NAME_EDUCATION_TYPE": "Education level",
    "annuity_to_income": "Loan repayment vs income",
    "age_years": "Age",
    "AMT_CREDIT": "Loan size",
    "owns_car": "Owns a car",
    "bureau_ever_overdue_share": "Bureau loans ever overdue",
    "bureau_active_count": "Active bureau loans",
    "bureau_days_since_last_credit": "Days since last bureau loan",
}


def near_peak_range(sweep: list[dict], tolerance: float = 0.04) -> list[float]:
    """Lowest and highest cutoff whose profit is within `tolerance` of the highest profit."""
    floor = max(s["profit"] for s in sweep) * (1 - tolerance)
    cutoffs = [s["cutoff"] for s in sweep if s["profit"] >= floor]
    return [min(cutoffs), max(cutoffs)]


def build_real_results(models: dict, policy: dict, ablation: dict) -> dict:
    """Pick the real-data results the page shows. Nothing is typed in by hand."""
    sources = [r.get("model") for r in (models, policy, ablation)]
    if sources[0] is None or sources.count(sources[0]) != 3:
        raise ValueError(
            "The reports come from different models. Run: uv run python -m credit_zero.pipeline"
        )

    def under_30(rows: list[dict]) -> float:
        return next(r["approval_rate"] for r in rows if r["group"] == "under 30")

    return {
        "model": policy["model"],
        "n_test": policy["n_test"],
        "assumptions": policy["assumptions"],
        "simplifications": policy["simplifications"],
        "cutoffs": policy["cutoffs_from_validation"],
        "policies": policy["policies"],
        "sweep": policy["test_sweep"],
        "near_peak_range": near_peak_range(policy["test_sweep"]),
        "sensitivity": policy["sensitivity"],
        "models": models["models"],
        "repayment_history_auc_gain": models["repayment_history_auc_gain"],
        "calibration": models["calibration_bins"]["overall"],
        "calibration_by_segment": models["calibration_by_segment"],
        "top_features": [
            {**f, "label": FEATURE_LABELS.get(f["feature"], f["feature"])}
            for f in models["top_features"]
        ],
        "age_removed": {
            "cutoff": ablation["cutoff"],
            "auc_change": ablation["auc_change_without_age"]["overall"],
            "under_30_with_age": under_30(ablation["fairness"]["with_age"]["age_band"]),
            "under_30_without_age": under_30(
                ablation["fairness_without_age_at_equal_approval"]["age_band"]
            ),
        },
        "no_history": ablation["no_bureau_and_no_repayment_history"],
    }


def fill_template(template: str, real: dict, simulated: dict) -> str:
    if template.count(PLACEHOLDER) != 1:
        raise ValueError(f"The template must contain {PLACEHOLDER} exactly once")

    def as_js(data: dict) -> str:
        # "</" inside a string could close the <script> tag early.
        return json.dumps(data, ensure_ascii=False, separators=(",", ":")).replace("</", "<\\/")

    data = f"const REAL={as_js(real)};\nconst D={as_js(simulated)};"
    return template.replace(PLACEHOLDER, data)


def build_page(paths: Paths) -> None:
    """Write demo/real_results.json and demo/index.html."""
    demo = paths.demo
    real = build_real_results(
        read_json(paths.model_results),
        read_json(paths.policy_results),
        read_json(paths.age_results),
    )
    (demo / "real_results.json").write_text(json.dumps(real, indent=1), encoding="utf-8")

    demo_data = read_json(demo / "demo_data.json")
    simulated = {key: demo_data[key] for key in SIMULATED_KEYS}
    # The page only needs the simulated decision rules, not the simulated profit results.
    simulated["policy"] = {"rules": demo_data["policy"]["rules"]}

    template = (demo / "index.template.html").read_text(encoding="utf-8")
    page = fill_template(template, real, simulated)
    (demo / "index.html").write_text(page, encoding="utf-8")
