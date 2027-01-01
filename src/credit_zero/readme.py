"""Write the README's results from the reports, so its numbers cannot go stale.

Each block sits between <!-- NAME:start --> and <!-- NAME:end -->. Text outside is never touched.
"""

from credit_zero.models.champion import read_json
from credit_zero.paths import Paths

RULE, EQUAL, BEST = "Traditional rule", "Model, equal approval", "Model, best cutoff"
CAUTIOUS, INCLUSIVE = "Cautious referral", "Inclusive referral"


def percent(x: float, decimals: int = 1) -> str:
    return f"{x:.{decimals}%}"


def millions(x: float) -> str:
    return f"{x / 1e6:,.0f}"


def headline(policy: dict) -> str:
    rule, equal = policy["policies"][RULE], policy["policies"][EQUAL]
    more_profit = equal["overall"]["profit"] / rule["overall"]["profit"] - 1
    return (
        "**Headline result:** on real Home Credit data, the model approves the same share of "
        f"applicants as a traditional rule but earns **{percent(more_profit, 0)} more profit**, "
        "because fewer of its approved loans default "
        f"({percent(equal['overall']['default_rate_approved'])} against "
        f"{percent(rule['overall']['default_rate_approved'])}). It also approves "
        f"{percent(equal['groups']['thin_file']['approval_rate'], 0)} of applicants with no credit "
        "bureau record, whom the rule rejects outright. The main downside is that it approves "
        "fewer under-30s, which the suggested policy addresses. See [Results](#results) and "
        "[Limitations](#limitations)."
    )


def results(models: dict, policy: dict, age: dict) -> str:
    policies = policy["policies"]
    labels = {
        RULE: RULE,
        BEST: f"Model, best cutoff ({percent(policy['cutoffs_from_validation']['best'])})",
        EQUAL: f"**{EQUAL}** (headline comparison)",
        CAUTIOUS: CAUTIOUS,
        INCLUSIVE: f"**{INCLUSIVE}** (suggested policy)",
    }
    rows = []
    for name, label in labels.items():
        overall, groups = policies[name]["overall"], policies[name]["groups"]
        thin = groups["thin_file"]["approval_rate"]
        cells = [
            label,
            percent(overall["approval_rate"]),
            percent(thin) if thin else "0%",
            percent(groups["under 30"]["approval_rate"]),
            percent(overall["default_rate_approved"]),
            millions(overall["profit"]),
        ]
        rows.append(f"| {' | '.join(cells)} |")
    table = "\n".join(rows)

    model = policy["model"]
    gain = models["repayment_history_auc_gain"]
    final = models["models"]["c_calibrated"]
    calibration = models["calibration_by_segment"]["overall"]
    with_age = under_30(age["fairness"]["with_age"]["age_band"])
    without_age = under_30(age["fairness_without_age_at_equal_approval"]["age_band"])
    return f"""Measured on {policy["n_test"]:,} test applicants with {model["name"]} v{model["version"]} \
(commit {model["commit"][:7]}). All cutoffs were chosen on separate validation data.

| Policy | Approved | Thin-file approved | Under-30s approved | Default rate of approved | Profit (million currency units) |
| --- | --- | --- | --- | --- | --- |
{table}

The traditional rule needs a bureau record, nothing overdue, and loan repayments under 35% of \
income. The referral policies offer some applicants a loan of half the size: \
{percent(policies[CAUTIOUS]["overall"]["reduced_rate"])} of applicants under cautious referral and \
{percent(policies[INCLUSIVE]["overall"]["reduced_rate"])} under inclusive referral. "Thin-file" \
means no usable credit bureau record.

![Profit by approval cutoff](reports/profit_by_cutoff.png)

- **Repayment history helps thin-file applicants most.** It raises AUC by \
{gain["thin_file"]["gain"]:.3f} for them (95% interval {gain["thin_file"]["low"]:.3f} to \
{gain["thin_file"]["high"]:.3f}), against {gain["with_history"]["gain"]:.3f} for applicants with \
bureau history. The final model's AUC is {final["overall"]["auc"]:.3f} overall and \
{final["thin_file"]["auc"]:.3f} for thin-file applicants.
- **The model is well calibrated.** It predicts a default rate of \
{percent(calibration["predicted"])}, and {percent(calibration["actual"])} actually defaulted.
- **Removing age made the model less fair to young applicants.** With overall approval held \
equal, under-30 approval fell from {percent(with_age)} to {percent(without_age)} (tested at a \
cutoff of {percent(age["cutoff"], 0)}). So age stays in the model, and the gap is handled in the \
policy."""


def limitations(policy: dict, age: dict) -> str:
    a = policy["assumptions"]
    tested = policy["sensitivity"]
    wins = sum(s["profit"] > s["rule_profit"] for s in tested)
    won = f"all {wins}" if wins == len(tested) else f"{wins} of the {len(tested)}"
    neither = age["no_bureau_and_no_repayment_history"]["share"]
    return f"""- **Selection bias.** Outcomes exist only for loans Home Credit had already \
approved, so results on a wider population could be worse.
- **Assumed margin and losses.** Profit assumes a net margin of {percent(a["margin"], 0)} and a \
loss on default of {percent(a["lgd"], 0)}. The model beat the rule in {won} \
combinations tested, but the amounts change a lot.
- **Currency units, not RM.** Home Credit does not say which currency it used.
- **Not Malaysian data.** The results show that the method works, not Malaysian default rates.
- **Few true first-time borrowers.** Only {percent(neither)} of applicants have neither bureau \
nor repayment history, so the model is unproven for them."""


def under_30(rows: list[dict]) -> float:
    return next(r["approval_rate"] for r in rows if r["group"] == "under 30")


def wording_problems(models: dict, policy: dict, age: dict) -> list[str]:
    """Numbers update themselves but sentences do not: list the claims that are no longer true."""
    p = policy["policies"]
    rule, equal, inclusive = p[RULE], p[EQUAL], p[INCLUSIVE]
    gain = models["repayment_history_auc_gain"]
    calibration = models["calibration_by_segment"]["overall"]

    def young(result: dict) -> float:
        return result["groups"]["under 30"]["approval_rate"]

    claims = {
        "the model approves the same share as the rule": abs(
            equal["overall"]["approval_rate"] - rule["overall"]["approval_rate"]
        )
        < 0.01,
        "the model earns more profit": equal["overall"]["profit"] > rule["overall"]["profit"],
        "fewer approved loans default": equal["overall"]["default_rate_approved"]
        < rule["overall"]["default_rate_approved"],
        "the rule rejects every thin-file applicant": rule["groups"]["thin_file"]["approval_rate"]
        == 0,
        "the model approves fewer under-30s": young(equal) < young(rule),
        "inclusive referral approves more under-30s": young(inclusive) > young(equal),
        "repayment history helps thin-file applicants most": gain["thin_file"]["low"] > 0
        and gain["thin_file"]["gain"] > gain["with_history"]["gain"],
        "the model is well calibrated": abs(calibration["predicted"] - calibration["actual"])
        < 0.005,
        "removing age lowers under-30 approval": under_30(
            age["fairness_without_age_at_equal_approval"]["age_band"]
        )
        < under_30(age["fairness"]["with_age"]["age_band"]),
    }
    return [claim for claim, holds in claims.items() if not holds]


def replace_block(text: str, name: str, content: str) -> str:
    start, end = f"<!-- {name}:start -->", f"<!-- {name}:end -->"
    if text.count(start) != 1 or text.count(end) != 1:
        raise ValueError(f"README.md must contain {start} and {end} exactly once")
    before, rest = text.split(start)
    _, after = rest.split(end)
    return f"{before}{start}\n{content}\n{end}{after}"


def render(text: str, models: dict, policy: dict, age: dict) -> str:
    text = replace_block(text, "headline", headline(policy))
    text = replace_block(text, "results", results(models, policy, age))
    return replace_block(text, "limitations", limitations(policy, age))


def update_readme(paths: Paths) -> list[str]:
    """Refresh the blocks. Returns the claims that no longer hold and need a person to reword."""
    reports = [read_json(p) for p in (paths.model_results, paths.policy_results, paths.age_results)]
    old = paths.readme.read_text(encoding="utf-8")
    new = render(old, *reports)
    if new != old:
        paths.readme.write_text(new, encoding="utf-8")
    return wording_problems(*reports)
