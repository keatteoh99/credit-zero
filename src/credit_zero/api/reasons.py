"""Turn feature names, values and SHAP contributions into plain-language reasons."""

import math

# feature: (plain name, how to show its value)
LABELS = {
    "AMT_CREDIT": ("Loan size", "number"),
    "AMT_INCOME_TOTAL": ("Income", "number"),
    "NAME_CONTRACT_TYPE": ("Loan type", "text"),
    "NAME_INCOME_TYPE": ("Income type", "text"),
    "NAME_EDUCATION_TYPE": ("Education level", "text"),
    "NAME_HOUSING_TYPE": ("Housing type", "text"),
    "REGION_RATING_CLIENT": ("Region rating", "number"),
    "EXT_SOURCE_1": ("External score 1", "number"),
    "EXT_SOURCE_2": ("External score 2", "number"),
    "EXT_SOURCE_3": ("External score 3", "number"),
    "age_years": ("Age in years", "number"),
    "is_not_employed": ("Not employed", "yes/no"),
    "employment_years": ("Years in current job", "number"),
    "credit_to_income": ("Loan size compared with income", "number"),
    "annuity_to_income": ("Loan repayment as a share of income", "percent"),
    "credit_to_goods": ("Loan size compared with the price of the goods", "number"),
    "income_per_family_member": ("Income per family member", "number"),
    "ext_source_missing_count": ("Number of missing external scores", "number"),
    "owns_car": ("Owns a car", "yes/no"),
    "owns_realty": ("Owns property", "yes/no"),
    "bureau_loan_count": ("Number of bureau loans", "number"),
    "bureau_active_count": ("Number of active bureau loans", "number"),
    "bureau_closed_count": ("Number of closed bureau loans", "number"),
    "bureau_credit_total": ("Total bureau credit", "number"),
    "bureau_credit_mean": ("Average bureau loan size", "number"),
    "bureau_max_days_overdue": ("Most days overdue on a bureau loan", "number"),
    "bureau_overdue_known_count": ("Bureau loans with a known overdue record", "number"),
    "bureau_ever_overdue_share": ("Share of bureau loans ever overdue", "percent"),
    "bureau_days_since_last_credit": ("Days since the last bureau loan", "number"),
    "bureau_debt_total": ("Total bureau debt", "number"),
    "bureau_debt_to_credit": ("Debt as a share of bureau credit", "percent"),
    "has_bureau": ("Has a credit bureau record", "yes/no"),
    "inst_count": ("Number of past instalments", "number"),
    "inst_loan_count": ("Number of earlier loans with instalments", "number"),
    "inst_late_share": ("Share of instalments paid late", "percent"),
    "inst_days_late_mean": ("Average days late", "number"),
    "inst_days_late_max": ("Most days late", "number"),
    "inst_underpaid_share": ("Share of instalments underpaid", "percent"),
    "inst_late_share_12m": ("Share of instalments paid late in the last 12 months", "percent"),
    "has_repayment_history": ("Has repaid an earlier loan", "yes/no"),
}


def show(feature: str, value) -> str:
    kind = LABELS[feature][1]
    if kind == "percent":
        return f"{value:.0%}"
    if kind == "yes/no" and value in (0, 1):
        return "yes" if value else "no"
    if isinstance(value, str):
        return value
    return f"{value:,.0f}" if abs(value) >= 100 else f"{value:,.2f}".rstrip("0").rstrip(".")


def describe(feature: str, applicant: dict) -> str:
    """A feature and its value. All fields of a history the applicant lacks read the same."""
    if not applicant["has_bureau"] and (feature == "has_bureau" or feature.startswith("bureau_")):
        return "No credit bureau record"
    if not applicant["has_repayment_history"] and (
        feature == "has_repayment_history" or feature.startswith("inst_")
    ):
        return "No repayment history on earlier loans"
    name, value = LABELS[feature][0], applicant[feature]
    return f"{name}: {'not available' if value is None else show(feature, value)}"


def top_reasons(
    applicant: dict, contributions: dict[str, float], raising: bool, top: int = 3
) -> list[str]:
    """The strongest reasons that raised (or lowered) the risk, strongest first."""
    totals: dict[str, float] = {}
    for feature, contribution in contributions.items():
        text = describe(feature, applicant)
        totals[text] = totals.get(text, 0) + contribution
    sign, effect = (1, "raised the risk") if raising else (-1, "lowered the risk")
    ranked = sorted(totals, key=lambda text: sign * totals[text], reverse=True)
    return [f"{text} ({effect})" for text in ranked[:top] if sign * totals[text] > 0]


def input_problems(
    applicant: dict, categories: dict[str, list[str]], ranges: dict[str, list[float]]
) -> list[str]:
    """Values the model never saw in training, so its answer could not be trusted."""
    problems = []
    for feature, value in applicant.items():
        name = LABELS[feature][0]
        if value is None:
            continue
        if feature in categories:
            if value not in categories[feature]:
                # Cut long text: it comes from outside and is repeated in the answer.
                problems.append(f"{name}: '{value[:50]}' was not seen in training")
            continue
        low, high = ranges[feature]
        # Callers may round their numbers, so allow a tiny difference at the edges.
        at_edge = any(math.isclose(value, edge, rel_tol=1e-6) for edge in (low, high))
        if not (low <= value <= high or at_edge):
            problems.append(
                f"{name}: {show(feature, value)} is outside the training range "
                f"({show(feature, low)} to {show(feature, high)})"
            )
    return problems
