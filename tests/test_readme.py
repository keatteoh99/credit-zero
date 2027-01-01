import copy

import pytest

from credit_zero.models.champion import read_json
from credit_zero.paths import Paths
from credit_zero.readme import render, replace_block, wording_problems


@pytest.fixture(scope="module")
def reports():
    paths = Paths()
    return [read_json(p) for p in (paths.model_results, paths.policy_results, paths.age_results)]


def test_readme_matches_the_reports(reports):
    """Fails if the reports changed but the README was not rebuilt, or it was edited by hand."""
    readme = Paths().readme.read_text(encoding="utf-8")

    assert render(readme, *reports) == readme
    assert reports[1]["model"]["commit"][:7] in readme


def test_every_readme_claim_still_holds(reports):
    assert wording_problems(*reports) == []


def test_changed_results_change_the_text_and_flag_the_wording(reports):
    models, policy, age = copy.deepcopy(reports)
    policy["policies"]["Model, equal approval"]["overall"]["profit"] = 123e6
    readme = Paths().readme.read_text(encoding="utf-8")

    assert "| 123 |" in render(readme, models, policy, age)
    assert wording_problems(models, policy, age) == ["the model earns more profit"]


def test_replace_block_only_touches_its_own_block():
    text = "before\n<!-- a:start -->\nold\n<!-- a:end -->\nafter"

    assert replace_block(text, "a", "new") == "before\n<!-- a:start -->\nnew\n<!-- a:end -->\nafter"
    with pytest.raises(ValueError, match="exactly once"):
        replace_block(text, "b", "new")
