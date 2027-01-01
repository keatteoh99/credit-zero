import json

import pytest

from credit_zero import demo_page as build
from credit_zero.paths import Paths

ROOT = Paths().root


def test_near_peak_range():
    sweep = [
        {"cutoff": 0.05, "profit": 50},
        {"cutoff": 0.10, "profit": 97},
        {"cutoff": 0.15, "profit": 100},
        {"cutoff": 0.20, "profit": 90},
    ]

    assert build.near_peak_range(sweep) == [0.10, 0.15]


def test_fill_template_inserts_data_and_keeps_script_tags_safe():
    page = build.fill_template("<script>/*DATA*/</script>", {"a": 1}, {"text": "</script>"})

    assert "/*DATA*/" not in page
    assert 'const REAL={"a":1};' in page
    assert page.count("</script>") == 1


def test_fill_template_needs_the_placeholder():
    with pytest.raises(ValueError, match="exactly once"):
        build.fill_template("<script></script>", {}, {})


def test_published_page_has_every_section_and_matches_the_reports():
    page = (ROOT / "demo" / "index.html").read_text(encoding="utf-8")
    real = json.loads((ROOT / "demo" / "real_results.json").read_text(encoding="utf-8"))
    policy = json.loads((ROOT / "reports" / "policy_results.json").read_text(encoding="utf-8"))

    for section in ["summary", "policies", "cutoff-section", "age", "model", "limits", "applicant"]:
        assert f'id="{section}"' in page
    assert build.PLACEHOLDER not in page
    assert 'href="favicon.svg"' in page
    assert (ROOT / "demo" / "favicon.svg").exists()
    assert len(real["policies"]) == 5
    # Fails if the reports were regenerated but the page was not rebuilt.
    assert real["policies"] == policy["policies"]
    assert real["sweep"] == policy["test_sweep"]
    assert real["model"] == policy["model"]
    assert policy["model"]["commit"] in page


def test_page_is_not_built_from_reports_of_different_models():
    v1, v2 = {"model": {"version": "1"}}, {"model": {"version": "2"}}

    with pytest.raises(ValueError, match="different models"):
        build.build_real_results(v2, v1, v1)
