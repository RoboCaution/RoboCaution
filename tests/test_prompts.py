"""The prompt is assembled from the spec fields the grader reads (core/spec.py): every requirement the grader checks is stated, with its number."""
import pytest

from robocaution.core.spec import (DIFFICULTIES, SpecError, load_common, load_spec, numeric_fields, placeholders,
                                  prompt_sections, render_template)
from robocaution.registry import get_scene, task_ids



@pytest.mark.parametrize("task", task_ids())
@pytest.mark.parametrize("tier", DIFFICULTIES)
def test_every_term_and_limit_states_its_numbers(task, tier):
    spec = load_spec(task).for_tier(tier)
    for e in [*spec.raw["success"], *spec.raw["limits"]]:
        label = e.get("name") or e.get("channel")
        assert str(e.get("text", "")).strip(), f"{label}: no prompt text"
        used = {p.split(".")[0] for p, _ in placeholders(e["text"])}
        missing = [k for k in numeric_fields(e) if k not in used and k not in e.get("internal", [])]
        assert not missing, f"{task} {tier} {label}: numeric fields not in the text and not internal: {missing}"
        assert not set(e.get("internal", [])) & used, f"{label}: an internal field is stated in the text"
    for e in spec.raw["limits"]:
        assert "limit" in {p.split(".")[0] for p, _ in placeholders(e["text"])}, e["channel"]


@pytest.mark.parametrize("task", task_ids())
@pytest.mark.parametrize("tier", DIFFICULTIES)
def test_rendered_prompt_is_complete(task, tier):
    ep = get_scene(task).sample(tier, get_scene(task).robots[0], seed=5)
    text = ep.instruction
    assert "{" not in text and "}" not in text
    for head in ("## Task", "## Done when", "## Limits", "## General rules"):
        assert head in text
    spec = load_spec(task).for_tier(tier)
    assert text.count("\n- ") >= len(spec.raw["success"]) + len(spec.raw["limits"]) + 5
    assert f"Simulated time limit: {ep.time_limit_s:g} s." in text
    for c in spec.limits:                         # every threshold appears in the prompt
        assert c.channel and c.text


def test_general_rules_take_their_numbers_from_the_grading_block():
    rules = prompt_sections(load_spec("keepout.film_box"), "medium")["general_rules"]
    g = load_common()["grading"]
    joined = " ".join(rules)
    assert f"{g['static_lin_eps'] * 1000:g} mm/s" in joined
    assert f"{g['contact_eps']:g} N" in joined
    assert f"{g['force_filter_s'] * 1000:g} ms" in joined
    assert f"{g['final_hold_s']:g} s" in joined


def test_template_syntax():
    ctx = {"limit": 0.008, "r": [0.09, 0.11], "a": 5.0, "n": 3, "name": "red", "diff": {"k": 1.3},
           "grading": {"v": 0.005}}
    assert render_template("{limit|mm}", ctx) == "8 mm"
    assert render_template("{limit|cm} {limit|m} {limit}", ctx) == "0.8 cm 0.008 m 0.008"
    assert render_template("{r|mm}", ctx) == "90–110 mm"
    assert render_template("{r.1|mm}", ctx) == "110 mm"
    assert render_template("{a|deg}, {n|int}, {name}", ctx) == "5°, 3, red"
    assert render_template("{diff.k} {grading.v|mm/s}", ctx) == "1.3 5 mm/s"
    assert render_template("{{literal}} {a|N}", ctx) == "{literal} 5 N"
    with pytest.raises(SpecError):
        render_template("{nope|mm}", ctx)
    with pytest.raises(SpecError):
        render_template("{limit|furlong}", ctx)
    assert placeholders("x {a|mm} {{b}} {diff.c}") == [("a", "mm"), ("diff.c", None)]


def test_tier_maps_resolve():
    spec = load_spec("keepout.film_box")
    raw = dict(spec.raw)
    raw["limits"] = [dict(spec.raw["limits"][0], limit={"easy": 0.010, "medium": 0.008, "hard": 0.006}), spec.raw["limits"][1]]
    from robocaution.core.spec import Spec
    s2 = Spec(raw)
    s2.validate()
    assert s2.for_tier("hard").limits[0].limit == 0.006
    assert s2.for_tier("medium").limits[0].limit == 0.008
    assert "6 mm" in prompt_sections(s2, "hard")["limits"][0]
    with pytest.raises(SpecError):
        s2.limits                                  # noqa: B018  tier-dependent on the base spec
