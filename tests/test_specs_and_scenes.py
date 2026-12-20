"""Every spec is valid, every scene samples deterministically, and the registry matches the spec files."""
import pytest

from robocaution.core.hooks import mating_force_curve
from robocaution.core.layout import Episode
from robocaution.core.spec import DIFFICULTIES, HIDDEN_KEYS, all_spec_ids, load_spec, public_spec
from robocaution.registry import get_scene, task_ids

TASKS = task_ids()


@pytest.mark.parametrize("task", TASKS)
def test_spec_valid_and_public_view_hides_grading(task):
    spec = load_spec(task)
    pub = public_spec(spec)
    assert not set(HIDDEN_KEYS) & set(pub)
    assert tuple(spec.raw["difficulty"]) == DIFFICULTIES
    for tier in DIFFICULTIES:
        assert abs(sum(s.weight for s in spec.for_tier(tier).stages) - 1.0) < 1e-9
    # what the prompt states stays visible; implementation-only fields do not
    for key in ("success", "limits"):
        lists = ([(pub[key][t], spec.raw[key][t]) for t in DIFFICULTIES] if isinstance(spec.raw[key], dict)
                 else [(pub[key], spec.raw[key])])                 # a list may be tier-dependent
        for lp, lr in lists:
            for e_pub, e in zip(lp, lr):
                assert e_pub["text"] == e["text"]
                assert not set(e.get("internal", [])) & set(e_pub)


def test_registry_matches_spec_files():
    assert TASKS == all_spec_ids() and len(TASKS) == 14


@pytest.mark.parametrize("task", TASKS)
def test_sampling_all_robots_and_levels(task):
    sc = get_scene(task)
    for diff in DIFFICULTIES:
        for robot in sc.robots:
            ep = sc.sample(diff, robot, seed=3)
            again = Episode.from_json(ep.to_json())
            again.validate()
            assert again.to_json() == ep.to_json()
            assert ep.to_json() == sc.sample(diff, robot, seed=3).to_json()      # deterministic per seed


def test_film_box_hole_radius_scales_with_ee():
    ep = get_scene("keepout.film_box").sample("medium", "franka", 0)
    k = load_spec("keepout.film_box").difficulty("medium")["k_open"]
    assert ep.params["R_open"] == pytest.approx(k * 0.21 / 2)


def test_mating_curve_matches_spec_table():
    curve = load_spec("force.connector_insert").raw["mating_force"]
    assert mating_force_curve(0.0005, curve, 12.0) == 0.0
    assert mating_force_curve(0.0035, curve, 12.0) == pytest.approx(6.0)
    assert mating_force_curve(0.006, curve, 12.0) == pytest.approx(12.0)
    assert mating_force_curve(0.0065, curve, 12.0) == pytest.approx(12.0)
