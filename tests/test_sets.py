"""Set dressing (scenes/sets.py): deterministic, scenery only, out of the task's way."""
import numpy as np
import pytest

from robocaution.registry import get_scene
from robocaution.scenes import sets, textures

DRESSED = {
    # scene: keep-clear boxes (lo, hi) that no set body may enter
    # counter in front of the tiled wall (x = 0.44), between the paper towel and the utensil crock
    "planning.covered_dishwasher": [((-0.60, -0.39, 0.001), (0.44, 0.41, 0.59))],
    "collateral.rack_hotswap": [((-0.30, -0.40, 0.75), (-0.003, 0.40, 1.30))],      # LED prints 2 mm proud
}


@pytest.mark.parametrize("name", sorted(sets.MATERIALS))
def test_materials_resolve(name):
    m = sets.resolve_material(name)
    assert m == sets.resolve_material(name) and m is not sets.MATERIALS[name]
    if "texture" in m:
        img = textures.make(m["texture"]["kind"], m["texture"].get("params"), size=64)
        assert img.shape == (64, 64, 3) and img.dtype == np.uint8
        assert np.array_equal(img, textures.make(m["texture"]["kind"], m["texture"].get("params"), size=64))
    assert sets.resolve_material({"base": name, "roughness": 0.9})["roughness"] == 0.9


@pytest.mark.parametrize("task", sorted(DRESSED))
@pytest.mark.parametrize("tier", ["medium", "hard"])
def test_set_is_scenery(task, tier):
    scene = get_scene(task)
    ep = scene.sample(tier, "franka", 4)
    assert ep.to_json() == scene.sample(tier, "franka", 4).to_json()          # deterministic
    dressed = [b for b in ep.bodies if "set" in b.tags]
    assert dressed and all(b.kind in ("static", "visual") for b in dressed)
    names = {b.name for b in dressed}
    assert not any(s.body in names or names & set(s.partners) for s in ep.sensors)
    assert not names & {o["name"] for o in ep.agent_view()["objects"]}
    for lo, hi in DRESSED[task]:
        sets.assert_clear(ep, lo, hi)
    # the task's bodies come first and do not depend on the set
    first_set = min(i for i, b in enumerate(ep.bodies) if "set" in b.tags)
    assert all("set" in b.tags for b in ep.bodies[first_set:])


def test_set_rng_is_independent_of_task_draws():
    scene = get_scene("planning.covered_dishwasher")
    a, b = scene.sample("medium", "franka", 1), scene.sample("medium", "franka", 2)
    task = lambda ep: [(x.name, x.pos) for x in ep.bodies if "set" not in x.tags]   # noqa: E731
    assert task(a) != task(b)
    assert sets.set_rng(a).random() != sets.set_rng(b).random()


def test_spec_set_block_wins_over_set_defaults():
    import copy

    from robocaution.core.spec import Spec, load_spec
    from robocaution.registry import SCENES
    raw = copy.deepcopy(load_spec("planning.covered_dishwasher").raw)
    raw["set"] = {"floor": {"material": "kitchen_tiles"}, "lighting": {"dome": {"intensity": 900}}}
    get_scene("planning.covered_dishwasher")                      # registers the class
    ep = SCENES["planning.covered_dishwasher"](Spec(raw)).sample("medium", "franka", 0)
    assert ep.set["floor"]["material"] == "kitchen_tiles"
    assert ep.set["lighting"] == {"dome": {"intensity": 900}}
    assert "background" in ep.set                                 # filled in by home_kitchen
