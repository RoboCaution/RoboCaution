"""The visual task statement and the scene should describe the same work area."""
import numpy as np
import pytest

from robocaution.core.geometry import inverse_transform_points
from robocaution.core.spec import DIFFICULTIES
from robocaution.registry import get_scene, task_ids


@pytest.mark.parametrize("task", task_ids())
def test_camera_bounds(task):
    scene = get_scene(task)
    for tier in DIFFICULTIES:
        for robot in scene.robots:
            ep = scene.sample(tier, robot, seed=3)
            fixed = [c for c in ep.cameras if c["kind"] == "fixed"]
            mounted = [c for c in ep.cameras if c["kind"] == "mounted"]
            assert [c["name"] for c in fixed][:3] == ["forward", "left", "right"]
            assert all(c.get("note") for c in fixed[3:])   # a scene's extra views say what they show
            assert [c["name"] for c in mounted] == ["wrist"]
            assert all((c["width"], c["height"]) == (320, 320) for c in ep.cameras)
            for body in ep.bodies:
                if body.kind != "visual":
                    center, half = body.local_aabb()
                    for cam in fixed:                    # no fixed eye inside or touching an object
                        eye = inverse_transform_points(np.array([cam["eye"]]), body.pos, body.quat)[0]
                        assert np.any(abs(eye - center) >= half + 0.02), (cam["name"], body.name)
                details = body.meta.get("details", [])
                assert len({d["name"] for d in details}) == len(details)


def test_bay_indicator_and_return_mark_follow_reset():
    scene = get_scene("collateral.rack_hotswap")
    for seed in range(12):
        ep = scene.sample(seed=seed)
        assert ep.body("Led").pos[1] == ep.body("CarrierFaulty").pos[1]
        centers = {
            "FaultySlotMark": ep.params["faulty_slot"],
            "SpareSlotMark": ep.world_point("CarrierSpare", ep.params["carrier_body_offset"]),
        }
        for name, center in centers.items():
            mark = ep.body(name)
            assert mark.pos[:2] == pytest.approx(center[:2])
            assert mark.kind == "visual" and mark.opacity == 1
            assert mark.parts[0].shape.size[0] >= ep.params["carrier_length"]
