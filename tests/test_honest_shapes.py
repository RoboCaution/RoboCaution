"""What a body looks like is what it collides with.

A body with collision may not carry a raised non-colliding detail: such a visual differs from the
colliders that the robot and the grader use. Allowed on a colliding body: its own primitive / convex
parts and flat printed details (``stripe`` / ``disc``, no thicker than 1.5 mm).
"""
import pytest

from robocaution.core.spec import DIFFICULTIES
from robocaution.registry import get_scene, task_ids

FLAT_MAX = 0.0015            # m, thickest printed detail that may have no collision
SEEDS = (0, 1, 2, 3)


def violations(body) -> list[str]:
    if body.kind == "visual":
        return []
    out = []
    for d in body.meta.get("details", []):
        thick = min(d["size"]) if "size" in d else d["height"]
        if thick > FLAT_MAX:
            out.append(f"raised detail {d['name']!r} ({thick * 1000:.1f} mm)")
    return out


@pytest.mark.parametrize("task", task_ids())
def test_bodies_look_like_their_colliders(task):
    scene = get_scene(task)
    bad = set()
    for tier in DIFFICULTIES:
        for seed in SEEDS:
            for b in scene.sample(tier, scene.robots[0], seed).bodies:
                bad |= {f"{tier} seed {seed} {b.name}: {why}" for why in violations(b)}
    assert not bad, "\n".join(sorted(bad))
