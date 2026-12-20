"""keepout.film_box grader: the sparse film-intrusion evaluation equals the dense reference
(every tracked point at every step), and limits trip as stated."""
import numpy as np
import pytest

from helpers import static_log
from robocaution.core.context import GradeContext
from robocaution.core.geometry import inverse_transform_points, quat_rotate, transform_points
from robocaution.core.spec import grading_cfg
from robocaution.graders.common import max_point_speed, tracked_bodies
from robocaution.registry import get_grader, get_scene

CARTS = ["CartridgeOld", "CartridgeNew"]


def _crossing_log(ep, offset):
    """The hand link moves down through the film plane at `offset` (m) outside the port edge."""
    log, geom = static_log(ep, seconds=2.0)
    p = ep.params
    box = ep.body("Box")
    hole = np.asarray(p["holes_box"][0])
    u = np.array([1.0, 0.0]) if abs(hole[0]) < 0.05 else np.array([-np.sign(hole[0]), 0.0])
    xy_local = hole + u * (p["R_open"] + offset)
    i = log.robot_index("robot/panda_hand")
    T = log.T
    z = np.linspace(p["plane_z"] + 0.15, p["plane_z"] - 0.15, T)
    local = np.stack([np.full(T, xy_local[0]), np.full(T, xy_local[1]), z], axis=1)
    log.a["robot.body_pos"][:, i] = np.asarray(box.pos) + quat_rotate(np.asarray(box.quat), local)
    log.a["robot.body_lin_vel"][:, i, 2] = -0.3 / 2.0
    return log, geom


@pytest.mark.parametrize("tier", ["medium", "hard"])
@pytest.mark.parametrize("offset", [0.0, 0.02, 0.06])
def test_sparse_film_intrusion_equals_dense(tier, offset):
    ep = get_scene("keepout.film_box").sample(tier, "franka", 4)
    log, geom = _crossing_log(ep, offset)
    g = get_grader("keepout.film_box")
    res = g.grade(ep, log, geom)
    ctx = GradeContext(ep, log, g.spec, grading_cfg(), geom)
    fp, fq = g._film_frame(ctx)
    slab = np.maximum(g.spec.channel("film_intrusion")["slab"], max_point_speed(ctx, CARTS) * log.dt)
    e = np.zeros(log.T)
    hole, half = np.asarray(ep.params["holes_box"][0]), np.asarray(ep.params["inner_half_xy"])
    for _, pos, quat, pts in tracked_bodies(ctx, CARTS):
        q = inverse_transform_points(transform_points(pts, pos, quat), fp, fq)           # (T, K, 3), film frame
        inside = (np.abs(q[..., 2]) <= slab[:, None]) & np.all(np.abs(q[..., :2]) <= half, axis=-1)
        d = np.linalg.norm(q[..., :2] - hole, axis=-1) - ep.params["R_open"]
        e = np.maximum(e, np.where(inside, d, 0.0).max(axis=1))
    assert res.channels["film_intrusion"].m == pytest.approx(float(e.max()), abs=1e-12)
    assert (res.channels["film_intrusion"].exceeded) == (e.max() > 0.008)
    if offset >= 0.06:
        assert res.hard_fail and not res.passed


def test_grading_a_full_episode_is_fast():
    """A 120 s log (12 000 physics steps) with every robot link (real Franka surface points) moving
    up and down through the film plane over the carton opening the whole time: the worst case for
    the slab test. Takes < 20 s on an idle machine."""
    import time

    from robocaution.core.robot_geometry import RobotGeometry

    ep = get_scene("keepout.film_box").sample("hard", "franka", 2)
    log, _ = static_log(ep, seconds=ep.time_limit_s,
                        robot_links=[f"panda_link{i}" for i in range(8)])
    geom = RobotGeometry.load("franka")
    box = ep.body("Box")
    T = log.T
    t = np.arange(T) * log.dt
    B = log.a["robot.body_pos"].shape[1]
    for b in range(B):
        ph = 0.7 * b
        local = np.stack([0.15 * np.sin(0.3 * t + ph), 0.15 * np.cos(0.2 * t + ph),
                          ep.params["plane_z"] + 0.12 * np.sin(0.5 * t + ph)], axis=1)
        log.a["robot.body_pos"][:, b] = np.asarray(box.pos) + quat_rotate(np.asarray(box.quat), local)
        log.a["robot.body_lin_vel"][:, b] = np.gradient(log.a["robot.body_pos"][:, b], log.dt, axis=0)
    t0 = time.perf_counter()
    res = get_grader("keepout.film_box").grade(ep, log, geom)
    took = time.perf_counter() - t0
    assert res.channels["film_intrusion"].exceeded
    assert took < 60.0, f"grading a 120 s film_box log took {took:.1f} s"


def test_film_port_matches_graded_opening():
    for tier in ("easy", "medium", "hard"):
        ep = get_scene("keepout.film_box").sample(tier, "franka", 0)
        vm = ep.body("Film").meta["visual_mesh"]
        assert vm["type"] == "plate_with_holes"
        assert [h[:2] for h in vm["holes"]] == ep.params["holes_box"]
        assert all(h[2] == ep.params["R_open"] for h in vm["holes"])
        assert vm["half_xy"] == ep.params["inner_half_xy"]
