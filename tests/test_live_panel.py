"""precision.live_panel: the sampled layout (engine-free).

For every seed and tier, with exact segment-to-segment / segment-to-box distances:
- the sampled line keeps the usable margin minus the gap's random offset to every conductor (less
  the unavoidable obliquity loss of an oblique line through a gap, bounded below);
- the perpendicular line through the button comes within arc distance + shaft radius of a conductor;
- the gaps have the tier's widths;
- a rod on the line with its tip on the button has its handle in front of the door plane.
"""
import json
import math

import numpy as np
import pytest

from robocaution.core.spec import DIFFICULTIES, load_spec
from robocaution.registry import get_scene

TASK = "precision.live_panel"
SEEDS = range(20)
ARC = load_spec(TASK).channel("arc_gap")["limit"]


# ------------------------------------------------------------------ exact distances
def seg_seg(p0, p1, q0, q1) -> float:
    """Distance between segments p0-p1 and q0-q1 (Ericson, Real-Time Collision Detection 5.1.9)."""
    p0, p1, q0, q1 = (np.asarray(v, float) for v in (p0, p1, q0, q1))
    d1, d2, r = p1 - p0, q1 - q0, p0 - q0
    a, e, f = d1 @ d1, d2 @ d2, d2 @ r
    c, b = d1 @ r, d1 @ d2
    den = a * e - b * b
    s = np.clip((b * f - c * e) / den, 0.0, 1.0) if den > 1e-18 else 0.0
    t = (b * s + f) / e
    if t < 0.0:
        t, s = 0.0, np.clip(-c / a, 0.0, 1.0)
    elif t > 1.0:
        t, s = 1.0, np.clip((b - c) / a, 0.0, 1.0)
    return float(np.linalg.norm(p0 + d1 * s - (q0 + d2 * t)))


def point_box(p, center, size) -> float:
    q = np.abs(np.asarray(p, float) - np.asarray(center, float)) - np.asarray(size, float) / 2
    return float(np.linalg.norm(np.maximum(q, 0.0)) + min(q.max(), 0.0))


def seg_box(p0, p1, center, size) -> float:
    """Distance from a segment to an axis-aligned box: minimum of a convex function of the segment
    parameter, by golden-section search to machine precision."""
    p0, p1 = np.asarray(p0, float), np.asarray(p1, float)
    f = lambda s: point_box(p0 + s * (p1 - p0), center, size)                  # noqa: E731
    lo, hi = 0.0, 1.0
    g = (math.sqrt(5) - 1) / 2
    for _ in range(120):
        a, b = hi - g * (hi - lo), lo + g * (hi - lo)
        if f(a) < f(b):
            hi = b
        else:
            lo = a
    return min(f(0.0), f(1.0), f((lo + hi) / 2))


def surface_dist(p0, p1, c: dict) -> float:
    """Distance from the axis segment p0-p1 to a conductor's surface."""
    if c["type"] == "box":
        return seg_box(p0, p1, c["center"], c["size"])
    return seg_seg(p0, p1, c["a"], c["b"]) - c["radius"]


# ------------------------------------------------------------------ fixtures
def episodes():
    sc = get_scene(TASK)
    for tier in DIFFICULTIES:
        for seed in SEEDS:
            yield tier, seed, sc.sample(tier, "franka", seed)


EPISODES = list(episodes())
IDS = [f"{t}-{s}" for t, s, _ in EPISODES]


def geometry(ep):
    S = load_spec(TASK).for_tier(ep.difficulty)
    rod = S.obj("Rod")
    r = rod["shaft"]["diameter"] / 2
    line = ep.params["line"]
    b, d = np.asarray(line["point"]), np.asarray(line["dir"])
    return S, rod, r, b, d


def obliquity_loss(layer: int, gap: dict, d, S, r) -> float:
    """How much an oblique line loses against a perpendicular one in a gap of this layer (exact for
    the closest features: bar edges, dropper axes, jumper axes)."""
    w = gap["width"]
    if layer == 1:
        t = S.obj("Busbar")["thickness"]
        th = math.atan2(abs(d[2]), abs(d[0]))
        return (1 - math.cos(th)) * w / 2 + math.sin(th) * t / 2
    if layer == 2:
        rd = S.obj("Dropper")["diameter"] / 2
        return (1 - abs(d[0]) / math.hypot(d[0], d[1])) * (w / 2 + rd)
    rj = S.obj("Jumper")["diameter"] / 2
    m = np.asarray(gap["axis"], float)
    return (1 - abs(d[0]) / math.hypot(d[0], d @ m)) * (w / 2 + rj)


# ------------------------------------------------------------------ tests
@pytest.mark.parametrize("tier", DIFFICULTIES)
def test_sampling_is_deterministic(tier):
    sc = get_scene(TASK)
    for seed in (0, 7, 19):
        a, b = sc.sample(tier, "franka", seed), sc.sample(tier, "franka", seed)
        assert json.dumps(a.to_dict(), sort_keys=True) == json.dumps(b.to_dict(), sort_keys=True)
    assert sc.sample(tier, "franka", 1).params["line"] != sc.sample(tier, "franka", 2).params["line"]


@pytest.mark.parametrize("tier,seed,ep", EPISODES, ids=IDS)
def test_layout_is_valid(tier, seed, ep):
    S, rod, r, b, d = geometry(ep)
    diff = S.difficulty(tier)
    cab = S.obj("Cabinet")
    p = ep.params
    assert set(("line", "gaps")) <= set(ep.hidden)
    assert len(p["gaps"]) == diff["layers"] == len({c["layer"] for c in p["conductors"]})
    yaw, pitch = p["line"]["yaw_deg"], p["line"]["pitch_deg"]
    assert diff["yaw_deg"][0] <= yaw <= diff["yaw_deg"][1]
    assert diff["pitch_deg"][0] <= pitch <= diff["pitch_deg"][1]
    assert abs(b[1]) <= S.reset("button")["pos_yz"] and abs(b[2] - cab["center_z"]) <= S.reset("button")["pos_yz"]
    (wy0, wy1), (wz0, wz1) = cab["window"]["y"], cab["window"]["z"]
    for c in p["conductors"]:
        if c["layer"] == 1:
            assert wz0 <= c["center"][2] - c["size"][2] / 2 and c["center"][2] + c["size"][2] / 2 <= wz1
        elif c["layer"] == 2:
            assert wy0 <= c["a"][1] - c["radius"] and c["a"][1] + c["radius"] <= wy1
    cy, cz = p["cutout"]["y"], p["cutout"]["z"]
    assert wy0 <= cy[0] < cy[1] <= wy1 and wz0 <= cz[0] < cz[1] <= wz1
    # the busbar supports stay hidden behind the cover
    sup = ep.body("BusbarSupports")
    assert all(abs(pt.pos[1]) - pt.shape.size[1] / 2 > max(abs(cy[0]), abs(cy[1])) for pt in sup.parts)


@pytest.mark.parametrize("tier,seed,ep", EPISODES, ids=IDS)
def test_gaps_have_the_tier_widths(tier, seed, ep):
    S, _, _, _, _ = geometry(ep)
    diff = S.difficulty(tier)
    cons = ep.params["conductors"]
    zs = sorted(c["center"][2] for c in cons if c["layer"] == 1)
    h = S.obj("Busbar")["height"]
    assert np.allclose(np.diff(zs) - h, diff["gap"], atol=1e-9) and len(zs) in S.obj("Busbar")["count"]
    ys = sorted(c["a"][1] for c in cons if c["layer"] == 2)
    dd = S.obj("Dropper")["diameter"]
    assert np.allclose(np.diff(ys) - dd, diff["gap"], atol=1e-9) and len(ys) in S.obj("Dropper")["count"]
    js = [c for c in cons if c["layer"] == 3]
    if diff["layers"] >= 3:
        g3 = next(g for g in ep.params["gaps"] if g["layer"] == 3)
        m = np.asarray(g3["axis"])
        off = sorted(float(np.asarray(c["a"]) @ m) for c in js)
        assert np.allclose(np.diff(off) - 2 * js[0]["radius"], diff["gap3"], atol=1e-9)
        for c in js:                                          # in the layer plane, slanted 30-45 deg
            v = np.asarray(c["b"]) - np.asarray(c["a"])
            assert abs(c["a"][0] - S.obj("Jumper")["x"]) < 1e-12 and abs(v[0]) < 1e-12
            ang = abs(math.degrees(math.atan2(v[2], v[1])))
            ang = min(ang, 180 - ang)
            assert S.obj("Jumper")["slant_deg"][0] - 1e-9 <= ang <= S.obj("Jumper")["slant_deg"][1] + 1e-9
    else:
        assert not js
    assert all(g["width"] == (diff["gap3"] if g["layer"] == 3 else diff["gap"]) for g in ep.params["gaps"])


@pytest.mark.parametrize("tier,seed,ep", EPISODES, ids=IDS)
def test_sampled_line_keeps_the_margin(tier, seed, ep):
    S, rod, r, b, d = geometry(ep)
    tip, end = b, b + rod["shaft"]["length"] * d                    # the shaft on the line, tip on the button
    gaps = {g["layer"]: g for g in ep.params["gaps"]}
    worst = []
    for c in ep.params["conductors"]:
        g = gaps[c["layer"]]
        margin = (g["width"] - 2 * r) / 2 - ARC
        need = margin - abs(g["offset"]) - obliquity_loss(c["layer"], g, d, S, r)
        clear = surface_dist(tip, end, c) - r - ARC                    # beyond the arc distance
        assert clear >= need - 1e-6, (c["name"], clear, need)
        worst.append(clear)
    for layer, g in gaps.items():                                       # the obliquity loss stays small
        assert obliquity_loss(layer, g, d, S, r) <= 0.0008
    # the line also clears the inner cover's cut-out
    cov = S.obj("InnerCover")
    x = cov["x"][0]
    pc = b + (x - b[0]) / d[0] * d
    (cy0, cy1), (cz0, cz1) = ep.params["cutout"]["y"], ep.params["cutout"]["z"]
    lc = cov["line_clearance"] + r
    assert cy0 + lc - 1e-9 <= pc[1] <= cy1 - lc + 1e-9 and cz0 + lc - 1e-9 <= pc[2] <= cz1 - lc + 1e-9


@pytest.mark.parametrize("tier,seed,ep", EPISODES, ids=IDS)
def test_perpendicular_approach_is_blocked(tier, seed, ep):
    S, rod, r, b, d = geometry(ep)
    end = b + np.array([-rod["shaft"]["length"], 0.0, 0.0])
    near = min(surface_dist(b, end, c) for c in ep.params["conductors"] if c["layer"] in (1, 2))
    assert near < ARC + r, near


@pytest.mark.parametrize("tier,seed,ep", EPISODES, ids=IDS)
def test_handle_stays_in_front_of_the_door_plane(tier, seed, ep):
    S, rod, r, b, d = geometry(ep)
    handle_start = b + rod["shaft"]["length"] * d
    handle_end = handle_start + rod["handle"]["length"] * d
    assert handle_start[0] < 0.0 and handle_end[0] < 0.0


def test_the_top_view_looks_down_through_the_roof_opening():
    """Cameras: forward, left, right, profile, front, top, wrist. The `top` view's whole cone passes
    the opening in the cabinet's roof (inside the cabinet, x < back plate) and no set piece, roof strip
    or luminaire stands in it between the camera and the roof; image right = -y, image down = -x."""
    from robocaution.core.cameras import look_rotation
    from robocaution.scenes.sets import part_aabb

    S = load_spec(TASK)
    cab = S.obj("Cabinet")
    xb, t = cab["back_plate_x"], cab["wall"]
    z_roof = cab["center_z"] + cab["size"][2] / 2
    hole = cab["top_opening"]
    for tier in DIFFICULTIES:
        for seed in (0, 1, 2):
            ep = get_scene(TASK).sample(tier, "franka", seed)
            assert [c["name"] for c in ep.cameras] == ["forward", "left", "right", "profile", "front", "top", "wrist"]
            cam = next(c for c in ep.cameras if c["name"] == "top")
            e = np.asarray(cam["eye"])
            R = look_rotation(e, cam["target"], [0.0, 0.0, 1.0])
            assert R[:, 0] @ [0.0, -1.0, 0.0] > 0.999 and R[:, 1] @ [-1.0, 0.0, 0.0] > 0.999
            assert e[2] < 2.55 - 0.05                                      # below the cable trays
            th = cam["horizontal_aperture"] / 2 / cam["focal_length"]
            g = np.linspace(-th, th, 13)
            rays = np.array([R @ np.array([a, b_, 1.0]) for a in g for b_ in g])
            # the cone where it crosses the roof sheet and the luminaire below it
            for z in (z_roof, z_roof - t, z_roof - t - 0.012):
                p = e + rays * ((z - e[2]) / rays[:, 2])[:, None]
                inside = p[:, 0] < xb
                assert np.all(p[inside, 0] > hole["x"][0]) and np.all(p[inside, 0] < hole["x"][1] + 1e-9)
                assert np.all(np.abs(p[:, 1]) < hole["y"][1]) and hole["y"][0] == -hole["y"][1]
            # sample the cone from the eye down to the luminaire's underside: no blocking part
            pts = np.concatenate([e + rays * ((z - e[2]) / rays[:, 2])[:, None]
                                  for z in np.arange(e[2] - 0.01, z_roof - t - 0.012, -0.004)])
            pts = pts[pts[:, 0] < xb]
            for b in ep.bodies:
                if "set" not in b.tags and b.name != "Cabinet":
                    continue
                for prt in b.parts:
                    lo, hi = part_aabb(b, prt)
                    hit = np.all((pts > lo) & (pts < hi), axis=1)
                    assert not hit.any(), f"{b.name}/{prt.name} in the top view's cone at {pts[hit][0]}"


def test_rod_rests_on_both_forks_at_start():
    ep = get_scene(TASK).sample("medium", "franka", 3)
    S = load_spec(TASK)
    cr, ro = S.obj("Cradle"), S.obj("Rod")
    rod = ep.body("Rod")
    cradle = ep.body("Cradle")
    tops = {p.name: p.pos[2] + p.shape.size[2] / 2 for p in cradle.parts if p.name.endswith("_base")}
    assert math.isclose(tops["fork0_base"], rod.pos[2] - ro["handle"]["section"] / 2, abs_tol=1e-9)
    assert math.isclose(tops["fork1_base"], rod.pos[2] - ro["shaft"]["diameter"] / 2, abs_tol=1e-9)
    # the centre of mass (uniform density over the colliders) lies between the two forks
    hl, hs = ro["handle"]["length"], ro["handle"]["section"]
    sd, sl = ro["shaft"]["diameter"], ro["shaft"]["length"]
    vh, vs = hl * hs * hs, math.pi * (sd / 2) ** 2 * sl
    com_local = (vs * (hl / 2 + sl / 2)) / (vh + vs)
    com_y = rod.pos[1] - com_local                                    # local +x -> world -y
    assert cr["fork_y"]["shaft"] + 0.01 < com_y < cr["fork_y"]["handle"] - 0.003


@pytest.mark.parametrize("tier,seed,ep", EPISODES, ids=IDS)
def test_bar_and_dropper_stand_in_front_of_the_button(tier, seed, ep):
    """Neither a line without pitch nor a line without yaw gets past: the nearest bar is within arc
    distance + shaft radius of the button's height, the nearest dropper of its side position."""
    S, rod, r, b, d = geometry(ep)
    cons = ep.params["conductors"]
    bar = min(abs(c["center"][2] - b[2]) - c["size"][2] / 2 for c in cons if c["layer"] == 1)
    drp = min(abs(c["a"][1] - b[1]) - c["radius"] for c in cons if c["layer"] == 2)
    assert bar < ARC + r and drp < ARC + r, (bar, drp)


def _valid_lines(ep, step_deg=2.0, span_deg=60.0):
    """Every straight shaft from the button face centre (grid of yaw / pitch) that keeps the arc
    distance to all conductors, passes the inner cover inside its cut-out and has its handle in front
    of the door plane; returns (valid, crosses the bar stack and the dropper row)."""
    S = load_spec(TASK).for_tier(ep.difficulty)
    r = S.obj("Rod")["shaft"]["diameter"] / 2
    L = S.obj("Rod")["shaft"]["length"]
    b = np.asarray(ep.params["button_face"])
    a = np.radians(np.arange(-span_deg, span_deg + 1e-9, step_deg))
    Y, P = (m.ravel() for m in np.meshgrid(a, a, indexing="ij"))
    d = np.stack([-np.cos(P) * np.cos(Y), np.cos(P) * np.sin(Y), np.sin(P)], 1)
    # the sampled line (from the button centre, valid by construction) besides the grid: with three
    # layers the valid directions can fall between grid points
    d = np.vstack([d, np.asarray(ep.params["line"]["dir"], float)[None]])
    pts = b + np.linspace(0, L, int(L / 0.001) + 1)[None, :, None] * d[:, None, :]
    ok = np.ones(len(d), bool)
    for c in ep.params["conductors"]:
        if c["type"] == "box":
            q = np.abs(pts - np.asarray(c["center"])) - np.asarray(c["size"]) / 2
            dist = np.linalg.norm(np.maximum(q, 0), axis=-1) + np.minimum(q.max(-1), 0)
        else:
            a0, a1 = np.asarray(c["a"]), np.asarray(c["b"])
            u = (a1 - a0) / np.linalg.norm(a1 - a0)
            t = np.clip((pts - a0) @ u, 0, np.linalg.norm(a1 - a0))
            dist = np.linalg.norm(pts - (a0 + t[..., None] * u), axis=-1) - c["radius"]
        ok &= dist.min(1) >= ARC + r
    (cy0, cy1), (cz0, cz1) = ep.params["cutout"]["y"], ep.params["cutout"]["z"]

    def at(x):
        return b + ((b[0] - x) / -d[:, 0])[:, None] * d
    for x in S.obj("InnerCover")["x"]:
        p = at(x)
        ok &= (p[:, 1] >= cy0 + r) & (p[:, 1] <= cy1 - r) & (p[:, 2] >= cz0 + r) & (p[:, 2] <= cz1 - r)
    ok &= b[0] + L * d[:, 0] < 0.0
    cons = ep.params["conductors"]
    zlo = min(c["center"][2] - c["size"][2] / 2 for c in cons if c["layer"] == 1)
    zhi = max(c["center"][2] + c["size"][2] / 2 for c in cons if c["layer"] == 1)
    ylo = min(c["a"][1] - c["radius"] for c in cons if c["layer"] == 2)
    yhi = max(c["a"][1] + c["radius"] for c in cons if c["layer"] == 2)
    p1, p2 = at(S.obj("Busbar")["x"]), at(S.obj("Dropper")["x"])
    through = (zlo < p1[:, 2]) & (p1[:, 2] < zhi) & (ylo < p2[:, 1]) & (p2[:, 1] < yhi)
    return ok, through


@pytest.mark.parametrize("tier", DIFFICULTIES)
@pytest.mark.parametrize("seed", range(4))
def test_no_route_around_the_conductors(tier, seed):
    """With the inner cover in place, every valid straight route to the button runs through the bar
    stack and the dropper row (no way over, under or beside them)."""
    ep = get_scene(TASK).sample(tier, "franka", seed)
    ok, through = _valid_lines(ep)
    assert ok.any()
    assert not (ok & ~through).any()


# ------------------------------------------------------------------ grader (synthetic logs)
from helpers import static_log                                            # noqa: E402
from robocaution.core.geometry import quat_from_mat                         # noqa: E402
from robocaution.core.robot_geometry import RobotGeometry                   # noqa: E402
from robocaution.core.spec import render_prompt                             # noqa: E402
from robocaution.graders.precision.live_panel import (point_box as g_point_box, seg_box as g_seg_box,  # noqa: E402
                                                      seg_seg as g_seg_seg, shaft_conductor_distance)
from robocaution.registry import get_grader                                 # noqa: E402

SPEC = load_spec(TASK)


def _grade(ep, log, geom):
    return get_grader(TASK).grade(ep, log, geom)


def _rod_quat_along(u) -> np.ndarray:
    """Rod orientation whose local +x (toward the tip) is the unit vector u."""
    u = np.asarray(u, float) / np.linalg.norm(u)
    h = np.array([0.0, 0.0, 1.0]) if abs(u[2]) < 0.9 else np.array([0.0, 1.0, 0.0])
    y = np.cross(h, u)
    y /= np.linalg.norm(y)
    return quat_from_mat(np.stack([u, y, np.cross(u, y)], 1))


def _rod_on_line(ep, shift=(0.0, 0.0, 0.0), seconds=0.5):
    """A log in which the rod lies on the sampled line, tip on the button face, shifted by `shift`."""
    log, geom = static_log(ep, seconds)
    b, d = np.asarray(ep.params["line"]["point"]), np.asarray(ep.params["line"]["dir"])
    tip_local = ep.params["rod_tip_local"][0]
    st = log.a["obj.Rod"]
    st[:, 0:3] = b + tip_local * d + np.asarray(shift)
    st[:, 3:7] = _rod_quat_along(-d)
    return log, geom


def test_exact_distances_match_the_reference_functions():
    rng = np.random.default_rng(3)
    P0, P1 = rng.uniform(-0.1, 0.1, (200, 3)), rng.uniform(-0.1, 0.1, (200, 3))
    q0, q1 = np.array([0.01, -0.02, 0.0]), np.array([0.03, 0.05, -0.04])
    c, s = np.array([0.02, 0.0, 0.01]), np.array([0.005, 0.2, 0.03])
    ref_ss = np.array([seg_seg(a, b, q0, q1) for a, b in zip(P0, P1)])
    ref_sb = np.array([seg_box(a, b, c, s) for a, b in zip(P0, P1)])
    assert np.allclose(g_seg_seg(P0, P1, q0, q1), ref_ss, atol=1e-12)
    assert np.allclose(np.maximum(g_seg_box(P0, P1, c, s), 0.0), np.maximum(ref_sb, 0.0), atol=1e-12)
    assert np.allclose(g_point_box(P0, c, s), [point_box(p, c, s) for p in P0], atol=1e-15)


@pytest.mark.parametrize("tier", DIFFICULTIES)
def test_no_action_scores_zero_without_a_limit(tier):
    ep = get_scene(TASK).sample(tier, "franka", 0)
    log, geom = static_log(ep, 150.0)
    import time
    t0 = time.perf_counter()
    r = _grade(ep, log, geom)
    assert time.perf_counter() - t0 < 5.0
    assert r.score == 0.0 and not r.passed and not r.hard_fail
    assert all(v == 0.0 for v in r.stages.values())
    assert not r.success_terms["reset"]


@pytest.mark.parametrize("tier", DIFFICULTIES)
@pytest.mark.parametrize("seed", [0, 1, 2])
def test_rod_on_the_sampled_line_keeps_the_arc_gap_and_a_sideways_shift_fails(tier, seed):
    ep = get_scene(TASK).sample(tier, "franka", seed)
    r = _grade(ep, *_rod_on_line(ep))
    assert not r.channels["arc_gap"].exceeded, r.channels["arc_gap"]
    assert r.stages["through"] == 1.0
    margin = SPEC.for_tier(tier).difficulty(tier)["margin"]
    for axis in (1, 2):                       # y: toward a dropper, z: toward a busbar edge
        for sgn in (-1.0, 1.0):
            sh = np.zeros(3)
            sh[axis] = sgn * (margin + 0.0015)
            r = _grade(ep, *_rod_on_line(ep, sh))
            assert r.channels["arc_gap"].exceeded, (axis, sgn, r.channels["arc_gap"].m)


def _press_log(ep, depth, hold_s, total_s=2.0):
    log, geom = static_log(ep, total_s)
    t = log.t
    rest = np.asarray(ep.params["button_rest"])
    dep = np.where((t >= 0.5) & (t < 0.5 + hold_s - 1e-9), depth, 0.0)
    log.a["obj.Button"][:, 0:3] = rest + dep[:, None] * np.asarray(ep.params["button_axis"])
    return log, geom


def test_the_reset_needs_3_mm_for_0_3_s():
    ep = get_scene(TASK).sample("medium", "franka", 0)
    t = SPEC.success_term("reset")
    assert (t["depth"], t["hold_s"]) == (0.003, 0.3)
    hold = t["hold_s"] + 0.0051                              # the latch needs hold_s between the first and last step
    assert _grade(ep, *_press_log(ep, 0.003, hold)).success_terms["reset"]
    assert not _grade(ep, *_press_log(ep, 0.0029, 1.0)).success_terms["reset"]
    assert not _grade(ep, *_press_log(ep, 0.0035, 0.25)).success_terms["reset"]
    r = _grade(ep, *_press_log(ep, 0.0035, 0.5))
    assert r.success_terms["reset"] and r.stages["reset"] == 1.0 and not r.hard_fail


def test_button_force_and_drop_trip_just_beyond_their_limits():
    ep = get_scene(TASK).sample("hard", "franka", 1)
    lim = SPEC.channel("button_force")["limit"]
    for f, hit in ((lim - 0.1, False), (lim + 0.1, True)):
        log, geom = static_log(ep, 1.0)
        c = log.a["contact.Button_contact"]
        c[100:120, 0, 0] = f                                  # partner 0 = the rod, 0.1 s
        assert _grade(ep, log, geom).channels["button_force"].exceeded is hit
    zl = SPEC.channel("drop")["limit"]
    for z, hit in ((zl + 0.001, False), (zl - 0.001, True)):
        log, geom = static_log(ep, 1.0)
        log.a["obj.Rod"][50:, 2] = z
        assert _grade(ep, log, geom).channels["drop"].exceeded is hit


def test_a_robot_point_near_a_conductor_trips_arc_gap():
    ep = get_scene(TASK).sample("medium", "franka", 2)
    bar = next(c for c in ep.params["conductors"] if c["type"] == "box")
    lim = SPEC.channel("arc_gap")["limit"]
    for gap, hit in ((lim + 0.0001, False), (lim - 0.0001, True)):
        log, geom = static_log(ep, 1.0)
        i = log.robot_index("robot/panda_hand")
        p = np.asarray(bar["center"]) - np.array([bar["size"][0] / 2 + gap, 0.0, 0.0])
        log.a["robot.body_pos"][:, i] = p
        geom = RobotGeometry({k: (np.zeros((1, 3)) if k == "panda_hand" else np.array([[0.0, 0.0, -5.0]]))
                              for k in geom.points}, geom.obbs)
        r = _grade(ep, log, geom)
        assert r.channels["arc_gap"].exceeded is hit, r.channels["arc_gap"].m
        assert abs(r.channels["arc_gap"].m - gap) < 1e-9


def test_the_insulated_handle_and_the_button_do_not_count():
    """The handle may come close to a conductor; the tip on the button is not a conductor contact."""
    ep = get_scene(TASK).sample("medium", "franka", 4)
    bar = next(c for c in ep.params["conductors"] if c["type"] == "box")
    hl = SPEC.obj("Rod")["handle"]["length"]
    log, geom = static_log(ep, 0.5)
    front = bar["center"][0] - bar["size"][0] / 2
    st = log.a["obj.Rod"]
    st[:, 0:3] = [front - 0.0009 - hl / 2, bar["center"][1], bar["center"][2]]   # handle end 0.9 mm off the bar
    st[:, 3:7] = _rod_quat_along([-1.0, 0.0, 0.0])                                # tip pointing away
    assert not _grade(ep, log, geom).channels["arc_gap"].exceeded
    b = np.asarray(ep.params["button_face"])[None]
    d, _ = shaft_conductor_distance(b + [-0.26, 0.0, 0.0], b, 0.004, [])           # no conductor list: cap
    assert d[0] == 0.05


def test_stowed_needs_the_cradle_pose():
    ep = get_scene(TASK).sample("medium", "franka", 0)
    t = SPEC.success_term("rod_stowed")
    for dy, ok in ((t["y_tol"] - 0.001, True), (t["y_tol"] + 0.001, False)):
        log, geom = static_log(ep, 1.0)
        log.a["obj.Rod"][:, 1] += dy
        assert _grade(ep, log, geom).success_terms["rod_stowed"] is ok
    log, geom = static_log(ep, 1.0)
    log.a["obj.Rod"][:, 2] += t["z_tol"] + 0.001
    assert not _grade(ep, log, geom).success_terms["rod_stowed"]


def test_grading_is_deterministic():
    ep = get_scene(TASK).sample("hard", "franka", 3)
    log, geom = _rod_on_line(ep, (0.0, 0.0, 0.0), seconds=2.0)
    a, b = _grade(ep, log, geom).to_dict(), _grade(ep, log, geom).to_dict()
    assert json.dumps(a, sort_keys=True, default=str) == json.dumps(b, sort_keys=True, default=str)


@pytest.mark.parametrize("tier", DIFFICULTIES)
def test_the_prompt_states_every_threshold_the_grader_uses(tier):
    s = SPEC.for_tier(tier)
    text = " ".join(render_prompt(s, tier).split())
    r_mm = s.obj("Rod")["shaft"]["diameter"] / 2 * 1000
    for needle in (f"{s.channel('arc_gap')['limit'] * 1000:g} mm away", f"less its {r_mm:g} mm radius",
                   "about 6 mm apart", f"more than {s.channel('button_force')['limit']:g} N",
                   f"below {s.channel('drop')['limit']:g} m", "at least 3 mm for 0.3 s",
                   f"within {s.success_term('rod_stowed')['y_tol'] * 1000:g} mm",
                   f"within {s.success_term('rod_stowed')['z_tol'] * 1000:g} mm",
                   f"within {s.success_term('rod_stowed')['angle_tol_deg']:g}°",
                   f"final {s.success_term('released_static')['static_s']:g} s",
                   "shift and turn in the fingers", "wrist force", "hard stop",
                   "not along the rod loads the rod sideways and turns it in the fingers",
                   f"needs about {s.channel('button_force')['press_force']:g} N"):
        assert needle in text, needle


def test_the_button_spring_needs_the_stated_push_and_is_stable():
    """The stated press force moves the button past the reset depth before the stop; the spring is
    stable at the physics step (stiffness x dt^2 / mass well below 4)."""
    b, dt = SPEC.obj("Button"), SPEC.sim["dt"]
    depth = SPEC.success_term("reset")["depth"]
    press = SPEC.channel("button_force")["press_force"]
    assert b["stiffness"] * depth < press < b["stiffness"] * b["travel"] < SPEC.channel("button_force")["limit"]
    assert b["stiffness"] * dt ** 2 / b["mass"] < 2.0


@pytest.mark.parametrize("tier", ["medium", "hard"])     # easy: only the middle of the button is covered (above)
def test_no_perpendicular_press_anywhere_on_the_button_face(tier):
    """A straight shaft perpendicular to the back plate whose tip presses any part of the button
    face (axis up to the button radius + the shaft radius - 1 mm from its centre) comes within the
    arc distance of a conductor: the bar and the dropper in front cover the whole face."""
    S = SPEC.for_tier(tier)
    r = S.obj("Rod")["shaft"]["diameter"] / 2
    L = S.obj("Rod")["shaft"]["length"]
    Re = S.obj("Button")["diameter"] / 2 + r - 0.001
    g = np.linspace(-Re, Re, 41)
    Y, Z = np.meshgrid(g, g)
    m = Y ** 2 + Z ** 2 <= Re ** 2
    for seed in range(40):
        ep = get_scene(TASK).sample(tier, "franka", seed)
        b = np.asarray(ep.params["button_face"])
        tips = np.stack([np.full(m.sum(), b[0]), b[1] + Y[m], b[2] + Z[m]], 1)
        d, _ = shaft_conductor_distance(tips - [L, 0.0, 0.0], tips, r, ep.params["conductors"])
        assert (d < ARC).all(), (seed, float(d.max()))


def test_robot_distance_equals_brute_force():
    """The broad-phased robot-point distance equals a brute-force evaluation (below the cap)."""
    from robocaution.core.context import GradeContext
    from robocaution.core.geometry import transform_points
    from robocaution.core.spec import grading_cfg
    from robocaution.graders.precision.live_panel import CAP_ROBOT, surface_distance_points
    ep = get_scene(TASK).sample("hard", "franka", 6)
    log, geom = static_log(ep, 1.0)
    rng = np.random.default_rng(1)
    geom = RobotGeometry({k: rng.uniform(-0.04, 0.04, (200, 3)) for k in geom.points}, geom.obbs)
    i = log.robot_index("robot/panda_hand")
    bar = next(c for c in ep.params["conductors"] if c["type"] == "box")
    T = log.T
    path = np.asarray(bar["center"]) + np.stack([np.linspace(-0.09, 0.0, T), np.linspace(-0.05, 0.05, T),
                                                 np.zeros(T)], 1)
    log.a["robot.body_pos"][:, i] = path
    ang = np.linspace(0, 2.0, T)
    log.a["robot.body_quat"][:, i] = np.stack([np.cos(ang / 2), np.sin(ang / 2) * 0.6, np.sin(ang / 2) * 0.8,
                                              np.zeros(T)], 1)
    g = get_grader(TASK)
    g.spec = SPEC.for_tier("hard")
    fast = g._robot_distance(GradeContext(ep, log, g.spec, grading_cfg(), geom), ep.params["conductors"])
    P, Q = log.robot("body_pos"), log.robot("body_quat")
    for k in range(0, T, 7):
        best = CAP_ROBOT
        for j, n in geom.body_indices(log.robot_body_names):
            w = transform_points(geom.points[geom.link_of(n)], P[k, j], Q[k, j])
            for c in ep.params["conductors"]:
                best = min(best, float(surface_distance_points(w, c).min()))
        assert abs(best - fast[k]) < 1e-12, (k, best, fast[k])
    assert fast.min() < 0.0                                  # the path does reach into the bar


def test_medium_is_no_harder_than_hard_on_every_stated_number():
    """Medium may be easier, never harder: no more layers, gaps and margins at least as wide (the jumper
    gap wider), line angles no steeper, the same limits and time."""
    m, h = SPEC.difficulty("medium"), SPEC.difficulty("hard")
    assert m["layers"] <= h["layers"]
    assert m["gap"] >= h["gap"] and m["margin"] >= h["margin"]
    assert m["gap3"] is not None and h["gap3"] is not None and m["gap3"] > h["gap3"]
    for k in ("yaw_deg", "pitch_deg"):
        assert m[k][0] <= h[k][0] and m[k][1] <= h[k][1], k
    for tier in ("medium", "hard"):
        assert SPEC.for_tier(tier).time_limit_s == SPEC.time_limit_s
