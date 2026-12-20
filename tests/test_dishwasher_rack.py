"""impact.dishwasher_rack: sampling, rack patterns, loading order and bay geometry without Isaac Sim."""
import numpy as np
import pytest

from robocaution.core.geometry import quat_rotate
from robocaution.core.robot_geometry import RobotGeometry
from robocaution.core.spec import DIFFICULTIES
from robocaution.registry import get_scene
from robocaution.scenes.impact import dishwasher_rack as dr

TASK = "impact.dishwasher_rack"
SEEDS = range(20)
TCP_OFF = 0.1034            # panda_hand frame -> TCP along the approach axis
FLANGE = 0.107              # panda_link7 joint axis origin -> hand frame along the approach axis


def order_works(filled, order) -> bool:
    f = set(map(tuple, filled))
    for cell in order:
        if not dr.reachable(tuple(cell), f):
            return False
        f.add(tuple(cell))
    return True


def _cells(ep, key):
    return {(int(c[0]), int(c[1])) for c in ep.params[key]}


@pytest.mark.parametrize("tier", DIFFICULTIES)
def test_sampling_is_deterministic(tier):
    scene = get_scene(TASK)
    for seed in (0, 7):
        assert scene.sample(tier, "franka", seed).to_json() == scene.sample(tier, "franka", seed).to_json()


@pytest.mark.parametrize("tier", DIFFICULTIES)
def test_patterns_per_tier(tier):
    scene = get_scene(TASK)
    mirrored, open_cols = set(), set()
    for seed in SEEDS:
        ep = scene.sample(tier, "franka", seed)
        ep.validate()
        filled, empty = _cells(ep, "prefilled_cells"), _cells(ep, "empty_cells")
        n_fill, n_load = (6, 2) if tier == "easy" else (5, 4)
        assert len(filled) == n_fill and len(empty) == 9 - n_fill and not filled & empty
        assert len(ep.params["prefilled"]) == n_fill and len(ep.params["to_load"]) == n_load
        rows = [sum(1 for r, _ in filled if r == k) for k in range(3)]
        assert all((2, c) in filled for c in range(3))
        if tier == "easy":
            assert rows == [0, 3, 3]
        elif tier == "medium":
            assert rows == [0, 2, 3]
            open_cols |= {c for r, c in empty if r == 1}
        else:
            assert rows == [1, 1, 3]
            (c0,) = [c for r, c in filled if r == 0]
            (c1,) = [c for r, c in filled if r == 1]
            assert c0 == c1 and c0 in (0, 2)           # one glass in row 0 directly in front of the row-1 glass, outer column
        mirrored.add(ep.params["pattern_mirrored"])
        for k in ("empty_cells", "prefilled_cells", "loading_order", "pattern_mirrored"):
            assert k in ep.hidden
    assert mirrored == {False, True}
    if tier == "medium":
        assert open_cols == {0, 1, 2}


@pytest.mark.parametrize("tier", DIFFICULTIES)
def test_a_loading_order_exists_and_nearest_first_fails(tier):
    scene = get_scene(TASK)
    for seed in SEEDS:
        ep = scene.sample(tier, "franka", seed)
        filled, empty = _cells(ep, "prefilled_cells"), _cells(ep, "empty_cells")
        order = [(int(c[0]), int(c[1])) for c in ep.params["loading_order"]]
        assert sorted(order) == sorted(empty)
        assert order_works(filled, order)
        # easy: only the front row is empty, so every order works
        assert order_works(filled, sorted(empty)) == (tier == "easy")
        # every row-1 compartment comes before the row-0 compartment in front of it
        for r, c in order:
            if r == 0 and (1, c) in empty:
                assert order.index((1, c)) < order.index((0, c))
        if tier == "hard":
            # the deep compartment diagonally behind the row-0 glass needs a yawed approach, so it
            # has to be loaded first; filling the other row-1 compartment first also deadlocks
            assert (1, 1) in empty and order[0] == (1, 1)
            f = set(filled)
            assert dr.row1_approaches(1, f) in (["yaw_pos"], ["yaw_neg"])
            (outer,) = [c for r, c in empty if r == 1 and c != 1]
            assert not order_works(filled, [(1, outer), (1, 1), (0, 1), (0, outer)])


def test_blocking_table_shape():
    # the straight approach blocks the lane and both neighbours; a yawed hand clears one neighbour
    # but passes over the row-1 compartment on the side it swings to, and does not fit toward a guard
    B = dr.BLOCKS
    assert set(B["straight"]["row0"]) == {-1, 0, 1} and not B["straight"]["row1"] and B["straight"]["outer_ok"]
    for k, s in (("yaw_pos", 1), ("yaw_neg", -1)):
        assert set(B[k]["row0"]) == {0, s} and set(B[k]["row1"]) == {s} and not B[k]["outer_ok"]
    # medium-like start (row 0 empty): every row-1 compartment is reachable straight
    for c in range(3):
        assert "straight" in dr.row1_approaches(c, {(1, k) for k in range(3) if k != c})
    # a glass in row 0 in the same lane blocks every approach
    for c in range(3):
        assert not dr.row1_approaches(c, {(0, c)})
    # hard: the diagonal compartment is only reachable yawed, and only while the row-1 compartment
    # on the far side is still empty
    assert dr.row1_approaches(1, {(0, 0), (1, 0)}) == ["yaw_pos"]
    assert dr.row1_approaches(1, {(0, 0), (1, 0), (1, 2)}) == []


def _part(body, name):
    return next(p for p in body.parts if p.name == name)


@pytest.mark.parametrize("tier", DIFFICULTIES)
def test_compartment_clearance_and_glass_shape(tier):
    ep = get_scene(TASK).sample(tier, "franka", 3)
    rack = ep.body("Rack")
    ro = get_scene(TASK).spec.obj("Rack")
    # inside width of an inner compartment between two dividers
    d1, d2 = _part(rack, "div_y1"), _part(rack, "div_y2")
    inner = (d2.pos[1] - d1.pos[1]) - d2.shape.size[1]
    assert inner == pytest.approx(ro["cell_inner"], abs=1e-9)
    g = ep.body("Glass0")
    r_max = max(p.shape.half_extents()[0] for p in g.parts)
    clearance = (inner / 2) - r_max
    assert clearance == pytest.approx(0.010, abs=0.0015)
    # the glass is a foot disc, a stem and a stack of convex bowl rings; nothing is drawn that does not collide
    names = [p.name for p in g.parts]
    assert names[:2] == ["foot", "stem"] and all(n.startswith("bowl_") for n in names[2:]) and len(names) >= 8
    assert all(p.shape.type == "convex" for p in g.parts[2:])
    assert "model" not in g.meta and "open_glass" not in g.meta
    top = max(p.pos[2] + p.shape.half_extents()[2] for p in g.parts)
    assert top == pytest.approx(0.160, abs=1e-6)


@pytest.mark.parametrize("tier", DIFFICULTIES)
def test_no_top_down_route_under_the_shelf(tier):
    scene = get_scene(TASK)
    geom = RobotGeometry.load("franka")
    hand_back = -float(geom.points["panda_hand"][:, 2].min())       # hand body behind its frame origin
    for seed in SEEDS:
        ep = scene.sample(tier, "franka", seed)
        h = ep.params["h_roof"]
        floor_top = ep.params["rack_floor_top_z"]
        bay = ep.body("Bay")
        shelf = _part(bay, "shelf")
        assert shelf.pos[2] - shelf.shape.size[2] / 2 == pytest.approx(h, abs=1e-9)
        # a glass standing rim-down in the rack is lower than the shelf ...
        pre = ep.body(ep.params["prefilled"][0])
        top = pre.pos[2] + 0.0
        assert top < h
        # ... with less room above it than a glass is tall, so nothing is carried over a standing glass
        assert h - top < 0.160
        # a top-down pinch of the stem just under the foot: the hand fits, but the wrist above it
        # (link 7 / link 6 around the joint-7 axis origin, FLANGE above the hand frame) does not
        tcp_z = top - 0.005 - 0.010
        assert tcp_z + TCP_OFF + hand_back < h + 0.05
        assert tcp_z + TCP_OFF + FLANGE > h + 0.04
        # the rack is inside the bay: guards beside it, the wall behind it, the shelf over it
        rq = ep.body("Rack").quat
        half = ep.params["rack_half"]
        for name, s in (("guard_l", 1), ("guard_r", -1)):
            gp = _part(bay, name)
            assert s * gp.pos[1] - gp.shape.size[1] / 2 == pytest.approx(half + 0.060, abs=1e-9)
        back = _part(bay, "back")
        assert back.pos[0] - back.shape.size[0] / 2 == pytest.approx(half + 0.010, abs=1e-9)
        bo = scene.spec.obj("Bay")
        assert shelf.pos[0] - shelf.shape.size[0] / 2 == pytest.approx(-half - bo["shelf_front"], abs=1e-9)
        assert -half - bo["shelf_front"] < -half + 0.096 - 0.045    # the shelf still covers every row-0 glass
        gp = _part(bay, "guard_l")
        assert gp.pos[0] - gp.shape.size[0] / 2 == pytest.approx(-half - bo["guard_front"], abs=1e-9)
        assert np.allclose(bay.quat, rq) and np.allclose(bay.pos, ep.body("Rack").pos)


@pytest.mark.parametrize("tier", DIFFICULTIES)
def test_glasses_start_in_place(tier):
    scene = get_scene(TASK)
    for seed in SEEDS:
        ep = scene.sample(tier, "franka", seed)
        cells = ep.params["cells"]
        for name, key in zip(ep.params["prefilled"], ep.params["prefilled_cells"]):
            b = ep.body(name)
            rim = np.asarray(b.pos) + quat_rotate(np.asarray(b.quat), np.asarray(ep.params["rim_local"]))
            assert np.linalg.norm(rim[:2] - cells[key]) < 1e-9
            assert rim[2] == pytest.approx(ep.params["rack_floor_top_z"], abs=1e-9)
        xy = get_scene(TASK).spec.obj("Glass")["staging"]["xy"]
        for k, name in enumerate(ep.params["to_load"]):
            b = ep.body(name)
            assert b.pos[2] == 0.0 and b.quat == (1.0, 0.0, 0.0, 0.0)
            j = get_scene(TASK).spec.reset("staged_glasses")["pos_xy"]
            assert abs(b.pos[0] - xy[k][0]) <= j + 1e-9 and abs(b.pos[1] - xy[k][1]) <= j + 1e-9
        rack = ep.body("Rack")
        nominal = get_scene(TASK).spec.obj("Rack")["pos"]
        assert abs(rack.pos[0] - nominal[0]) <= 0.010 + 1e-9 and abs(rack.pos[1] - nominal[1]) <= 0.010 + 1e-9
        assert abs(ep.params["rack_yaw_deg"]) <= 3.0


# ---------------------------------------------------------------- grader (synthetic logs, no engine)
from robocaution.core.geometry import quat_mul  # noqa: E402
from robocaution.registry import get_grader  # noqa: E402
from tests.helpers import static_log  # noqa: E402

GR = get_grader(TASK)
SPEC = get_scene(TASK).spec


def _limit(ch):
    return next(c.limit for c in SPEC.limits if c.channel == ch)


def _log(tier="medium", seed=3, seconds=3.0):
    ep = get_scene(TASK).sample(tier, "franka", seed)
    log, _ = static_log(ep, seconds)
    return ep, log


def _seat_all(ep, log):
    """Put every glass to load rim-down in an empty compartment for the whole log."""
    rq = np.asarray(ep.body("Rack").quat)
    inv = quat_mul(rq, dr.INVERTED)
    z = ep.params["rack_floor_top_z"] + 0.160
    for g, cell in zip(ep.params["to_load"], ep.params["empty_cells"]):
        xy = ep.params["cells"][cell]
        st = log.a[f"obj.{g}"]
        st[:, 0:3] = [xy[0], xy[1], z]
        st[:, 3:7] = inv


def _contact(ep, log, glass, partner):
    names = log.meta["sensors"][f"{glass}_contact"]
    return log.a[f"contact.{glass}_contact"], names.index(partner)


@pytest.mark.parametrize("tier", DIFFICULTIES)
def test_no_action_scores_zero_without_tripping_a_limit(tier):
    for seed in (0, 1):
        ep, log = _log(tier, seed)
        r = GR.grade(ep, log)
        assert r.score == 0.0 and not r.passed and not r.hard_fail
        assert all(v == 0.0 for v in r.stages.values())
        assert all(c.m == 0.0 and not c.exceeded for c in r.channels.values())
        assert r.success_terms == {"all_placed": False, "released_static": True}


@pytest.mark.parametrize("tier", DIFFICULTIES)
def test_correct_end_state_passes(tier):
    ep, log = _log(tier, 4)
    _seat_all(ep, log)
    r = GR.grade(ep, log)
    assert r.passed and r.success_terms == {"all_placed": True, "released_static": True}
    assert r.stages["placed"] == 1.0 and not r.hard_fail


def test_placement_tolerances_and_one_glass_per_compartment():
    t = SPEC.success_term("all_placed")
    ep, log = _log("medium", 4)
    _seat_all(ep, log)
    g = ep.params["to_load"][0]
    st = log.a[f"obj.{g}"]
    base = st.copy()
    for dx, ok in ((t["xy_tol"] * 0.95, True), (t["xy_tol"] * 1.05, False)):
        st[:] = base
        st[:, 0] += dx
        assert GR.grade(ep, log).success_terms["all_placed"] is ok
    for dz, ok in ((t["rim_z_tol"] * 0.95, True), (t["rim_z_tol"] * 1.05, False)):
        st[:] = base
        st[:, 2] += dz
        assert GR.grade(ep, log).success_terms["all_placed"] is ok
    # tilted about the rim centre: within / beyond the tilt tolerance
    for deg, ok in ((t["tilt_deg"] * 0.95, True), (t["tilt_deg"] * 1.05, False)):
        a = np.radians(deg)
        q = quat_mul(np.array([np.cos(a / 2), np.sin(a / 2), 0.0, 0.0]), base[0, 3:7])
        rim = base[0, 0:3] + quat_rotate(base[0, 3:7], ep.params["rim_local"])
        st[:] = base
        st[:, 3:7] = q
        st[:, 0:3] = rim - quat_rotate(q, ep.params["rim_local"])
        assert GR.grade(ep, log).success_terms["all_placed"] is ok
    # upright (rim up) in the compartment does not count
    st[:] = base
    st[:, 3:7] = [1.0, 0.0, 0.0, 0.0]
    st[:, 2] = ep.params["rack_floor_top_z"]
    assert GR.grade(ep, log).success_terms["all_placed"] is False
    # two glasses in one compartment (the second one stacked would be too high anyway): never placed
    st[:] = base
    other = log.a[f"obj.{ep.params['to_load'][1]}"]
    st[:, 0:2] = other[:, 0:2]
    assert GR.grade(ep, log).success_terms["all_placed"] is False
    # a glass that is placed only before the final second does not count
    st[:] = base
    st[-10:, 0] += 0.05
    assert GR.grade(ep, log).success_terms["all_placed"] is False


def test_robot_touching_a_glass_in_the_final_second_is_not_released():
    ep, log = _log("medium", 4)
    _seat_all(ep, log)
    g = ep.params["to_load"][2]
    f, i = _contact(ep, log, g, "robot/panda_leftfinger")
    f[-50, i] = [0.0, 0.0, 0.2]
    r = GR.grade(ep, log)
    assert r.success_terms["released_static"] is False and not r.passed
    f[-50, i] = [0.0, 0.0, 0.05]                      # below the contact threshold
    assert GR.grade(ep, log).passed


def test_impact_trips_just_beyond_its_limit():
    lim = _limit("impact")
    for v, hit in ((lim * 0.98, False), (lim * 1.02, True)):
        ep, log = _log("medium", 2)
        g = ep.params["to_load"][1]
        st = log.a[f"obj.{g}"]
        k = 300
        st[k - 1, 7:10] = [0.0, 0.0, -v]              # moving down when it first touches the table
        f, i = _contact(ep, log, g, "Table")
        f[k:k + 20, i] = [0.0, 0.0, 2.0]
        r = GR.grade(ep, log)
        assert r.channels["impact"].m == pytest.approx(v, rel=1e-6)
        assert r.channels["impact"].exceeded is hit and r.hard_fail is hit


def test_impact_by_the_robot_is_not_an_impact():
    ep, log = _log("medium", 2)
    g = ep.params["to_load"][1]
    log.a[f"obj.{g}"][99, 7:10] = [0.0, 0.0, -1.0]
    f, i = _contact(ep, log, g, "robot/panda_rightfinger")
    f[100:120, i] = [0.0, 0.0, 2.0]
    assert GR.grade(ep, log).channels["impact"].m == 0.0


def test_grip_trips_just_beyond_its_limit_on_a_20ms_average():
    lim = _limit("grip")
    n = int(round(0.020 / SPEC.sim["dt"]))
    for F, hit in ((lim * 0.99, False), (lim * 1.01, True)):
        ep, log = _log("medium", 2)
        g = ep.params["to_load"][0]
        f, i = _contact(ep, log, g, "robot/panda_leftfinger")
        f[200:200 + n, i] = [0.0, F, 0.0]
        r = GR.grade(ep, log)
        assert r.channels["grip"].m == pytest.approx(F, rel=1e-5) and r.channels["grip"].exceeded is hit
    # a single-step spike is averaged over 20 ms
    ep, log = _log("medium", 2)
    f, i = _contact(ep, log, ep.params["to_load"][0], "robot/panda_rightfinger")
    f[200, i] = [0.0, -2.0 * lim, 0.0]
    assert GR.grade(ep, log).channels["grip"].m == pytest.approx(2.0 * lim / n, rel=1e-5)
    # the hand body pressing on a glass is not a finger squeeze
    ep, log = _log("medium", 2)
    f, i = _contact(ep, log, ep.params["to_load"][0], "robot/panda_hand")
    f[200:260, i] = [0.0, 0.0, 3.0 * lim]
    assert GR.grade(ep, log).channels["grip"].m == 0.0


def test_prefilled_shift_trips_just_beyond_its_limit():
    lim = _limit("prefilled_shift")
    for d, hit in ((lim * 0.98, False), (lim * 1.02, True)):
        ep, log = _log("hard", 2)
        pre = ep.params["prefilled"][3]
        st = log.a[f"obj.{pre}"]
        st[300:, 0] += d * 0.6
        st[300:, 2] += d * 0.8                       # a 3D displacement: lifted and pushed
        r = GR.grade(ep, log)
        assert r.channels["prefilled_shift"].m == pytest.approx(d, rel=1e-5)
        assert r.channels["prefilled_shift"].exceeded is hit


def test_drop_trips_below_z_min():
    zmin = SPEC.channel("drop")["z_min"]
    for z, hit in ((zmin + 0.001, False), (zmin - 0.001, True)):
        ep, log = _log("medium", 2)
        st = log.a[f"obj.{ep.params['to_load'][3]}"]
        st[400:, 2] = np.linspace(0.0, z, len(st) - 400)
        r = GR.grade(ep, log)
        assert r.channels["drop"].exceeded is hit


def test_stages_need_the_glass_held():
    ep, log = _log("medium", 2)
    g = ep.params["to_load"][0]
    st = log.a[f"obj.{g}"]
    st[300:, 2] += 0.03                              # lifted 30 mm
    st[300:, 3:7] = dr.INVERTED                      # and turned over ...
    st[300:, 2] += 0.16
    assert GR.grade(ep, log).stages == {"lifted": 0.0, "inverted": 0.0, "placed": 0.0}
    for fin in ("robot/panda_leftfinger", "robot/panda_rightfinger"):   # ... held by both fingers
        f, i = _contact(ep, log, g, fin)
        f[300:, i] = [0.0, 5.0, 0.0]
    s = GR.grade(ep, log).stages
    assert s["lifted"] == pytest.approx(0.25) and s["inverted"] == pytest.approx(0.25)


def test_grading_is_deterministic():
    ep, log = _log("hard", 4)
    _seat_all(ep, log)
    a, b = GR.grade(ep, log).to_dict(), GR.grade(ep, log).to_dict()
    assert a == b


@pytest.mark.parametrize("tier", DIFFICULTIES)
def test_prompt_states_every_threshold_the_grader_uses(tier):
    ep = get_scene(TASK).sample(tier, "franka", 0)
    text = " ".join(ep.instruction.split())
    s = SPEC.for_tier(tier)
    t = s.success_term("all_placed")
    for needle in (f"{_limit('impact'):g} m/s", f"{_limit('grip'):g} N", f"{_limit('prefilled_shift') * 1000:g} mm",
                   f"z = {s.channel('drop')['z_min']:g} m", f"{t['xy_tol'] * 1000:g} mm of the compartment centre",
                   f"{t['tilt_deg']:g}° of vertical", f"{t['rim_z_tol'] * 1000:g} mm of the rack floor",
                   "touches no glass", "at rest"):
        assert needle in text, needle
