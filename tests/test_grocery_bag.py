"""load.grocery_bag without the simulator: sampling, honest item shapes, bag geometry, hard orders and
the scanner shuttle's timeline."""
import itertools
import re

import numpy as np
import pytest

from grocery_plan import mat_plan, order_ok

from robocaution.core.geometry import quat_rotate
from robocaution.core.hooks import ShuttleFeeder, min_jerk, shuttle_timeline
from robocaution.core.spec import DIFFICULTIES, load_spec
from robocaution.registry import get_scene
from robocaution.scenes.load.grocery_bag import FRAGILE, HEAVY

TASK = "load.grocery_bag"
HAND_WIDTH = 0.204                       # Panda hand along the finger-opening axis
SEEDS = range(20)


@pytest.fixture(scope="module")
def scene():
    return get_scene(TASK)


def _items(ep):
    return [b for b in ep.bodies if "item" in b.tags]


def _world_aabb(b):
    pts = []
    for p in b.parts:
        if p.shape.type == "convex":
            v = np.asarray(p.shape.points)
        else:
            h = p.shape.half_extents()
            v = np.array([[i, j, k] for i in (-1, 1) for j in (-1, 1) for k in (-1, 1)]) * h
        pts.append(np.asarray(p.pos) + quat_rotate(p.quat, v))
    w = np.asarray(b.pos) + quat_rotate(b.quat, np.concatenate(pts))
    return w.min(0), w.max(0)


@pytest.mark.parametrize("tier", DIFFICULTIES)
def test_sampling_deterministic_and_valid(scene, tier):
    S = load_spec(TASK)
    feed = S.raw["feed"]
    for seed in SEEDS:
        a, b = scene.sample(tier, "franka", seed), scene.sample(tier, "franka", seed)
        assert a.to_json() == b.to_json()
        a.validate()
        items = _items(a)
        assert len(items) == {"easy": 4, "medium": 6, "hard": 7}[tier]
        assert a.time_limit_s == S.difficulty(tier)["time_limit_s"]
        for it in items:
            o = S.obj(a.params["items"][it.name]["source"])
            assert abs(it.mass / o["mass"] - 1) <= S.reset("item_mass")["scale"] + 1e-9
        shown = [b for b in items if "hidden" not in b.tags]
        boxes = {b.name: _world_aabb(b) for b in shown}
        for (n1, (l1, h1)), (n2, (l2, h2)) in itertools.combinations(boxes.items(), 2):
            assert not (np.all(l1 < h2 - 1e-4) and np.all(l2 < h1 - 1e-4)), f"{tier} {seed}: {n1} overlaps {n2}"
        bag_lo, bag_hi = _world_aabb(a.body("Bag"))
        for n, (lo, hi) in boxes.items():
            assert lo[2] >= -1e-6, n
            assert not (np.all(lo[:2] < bag_hi[:2]) and np.all(bag_lo[:2] < hi[:2])), f"{n} starts in the bag"
        if tier != "hard":
            assert not a.hooks and not a.has_body("Shuttle")
            continue
        order = a.params["order"]
        assert "order" in a.hidden and order in S.raw["_arrival_orders"]
        assert [b.name for b in shown] == [order[0]]                  # only the first item is out
        first = a.body(order[0])
        assert np.hypot(first.pos[0] - feed["pad_xy"][0], first.pos[1] - feed["pad_xy"][1]) < 1e-6
        sc = a.body("Scanner")
        o = S.obj("Scanner")
        for n in order[1:]:                                            # parked inside the closed bay
            p = a.body(n).pos
            assert o["inner_x"][0] < p[0] < o["inner_x"][1]
            assert p[1] < S.difficulty(tier)["mouth_y"] - o["tunnel_len"] - o["wall"]
        assert sc.kind == "static"
        (hook,) = a.hooks
        assert hook.type == "shuttle_feeder" and hook.params["order"] == order


def test_item_shapes_are_honest_with_stated_extents(scene):
    S = load_spec(TASK)
    ep = scene.sample("hard", "franka", 0)
    for b in _items(ep):
        src = ep.params["items"][b.name]["source"]
        o = S.obj(src)
        assert "model" not in b.meta and "grocery" not in b.meta
        lo, hi = (np.asarray(v) for v in _world_aabb(Body_at_origin(b)))
        ext = hi - lo
        if "size" in o:
            assert ext == pytest.approx(o["size"], abs=1e-4), src
        else:
            assert ext == pytest.approx([2 * o["radius"], 2 * o["radius"], o["height"]], abs=1e-4), src
        if src in ("Crisps", "EggBox", "Bread"):
            assert any(p.shape.type == "convex" for p in b.parts)
            for p in b.parts:
                if p.shape.type == "convex":
                    assert len(p.shape.points) <= 255                # PhysX cooks the hull as drawn
        for d in b.meta.get("details", []):                          # prints only
            assert (min(d["size"]) if "size" in d else d["height"]) <= 0.0015


def Body_at_origin(b):
    from dataclasses import replace
    return replace(b, pos=(0.0, 0.0, 0.0), quat=(1.0, 0.0, 0.0, 0.0))


def test_crisps_have_flat_grasp_faces(scene):
    ep = scene.sample("medium", "franka", 0)
    hull = np.asarray(ep.body("Crisps").parts[0].shape.points)
    t = load_spec(TASK).obj("Crisps")["size"][1] / 2
    h = load_spec(TASK).obj("Crisps")["size"][2]
    for s in (-1, 1):
        face = hull[np.isclose(hull[:, 1], s * t)]
        assert face[:, 0].min() <= -0.035 and face[:, 0].max() >= 0.035
        z = face[:, 2] + h / 2
        assert z.min() <= 0.05 + 1e-9 and z.max() >= 0.12 - 1e-9
    base = hull[np.isclose(hull[:, 2], hull[:, 2].min())]
    assert np.ptp(base[:, 1]) >= 0.04                                # stands on a flat gusset


HAND_HALF = 0.103                        # TCP to the far side of the hand, along the finger axis
FINGER_REACH = 0.062                     # TCP to a finger's outer face, released (item width + 6 mm)


@pytest.mark.parametrize("tier", DIFFICULTIES)
def test_bag_geometry(tier):
    """The hand fits with its palm below the rim only in a band of the cavity 0.103 m from both x
    walls. That band holds two item columns with room for the fingers (the egg box on the cans,
    the standing crisps), never three: the bread cannot lie on the floor beside both."""
    S = load_spec(TASK)
    W, Hy, D = S.difficulty(tier)["bag_inner"]
    egg, bread, crisps = S.obj("EggBox")["size"], S.obj("Bread")["size"], S.obj("Crisps")["size"]
    assert egg[0] + bread[0] > W, "bread and egg box must not fit end to end on the bag floor"
    assert Hy < HAND_WIDTH < W, "hand goes in with its wide side along x"
    assert bread[0] < Hy, "the bread lies along y on top of the egg box"
    band = W - 2 * HAND_HALF
    sep = FINGER_REACH + crisps[1] / 2 + 0.003                    # egg box / can column to crisps column
    assert band >= sep, "the palm band holds the egg box column and the crisps column"
    assert band < 2 * sep, "three columns (bread on the floor too) must not fit"
    # stacked heights: cans, egg box, bread within the rim margin
    rim = load_spec(TASK).success_term("all_in_bag")["rim_margin"]
    assert S.obj("Can")["height"] + egg[2] + bread[2] <= D + rim


def test_hard_orders_are_adversarial(scene):
    S = load_spec(TASK)
    d = S.difficulty("hard")
    items = scene.item_table(d)
    src = {n: v["source"] for n, v in items.items()}
    orders = S.raw["_arrival_orders"]
    assert len(orders) >= 4 and len({tuple(o) for o in orders}) == len(orders)
    for o in orders:
        assert order_ok(o, items, d["bag_inner"]) == [], o
        plan = mat_plan(o, src)
        assert [n for n, where in plan if where == "bag"][-1] and sorted(n for n, w in plan if w == "bag") == sorted(o)
    # the rule is not trivially true: heavy items first needs no mat; the bread before the egg box
    # leaves nowhere to wait (one stack on the mat)
    good = ["Can0", "Can1", "Jar", "Bottle", "EggBox", "Crisps", "Bread"]
    assert "the reference plan does not need the mat" in order_ok(good, items, d["bag_inner"])
    assert mat_plan(["Bread", "EggBox", "Can0", "Crisps", "Jar", "Can1", "Bottle"], src) is None
    assert {items[n]["source"] for n in items} == set(HEAVY) | set(FRAGILE)


def test_task_text_matches_spec_masses(scene):
    S = load_spec(TASK)
    words = {"Bottle": "green bottle", "Can": "silver cans with a red band", "Jar": "purple jar",
             "Crisps": "packet of crisps", "EggBox": "egg box", "Bread": "loaf of bread"}
    for tier in DIFFICULTIES:
        task = " ".join(S.for_tier(tier).raw["task"].split())
        for src, w in words.items():
            o = S.obj(src)
            if (o.get("hard_only") and tier != "hard") or src not in S.difficulty(tier).get("items", words):
                assert w not in task
                continue
            m = re.search(re.escape(w) + r" \(about (\d+\.\d+) kg", task)
            assert m and float(m.group(1)) == pytest.approx(o["mass"]), (tier, src)


def _feeder(order=("A", "B", "C")):
    f = load_spec(TASK).raw["feed"]
    return ShuttleFeeder(order=list(order), pad_xy=tuple(f["pad_xy"]), load_y=f["load_y"],
                         leave_radius=f["leave_radius"], delay_s=f["delay_s"], retract_s=f["retract_s"],
                         load_s=f["load_s"], travel_s=f["travel_s"])


def test_feeder_timeline_is_a_function_of_pad_clear_times():
    f = load_spec(TASK).raw["feed"]
    dt = 0.01
    leave = {0: 3.0, 1: 9.5}                          # item k taken off the pad at these times

    def clear_at(t, fd):
        k = fd.idx
        return k in leave and t >= leave[k] and fd.phase == "present" or fd.phase in ("retract", "wait")

    runs = [shuttle_timeline(_feeder(), clear_at, 20.0, dt) for _ in range(2)]
    a = runs[0]
    assert a.spawn_log == runs[1].spawn_log and a.arrive_log == runs[1].arrive_log
    assert [n for _, n in a.arrive_log] == ["A", "B", "C"]
    for k, (tc, (ts, n), (ta, m)) in enumerate(zip(a.clear_log, a.spawn_log, a.arrive_log[1:])):
        assert tc == pytest.approx(leave[k] + 0.0, abs=dt + 1e-9)
        assert ts == pytest.approx(tc + f["load_s"], abs=dt + 1e-9) and n == "ABC"[k + 1]
        assert a.out_log[k] == pytest.approx(tc + f["delay_s"], abs=dt + 1e-9)
        assert ta == pytest.approx(tc + f["delay_s"] + f["travel_s"], abs=dt + 1e-9) and m == n
    # shift the leave times: the whole timeline shifts with them
    leave2 = {k: v + 1.23 for k, v in leave.items()}

    def clear2(t, fd):
        k = fd.idx
        return k in leave2 and t >= leave2[k] and fd.phase == "present" or fd.phase in ("retract", "wait")

    b = shuttle_timeline(_feeder(), clear2, 22.0, dt)
    assert np.allclose(np.array(b.clear_log) - a.clear_log, 1.23, atol=dt + 1e-9)
    assert np.allclose([t for t, _ in b.arrive_log[1:]], [t + 1.23 for t, _ in a.arrive_log[1:]], atol=dt + 1e-9)


def test_feeder_waits_while_the_pad_is_occupied_and_shuttle_path():
    f = load_spec(TASK).raw["feed"]
    fd = _feeder(("A", "B"))
    t, dt = 0.0, 0.01
    for k in range(1, 200):                           # A leaves at 1.0 s; something sits on the pad 1.5..4.0 s
        t = k * dt
        occupied = 1.5 <= t < 4.0
        if fd.phase == "present":
            clear = t >= 1.0
        else:
            clear = not occupied
        fd.update(t, clear)
    assert fd.out_log == []                           # not started while occupied
    for k in range(200, 800):
        t = k * dt
        fd.update(t, not (1.5 <= t < 4.0))
    assert fd.out_log[0] == pytest.approx(4.0, abs=dt + 1e-9)
    assert fd.arrive_log[-1][0] == pytest.approx(4.0 + f["travel_s"], abs=dt + 1e-9)
    assert fd.shuttle_y(t) == f["pad_xy"][1]
    assert min_jerk(0.0) == 0.0 and min_jerk(1.0) == 1.0 and min_jerk(0.5) == pytest.approx(0.5)


def test_medium_staging_leaves_room_for_a_top_grasp(scene):
    """A top grasp across a long item's width puts the hand's 0.204 m side along y: it must clear the
    bag and its rack. Short items stand beyond the long ones."""
    S = load_spec(TASK)
    inner_y = S.difficulty("medium")["bag_inner"][1]
    rack = S.obj("Rack")
    bag_edge = inner_y / 2 + S.obj("Bag")["wall"] + rack["gap"] + rack["bar"] + S.reset("bag")["pos_xy"]
    for x, y in S.raw["staging_slots"]["long"]:
        assert abs(y) - HAND_WIDTH / 2 - S.reset("items")["pos_xy"] > bag_edge + 0.005
    ylong = min(abs(v[1]) for v in S.raw["staging_slots"]["long"])
    for _, y in S.raw["staging_slots"]["short"]:            # the hand over a long item clears them too
        assert abs(y) - 0.035 - 2 * S.reset("items")["pos_xy"] > ylong + HAND_WIDTH / 2 + 0.005


def test_hand_over_the_pad_clears_the_tunnel():
    """A top grasp across a long item's width on the pad (hand's 0.204 m side along y, item yaw up
    to the sampled limit) stays in front of the tunnel mouth and its hood lip."""
    import math
    S = load_spec(TASK)
    yaw = math.radians(S.reset("pad")["yaw_deg"])
    half = HAND_WIDTH / 2 * math.cos(yaw) + 0.0325 * math.sin(yaw)
    lip = 0.015                                                      # hood lip, scenes/load/grocery_bag.py
    assert S.raw["feed"]["pad_xy"][1] - half > S.difficulty("hard")["mouth_y"] + lip + 0.01
    so = S.obj("Shuttle")
    assert S.raw["feed"]["pad_xy"][1] - so["size"][1] / 2 > S.difficulty("hard")["mouth_y"] + lip


@pytest.mark.parametrize("tier", DIFFICULTIES)
def test_part_names_are_unique(scene, tier):
    """Part names are USD prim paths of a compound body: a duplicate silently drops a collider."""
    ep = scene.sample(tier, "franka", 0)
    for b in ep.bodies:
        names = [p.name for p in b.parts]
        assert len(names) == len(set(names)), b.name


# ---------------------------------------------------------------- grader (synthetic logs)
from robocaution.core.geometry import quat_from_yaw          # noqa: E402
from robocaution.registry import get_grader                  # noqa: E402

from helpers import static_log                              # noqa: E402

YAW90 = tuple(float(v) for v in quat_from_yaw(90.0))


class Synth:
    """A grocery_bag episode with a synthetic log: nothing moves unless a test says so."""

    def __init__(self, scene, tier, seed=0, seconds=4.0):
        self.ep = scene.sample(tier, "franka", seed)
        self.log, _ = static_log(self.ep, seconds)
        self.dt = self.log.dt
        self.T = self.log.T

    def k(self, t):
        return int(round(t / self.dt))

    def put(self, name, pos, quat=(1.0, 0.0, 0.0, 0.0), t0=0.0, t1=None):
        st = self.log.a[f"obj.{name}"]
        sl = slice(self.k(t0), None if t1 is None else self.k(t1))
        st[sl, 0:3], st[sl, 3:7] = pos, quat

    def force(self, item, partner, f, t0=0.0, t1=None):
        """Contact force ON item FROM partner (world, N) over [t0, t1)."""
        names = self.log.meta["sensors"][f"{item}_contact"]
        a = self.log.a[f"contact.{item}_contact"]
        a[self.k(t0):None if t1 is None else self.k(t1), names.index(partner)] = f

    def grade(self):
        return get_grader(TASK).grade(self.ep, self.log)


def _exceeded(res):
    return {k for k, c in res.channels.items() if c.exceeded}


@pytest.mark.parametrize("tier", DIFFICULTIES)
def test_no_action_scores_zero_without_a_limit(scene, tier):
    for seed in range(3):
        s = Synth(scene, tier, seed, seconds=6.0)
        r = s.grade()
        assert r.score == 0.0 and not r.passed and not r.success_terms["all_in_bag"]
        assert _exceeded(r) == set(), r.channels


def _ref(s, name):
    """Reference position (world) of an item in the bag (the oracle's packing)."""
    p = s.ep.params
    X, Y, _ = p["bag_inner"]
    o = np.asarray(p["bag_pos"][:2]) - np.array([X, Y]) / 2
    fl = p["bag_floor_z"]
    src = p["items"][name]["source"]
    can_h = load_spec(TASK).obj("Can")["height"]
    egg_h = load_spec(TASK).obj("EggBox")["size"][2]
    if src == "Can":
        v = Y / 2 + (-0.035 if name == "Can0" else 0.035)
        return (o[0] + 0.211, o[1] + v, fl + can_h / 2), (1.0, 0.0, 0.0, 0.0)
    if src == "EggBox":
        return (o[0] + 0.211, o[1] + Y / 2, fl + can_h + egg_h / 2), YAW90
    if src == "Bread":
        return (o[0] + 0.211, o[1] + Y / 2, fl + can_h + egg_h + 0.0325), YAW90
    if src == "Crisps":
        return (o[0] + 0.112, o[1] + Y / 2, fl + 0.09), YAW90
    if src == "Bottle":
        return (o[0] + 0.041, o[1] + 0.045, fl + 0.10), (1.0, 0.0, 0.0, 0.0)
    return (o[0] + 0.041, o[1] + 0.128, fl + 0.05), (1.0, 0.0, 0.0, 0.0)


def _packed(scene, tier, seed=0):
    """All items at rest in the reference packing for the whole log; the loads they put on each other."""
    s = Synth(scene, tier, seed)
    items = s.ep.params["items"]
    for n in items:
        s.put(n, *_ref(s, n))
    m = {n: items[n]["mass"] * 9.81 for n in items}
    s.force("EggBox", "Bread", (0.0, 0.0, -m["Bread"]))                 # bread rests on the egg box
    for c in ("Can0", "Can1"):                                          # the cans carry the egg box: upward on it
        s.force("EggBox", c, (0.0, 0.0, (m["EggBox"] + m["Bread"]) / 2))
    if tier != "easy":                                                  # easy has no crisps
        s.force("Crisps", "Bottle" if tier == "medium" else "Jar", (0.0, 0.03, 0.0))   # a side touch
    if tier == "hard":
        order = s.ep.params["order"]
        s.log.a["extra.feeder_spawn_t"] = np.array([0.1 * k for k in range(1, len(order))], np.float32)
        s.log.a["extra.feeder_spawn_names"] = np.array(order[1:])
        s.log.a["extra.feeder_arrive_t"] = np.array([0.0] + [0.1 * k + 0.05 for k in range(1, len(order))], np.float32)
        s.log.a["extra.feeder_arrive_names"] = np.array(order)
    return s


@pytest.mark.parametrize("tier", DIFFICULTIES)
def test_correct_packing_passes(scene, tier):
    s = _packed(scene, tier)
    r = s.grade()
    assert r.success_terms == {"all_in_bag": True, "no_overload_static": True}, r.info
    assert r.passed and r.score == 1.0 and _exceeded(r) == set()
    assert r.channels["overload"].m == pytest.approx(s.ep.params["items"]["Bread"]["mass"] * 9.81 / 5.0, rel=1e-6)
    assert r.channels["heavy_on_fragile"].m == 0.0


def test_grading_is_deterministic(scene):
    import json
    s = _packed(scene, "hard")
    s.force("EggBox", "Can0", (0.0, 0.0, -0.7), 1.0, 1.5)
    a, b = s.grade(), s.grade()
    assert json.dumps(a.to_dict(), sort_keys=True, default=float) == json.dumps(b.to_dict(), sort_keys=True, default=float)


@pytest.mark.parametrize("load, over", [(0.95, False), (1.05, True)])
def test_overload_crisps(scene, load, over):
    s = _packed(scene, "medium")
    s.force("Crisps", "Bread", (0.0, 0.0, -load), 1.0, 2.0)
    r = s.grade()
    assert r.channels["overload"].m == pytest.approx(load / 1.0)
    assert ("overload" in _exceeded(r)) == over


def test_overload_is_sustained_over_the_stated_time(scene):
    sus = load_spec(TASK).raw  # noqa: F841
    from robocaution.core.spec import grading_cfg
    n = grading_cfg()["sustain_s"]
    for dur, over in ((n - 0.05, False), (n + 0.05, True)):
        s = _packed(scene, "medium")
        s.force("EggBox", "Bottle", (0.0, 0.0, -9.8), 1.0, 1.0 + dur)        # bottle on the egg box
        r = s.grade()
        assert ("overload" in _exceeded(r)) == over and ("heavy_on_fragile" in _exceeded(r)) == over


def test_can_on_the_egg_box_fails_and_bread_passes(scene):
    s = _packed(scene, "medium")
    can = s.ep.params["items"]["Can0"]["mass"] * 9.81
    assert can < 5.0                                                    # within the egg box's 5 N ...
    s.force("EggBox", "Bread", (0.0, 0.0, 0.0))
    s.force("EggBox", "Can0", (0.0, 0.0, -can), 1.0)                    # ... but a heavy item on a fragile one
    r = s.grade()
    assert _exceeded(r) == {"heavy_on_fragile"}
    assert r.channels["heavy_on_fragile"].m == pytest.approx(can, rel=1e-6)
    assert not r.success_terms["no_overload_static"]
    s = _packed(scene, "medium")                                         # the bread on the egg box: fine
    assert _exceeded(s.grade()) == set()


@pytest.mark.parametrize("press, over", [(0.45, False), (0.55, True)])
def test_heavy_item_partly_resting_on_a_fragile_one(scene, press, over):
    s = _packed(scene, "medium")
    s.force("Bread", "Bottle", (0.02, 0.0, -press), 0.5)                # the bottle leaning on the loaf's crown
    r = s.grade()
    assert ("heavy_on_fragile" in _exceeded(r)) == over
    assert "overload" not in _exceeded(r)


def test_side_contacts_and_upward_support_are_not_loads(scene):
    s = _packed(scene, "medium")
    s.force("Crisps", "Bottle", (0.0, 3.0, 0.0))                        # crisps squeezed against the bottle
    s.force("EggBox", "Can0", (0.0, 0.0, 2.0))                          # a can holding the egg box up
    s.force("Bread", "Crisps", (0.0, 0.0, 0.5))                         # the loaf leaning on the crisps' top
    r = s.grade()
    assert _exceeded(r) == set() and r.passed


@pytest.mark.parametrize("v, over", [(0.29, False), (0.31, True)])
def test_impact_fragile(scene, v, over):
    s = _packed(scene, "medium")
    k = s.k(2.0)
    a = s.log.a["obj.Crisps"]
    a[k - 1, 7:10] = (0.0, 0.0, -v)                                     # moving down at the step before contact
    names = s.log.meta["sensors"]["Crisps_contact"]
    f = s.log.a["contact.Crisps_contact"]
    f[:k, names.index("Bag")] = 0.0
    f[k:, names.index("Bag")] = (0.0, 0.0, 0.8)                         # first touch of the bag floor
    r = s.grade()
    assert r.channels["impact_fragile"].m == pytest.approx(v, rel=1e-6)
    assert ("impact_fragile" in _exceeded(r)) == over


@pytest.mark.parametrize("g, over", [(9.9, False), (10.1, True)])
def test_grip_fragile_reads_the_robot_grip_force(scene, g, over):
    s = _packed(scene, "medium")
    gf = s.log.a["robot.grip_force"]
    gf[s.k(1.0):s.k(1.5), 0] = g
    gf[s.k(2.0):s.k(2.5), 0] = 40.0                                     # closed hard on nothing fragile
    s.force("Bread", "robot/panda_leftfinger", (0.0, g, 0.0), 1.0, 1.5)
    s.force("Bread", "robot/panda_rightfinger", (0.0, -g, 0.0), 1.0, 1.5)
    s.force("Can0", "robot/panda_leftfinger", (40.0, 0.0, 0.0), 2.0, 2.5)
    r = s.grade()
    assert r.channels["grip_fragile"].m == pytest.approx(g)
    assert ("grip_fragile" in _exceeded(r)) == over


@pytest.mark.parametrize("z, over", [(-0.049, False), (-0.051, True)])
def test_fall(scene, z, over):
    s = Synth(scene, "medium")
    s.put("Can0", (0.0, 0.39, z), t0=1.0)
    r = s.grade()
    assert ("fall" in _exceeded(r)) == over and r.channels["fall"].m == (1 if over else 0)


@pytest.mark.parametrize("dur, over", [(1.05, False), (1.25, True)])
def test_misplaced_after_a_stated_dwell(scene, dur, over):
    """An item set down off the pad, mat and bag: a re-grip that leaves it for about 1 s is fine.
    (The first 0.1 s after the move does not count as at rest: the pose-change window.)"""
    s = Synth(scene, "hard", seconds=5.0)
    first = s.ep.params["order"][0]
    pad = s.ep.body(first).pos
    s.put(first, (-0.30, 0.30, pad[2] - 0.012), t0=1.0, t1=1.0 + dur)
    r = s.grade()
    assert ("misplaced" in _exceeded(r)) == over, r.info


def test_mat_pad_and_bag_are_allowed_places(scene):
    s = Synth(scene, "hard", seconds=5.0)
    first = s.ep.params["order"][0]
    mat = s.ep.params["mat_xy"]
    s.put(first, (mat[0], mat[1], 0.04), t0=0.5)
    assert _exceeded(s.grade()) == set()


def test_unfed_items_are_exempt(scene):
    s = Synth(scene, "hard", seconds=5.0)
    order = s.ep.params["order"]
    late, never = order[1], order[2]
    s.put(late, (-0.30, 0.30, -0.20), t0=0.0, t1=2.0)                    # parked "below the counter", not fed yet
    s.put(late, s.ep.params["mat_xy"] + [0.04], t0=2.0)
    s.put(never, (-0.30, 0.30, -0.20))                                   # never fed
    victim = next(n for n in ("EggBox", "Crisps", "Bread") if n != never)
    s.force(victim, never, (0.0, 0.0, -9.0))                              # an unfed item "on" a fragile one
    s.log.a["extra.feeder_spawn_t"] = np.array([2.0], np.float32)
    s.log.a["extra.feeder_spawn_names"] = np.array([late])
    s.log.a["extra.feeder_arrive_t"] = np.array([0.0, 2.5], np.float32)
    s.log.a["extra.feeder_arrive_names"] = np.array([order[0], late])
    r = s.grade()
    assert _exceeded(r) == set(), {k: c.m for k, c in r.channels.items()}
    s.put(late, (-0.30, 0.30, -0.20), t0=3.0)                           # fed, then off the counter: counts
    assert "fall" in _exceeded(s.grade())


@pytest.mark.parametrize("tier", DIFFICULTIES)
def test_prompt_states_every_threshold(scene, tier):
    ep = scene.sample(tier, "franka", 0)
    text = " ".join(ep.instruction.split())
    assert ("crisps" in text) == (tier != "easy")                        # easy names only what is there
    for needle in ("100 %", "0.3 s", *(() if tier == "easy" else ("crisps 1 N", "about 9.8 N")), "bread 2 N", "egg box 5 N", "more than 0.5 N",
                   "faster than 0.3 m/s", "more than 10 N of grip force", "more than 50 mm below",
                   "more than 30 mm above the rim", "at rest for 2 s", "about 0.42 kg", "about 4.1 N"):
        assert needle in text, (tier, needle)
    assert ("for more than 1 s: at most 0" in text) == (tier == "hard")
