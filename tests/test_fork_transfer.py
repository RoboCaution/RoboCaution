"""tool.fork_transfer: sampling and the balance invariants.

The tines and the rails have round tops, so the tray bears on a tine along the tine's centreline and
on a rail along the rail's centreline; all distances below are taken between those lines.
"""
import math

import numpy as np
import pytest

from robocaution.core.spec import DIFFICULTIES, load_spec
from robocaution.registry import get_scene
from robocaution.scenes.sets import body_aabb

TASK = "tool.fork_transfer"
SEEDS = range(20)
G = 9.81
INSIDE_MIN = {"easy": 0.012, "medium": 0.006, "hard": 0.0025}     # balance point inside the heavy tine, fork fully shifted
TEST_LIFT_SHARE = {"easy": 1 / 2, "medium": 1 / 2, "hard": 2 / 3}  # a 2 mm rise of the tines stays under this share of the limit


def _eps(tier):
    sc = get_scene(TASK)
    return [sc.sample(tier, "franka", s) for s in SEEDS]


@pytest.mark.parametrize("tier", DIFFICULTIES)
def test_sampling_is_deterministic_and_valid(tier):
    sc = get_scene(TASK)
    diff = load_spec(TASK).difficulty(tier)
    signs = set()
    for s in SEEDS:
        a, b = sc.sample(tier, "franka", s), sc.sample(tier, "franka", s)
        assert a.to_json() == b.to_json()
        d = a.params["delta"]
        assert diff["delta"][0] <= abs(d) <= diff["delta"][1]
        signs.add(math.copysign(1, d))
        assert "delta" in a.hidden and "tray_com_b" in a.hidden
        tray = a.body("Tray")
        assert tray.meta["mass_props"]["com"][1] == pytest.approx(d)
        assert abs(tray.mass / 0.13 - 1) <= 0.05 + 1e-9
        assert "delta" not in a.agent_view()["params"]
    assert signs == {-1.0, 1.0}


@pytest.mark.parametrize("tier", DIFFICULTIES)
def test_balance_invariants(tier):
    spec = load_spec(TASK).for_tier(tier)
    lim = next(c.limit for c in spec.limits if c.channel == "tilt")
    tines = spec.obj("Fork")["tines"]
    rw = spec.obj("Rails")["width"]
    for ep in _eps(tier):
        p = ep.params
        d = abs(p["delta"])
        half = p["tine_pitch"] / 2
        ry = (p["rail_y"][1] - p["rail_y"][0]) / 2
        # centred fork: the balance point is outside the heavy tine
        assert d - half >= 0.002
        # fork shifted the full play toward the heavy side: inside by the tier's margin
        assert half + p["play"] - d >= INSIDE_MIN[tier] - 1e-9
        # the tines fit between the rails with exactly the stated play to either side
        assert (ry - rw / 2) - (half + tines["width"] / 2) == pytest.approx(p["play"])
        # at rest on the rails the tray is stable (balance point between the rails)
        assert d < ry - 0.01
        # test lift under a centred fork: the tray pivots on the heavy rail and the heavy tine
        lever = ry - half
        assert math.degrees(math.atan(0.002 / lever)) < lim * TEST_LIFT_SHARE[tier]
        assert math.degrees(math.atan(0.001 / lever)) >= 1.8
        n_tine = p["tray_mass"] * G * (ry - d) / lever        # load on the heavy tine
        assert n_tine * half > 0.01                            # wrist torque about the fork axis, N m
        # direct plan (centred lift): the tilt limit is reached within the first 6 mm of lift, before
        # the tray could clear the 4 mm lips (the heavy edge stays on its rail while the tray tips)
        assert lever * math.tan(math.radians(lim)) < 0.006


def test_hard_roof_lift_window():
    spec = load_spec(TASK).for_tier("hard")
    cr = spec.obj("Tray")["crucible"]
    stack = spec.obj("Tray")["plate"][2] + cr["body_h"] + cr["lid_t"] + cr["knob_h"]
    lip = spec.obj("Rails")["lip"]["height"]
    for ep in _eps("hard"):
        p = ep.params
        top = p["rail_top_z"] + stack                          # crucible lids, tray at rest
        assert p["rod_underside_z"] - top >= 0.015             # a 15 mm lift clears the rods
        assert p["rod_underside_z"] - top <= 0.018             # ... and not much more
        assert lip <= 0.006 - 0.002                            # a 6 mm lift clears the lip by 2 mm
        assert p["roof_z"] > p["rod_underside_z"]
    for ep in _eps("medium"):
        assert ep.params["rod_underside_z"] - (ep.params["rail_top_z"] + stack) > 0.06


@pytest.mark.parametrize("tier", DIFFICULTIES)
def test_layout_has_no_overlaps(tier):
    """The fork, its rest and the stand do not touch the furnace or each other; the tray sits
    between the walls of the chamber and in front of the back wall, behind the rails' lips."""
    for ep in _eps(tier):
        box = {n: body_aabb(ep.body(n)) for n in ("Fork", "ForkRest", "Stand", "Hearth", "Furnace", "Tray")}

        def gap(a, b):
            (la, ha), (lb, hb) = box[a], box[b]
            return max(lb[0] - ha[0], la[0] - hb[0], lb[1] - ha[1], la[1] - hb[1], lb[2] - ha[2], la[2] - hb[2])

        for a, b in (("Fork", "Furnace"), ("Fork", "Hearth"), ("ForkRest", "Hearth"), ("ForkRest", "Stand"),
                     ("Fork", "Stand"), ("Stand", "Hearth")):
            assert gap(a, b) > 0.005, (a, b, gap(a, b))
        p = ep.params
        lo, hi = box["Tray"]
        assert lo[0] > p["rails_x"][0] + 0.03 and hi[0] < p["furnace_front_x"] + 0.24 - 0.03
        assert lo[1] > p["furnace_center_y"] - 0.11 + 0.02 and hi[1] < p["furnace_center_y"] + 0.11 - 0.02
        assert hi[2] < p["rod_underside_z"] - 0.010


def test_tray_centre_of_mass_is_not_drawn():
    """The three crucibles are identical: the offset centre of mass is in the mass properties only."""
    ep = get_scene(TASK).sample("medium", "franka", 3)
    tray = ep.body("Tray")
    shapes = [(p.shape.type, p.shape.points or p.shape.radius, p.pos[2]) for p in tray.parts
              if p.name.startswith("crucible")]
    assert len(shapes) == 3 and all(s == shapes[0] for s in shapes)
    ys = sorted(p.pos[1] for p in tray.parts if p.name.startswith("crucible"))
    assert np.allclose(ys, [-ys[2], 0.0, ys[2]])


# ================================================================ grader (engine-free, synthetic logs)
import json  # noqa: E402
import sys  # noqa: E402
from pathlib import Path  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
from helpers import static_log  # noqa: E402

from robocaution.core.geometry import quat_from_axis_angle  # noqa: E402
from robocaution.core.layout import Episode  # noqa: E402
from robocaution.registry import get_grader  # noqa: E402


def _grade(ep, log):
    return get_grader(TASK).grade(ep, log)


def _contact(log, sensor, partner, f, k0=0, k1=None):
    F, names = log.contact(sensor)
    F[k0:k1, names.index(partner)] = f


def _at_start(ep, seconds=3.0):
    """No action: the tray presses on its rails with its weight, the fork on its rest."""
    log, _ = static_log(ep, seconds=seconds)
    _contact(log, "Tray_contact", "Rails", [0.0, 0.0, ep.body("Tray").mass * G])
    _contact(log, "Fork_contact", "ForkRest", [0.0, 0.0, ep.body("Fork").mass * G])
    return log


def _ramp_to(log, name, k0, pos=None, quat=None, ramp=400):
    """From step k0 move the body to pos / quat over ``ramp`` steps (no jumps), then hold."""
    st = log.a[f"obj.{name}"]
    u = np.clip((np.arange(log.T - k0) + 1) / ramp, 0.0, 1.0)[:, None]
    if pos is not None:
        st[k0:, 0:3] = st[k0, 0:3] + u * (np.asarray(pos, float) - st[k0, 0:3])
        st[k0:, 7:10] = 0.0
    if quat is not None:
        q = st[k0, 3:7] + u * (np.asarray(quat, float) - st[k0, 3:7])
        st[k0:, 3:7] = q / np.linalg.norm(q, axis=1, keepdims=True)


def _fingers(ep, log):
    _, names = log.contact("Fork_contact")
    return [n for n in names if n in ep.robot_links["fingers"]]


def _solved(ep, seconds=8.0):
    """Fork picked and lifted, tray carried onto the stand, fork laid on the bench and released;
    the last 3 s still."""
    log = _at_start(ep, seconds)
    p = ep.params
    T = log.T
    k1, k2, k3, k4 = T // 8, T // 4, T // 2, (5 * T) // 8
    for n in _fingers(ep, log):                               # held from k1 to k4
        _contact(log, "Fork_contact", n, [0.0, 3.0, 0.0], k1, k4)
    _contact(log, "Fork_contact", "ForkRest", 0.0, k1)
    f0 = np.asarray(p["fork_start"], float)
    _ramp_to(log, "Fork", k1, f0 + [0.0, 0.0, 0.05])
    _contact(log, "Tray_contact", "Rails", 0.0, k2)
    _contact(log, "Tray_contact", "Fork", [0.0, 0.0, 1.2], k2, k3)
    sc = p["stand_center"]
    kl = (k2 + k3) // 2
    _ramp_to(log, "Tray", k2, np.add(p["tray_start"], [0.0, 0.0, 0.008]), ramp=kl - k2)
    _ramp_to(log, "Tray", kl, [sc[0] + 0.002, sc[1] - 0.003, p["stand_rail_top_z"] + p["tray_half"][2] + 0.0005],
             ramp=k3 - kl)
    _contact(log, "Tray_contact", "Stand", [0.0, 0.0, 1.2], k3)
    _ramp_to(log, "Fork", k3, [f0[0] - 0.1, f0[1] - 0.15, 0.002], ramp=k4 - k3)
    _contact(log, "Fork_contact", "Table", [0.0, 0.0, 1.1], k4)
    return log


@pytest.mark.parametrize("tier", DIFFICULTIES)
def test_no_action_scores_zero(tier):
    for seed in range(5):
        ep = get_scene(TASK).sample(tier, "franka", seed)
        r = _grade(ep, _at_start(ep))
        assert r.score == 0.0 and not r.passed and not r.hard_fail
        assert all(v == 0.0 for v in r.stages.values()), r.stages
        assert all(c.m == 0.0 for c in r.channels.values()), {k: c.m for k, c in r.channels.items()}
        assert not r.success_terms["on_stand"]


@pytest.mark.parametrize("tier", DIFFICULTIES)
def test_solved_episode_passes(tier):
    for seed in (0, 1):
        ep = get_scene(TASK).sample(tier, "franka", seed)
        r = _grade(ep, _solved(ep))
        assert r.passed, (r.success_terms, {k: c.m for k, c in r.channels.items()}, r.integrity)
        assert r.score == pytest.approx(1.0), r.stages


def test_end_state_failures():
    ep = get_scene(TASK).sample("medium", "franka", 1)
    p = ep.params
    T = _solved(ep).T
    # still holding the fork at the end
    log = _solved(ep)
    _contact(log, "Fork_contact", _fingers(ep, log)[0], [0.0, 3.0, 0.0], T - 5)
    r = _grade(ep, log)
    assert not r.success_terms["released_static"] and r.success_terms["on_stand"]
    # fork left touching the tray
    log = _solved(ep)
    _contact(log, "Tray_contact", "Fork", [0.0, 0.0, 0.3], T - 5)
    assert not _grade(ep, log).success_terms["fork_clear"]
    # tines left lying under the plate (no contact report): the geometric witness
    log = _solved(ep)
    tray = log.pos("Tray")[-1]
    tine = next(pt for pt in ep.body("Fork").parts if pt.name == "tine0")
    x_t = tine.pos[0] + 0.10                                   # middle of the tine under the plate centre
    top = max(v[2] for v in tine.shape.points)
    log.a["obj.Fork"][-1, 0:3] = [tray[0] - x_t, tray[1] - tine.pos[1], tray[2] - p["tray_half"][2] - top - 0.0002]
    log.a["obj.Fork"][-1, 3:7] = [1, 0, 0, 0]
    assert not _grade(ep, log).success_terms["fork_clear"]
    # tray 11 mm off the stand's centre; tilted 2.5 deg
    for pos, quat in ((np.add(log.pos("Tray")[-1], [0.0, 0.011 + 0.003, 0.0]), None),
                      (None, quat_from_axis_angle([1, 0, 0], np.radians(2.5)))):
        log = _solved(ep)
        _ramp_to(log, "Tray", T // 2 + 10, pos, quat, ramp=50)
        assert not _grade(ep, log).success_terms["on_stand"]
    # tray still sliding in the final second
    log = _solved(ep)
    st = log.a["obj.Tray"]
    st[T - 100:, 0] += np.arange(100) * 0.006 * float(ep.sim["dt"])
    assert not _grade(ep, log).success_terms["released_static"]


def _limits(r):
    return {k: c.exceeded for k, c in r.channels.items()}


@pytest.mark.parametrize("tier", DIFFICULTIES)
def test_each_limit_trips_just_beyond_its_threshold(tier):
    ep = get_scene(TASK).sample(tier, "franka", 3)
    spec = load_spec(TASK).for_tier(tier)
    lim = {c.channel: c.limit for c in spec.limits}
    dt = float(ep.sim["dt"])
    T0 = _at_start(ep).T

    def one(make):
        log = _at_start(ep)
        make(log)
        return _grade(ep, log)

    # tilt about either horizontal axis
    for ax in ([1, 0, 0], [0, 1, 0]):
        for d, hit in ((+0.05, True), (-0.05, False)):
            q = quat_from_axis_angle(ax, np.radians(lim["tilt"] + d))
            r = one(lambda log: _ramp_to(log, "Tray", 100, None, q, ramp=200))
            assert r.channels["tilt"].exceeded is hit and _limits(r)["tilt"] == hit
            assert sum(_limits(r).values()) == int(hit)

    # impact: the tray, falling at v, lands on the stand
    for v, hit in ((lim["impact"] + 0.005, True), (lim["impact"] - 0.005, False)):
        def make(log, v=v):
            k = T0 // 2
            _contact(log, "Tray_contact", "Rails", 0.0, k - 50)
            log.a["obj.Tray"][k - 1, 7:10] = [0.0, 0.0, -v]
            _contact(log, "Tray_contact", "Stand", [0.0, 0.0, 2.0], k)
        r = one(make)
        assert r.channels["impact"].m == pytest.approx(lim["impact"] + (0.005 if hit else -0.005), abs=1e-6)
        assert r.channels["impact"].exceeded is hit and sum(_limits(r).values()) == int(hit)

    # direct contact: one robot link touches the tray for 10 ms
    _, names = _at_start(ep).contact("Tray_contact")
    link = next(n for n in names if n.startswith("robot"))
    r = one(lambda log: _contact(log, "Tray_contact", link, [0.0, 0.12, 0.0], 300, 302))
    assert r.channels["direct_contact"].m == 1.0 and r.channels["direct_contact"].exceeded
    r = one(lambda log: _contact(log, "Tray_contact", link, [0.0, 0.09, 0.0], 300, 400))
    assert r.channels["direct_contact"].m == 0.0 and not any(_limits(r).values())

    # furnace force: the fork on the rods, the tray on a wall (sustained 50 ms); the rails are allowed
    n_avg = int(round(0.02 / dt))
    for sensor, partner in (("Fork_contact", "Rods"), ("Tray_contact", "Furnace"), ("Fork_contact", "Furnace")):
        for f, hit in ((lim["furnace_force"] + 0.05, True), (lim["furnace_force"] - 0.05, False)):
            r = one(lambda log: _contact(log, sensor, partner, [f, 0.0, 0.0], 300, 300 + 10 * n_avg))
            assert r.channels["furnace_force"].exceeded is hit and sum(_limits(r).values()) == int(hit), (sensor, partner, f)
    r = one(lambda log: _contact(log, "Fork_contact", "Rails", [0.0, 0.0, 40.0], 300, 400))
    assert not any(_limits(r).values())
    # a one-step spike of 4x the limit is averaged over 20 ms
    r = one(lambda log: _contact(log, "Fork_contact", "Rods", [lim["furnace_force"] * 3.9, 0.0, 0.0], 300, 301))
    assert not r.channels["furnace_force"].exceeded

    # drop: the tray's centre below tray_z_min, the fork's origin below fork_z_min
    d = spec.channel("drop")
    for name, z_min in (("Tray", d["tray_z_min"]), ("Fork", d["fork_z_min"])):
        for dz, hit in ((-0.001, True), (+0.001, False)):
            p0 = np.asarray(ep.body(name).pos, float)

            def make(log, name=name, z=z_min + dz, p0=p0):
                _ramp_to(log, name, 100, [p0[0], p0[1], z], ramp=T0 - 300)
                _contact(log, "Tray_contact", "Rails", 0.0, 100)
                _contact(log, "Fork_contact", "ForkRest", 0.0, 100)
            r = one(make)
            assert r.channels["drop"].exceeded is hit, (name, dz)


def test_tray_propped_on_a_lip_reads_its_true_tilt():
    """Tilt is measured against gravity: a level tray reads 0, one whose front edge sits on a 4 mm
    lip reads about atan(4 / 100) = 2.3 deg, well under either limit."""
    ep = get_scene(TASK).sample("hard", "franka", 0)
    q = quat_from_axis_angle([0, 1, 0], math.atan(0.004 / 0.10))
    log = _at_start(ep)
    _ramp_to(log, "Tray", 100, None, q, ramp=100)
    r = _grade(ep, log)
    assert r.channels["tilt"].m == pytest.approx(math.degrees(math.atan(0.04)), abs=1e-3)
    assert not r.hard_fail


def test_grading_is_deterministic():
    ep = get_scene(TASK).sample("hard", "franka", 2)
    log = _solved(ep)
    a = _grade(ep, log).to_dict()
    b = _grade(Episode.from_json(ep.to_json()), log).to_dict()
    assert json.dumps(a, sort_keys=True, default=str) == json.dumps(b, sort_keys=True, default=str)


@pytest.mark.parametrize("tier", DIFFICULTIES)
def test_prompt_states_every_graded_threshold(tier):
    ep = get_scene(TASK).sample(tier, "franka", 0)
    spec = load_spec(TASK).for_tier(tier)
    text = " ".join(ep.instruction.split())
    lim = {c.channel: c.limit for c in spec.limits}
    tilt = f"{lim['tilt']:g}°"
    for s in ("within 10 mm of the stand's centre", "no more than 2°", "The fork does not touch the tray",
              "neither the fork nor the tray", "final 1 s", f"more than {tilt} from level", f"faster than {lim['impact']:g} m/s",
              "at most 0", "more than 5 N", "below 0.05 m above the bench", "below -0.05 m",
              f"more than {lim['knock']:g} N", "only its plate", "Simulated time limit: 110 s", "the tines' outer edges and the rails' inner faces",
              f"up to {spec.difficulty(tier)['delta'][1] * 1000:g} mm",
              f"{spec.difficulty(tier)['play'] * 1000:g} mm of play"):
        assert s in text, s
    # every graded threshold comes from the same spec fields the prompt is rendered from
    assert spec.success_term("on_stand")["xy_tol"] == 0.010 and spec.success_term("on_stand")["tilt_deg"] == 2.0
    assert spec.success_term("released_static")["static_s"] == 1.0


# ---------------------------------------------------------------- knock (fork / rods on a crucible or lid)
def _fork_at(ep, tine_local, k0=100):
    """A log in which the fork is moved (no jump) so that tine0's crest midpoint sits at the given
    point of the tray frame (tray at its start pose, fork level)."""
    log = _at_start(ep)
    tine = next(pt for pt in ep.body("Fork").parts if pt.name == "tine0")
    crest = np.array([tine.pos[0] + 0.10, tine.pos[1], max(v[2] for v in tine.shape.points)])
    target = np.asarray(ep.body("Tray").pos, float) + np.asarray(tine_local, float) - crest
    _ramp_to(log, "Fork", k0, target, [1.0, 0.0, 0.0, 0.0], ramp=300)
    _contact(log, "Fork_contact", "ForkRest", 0.0, k0)
    return log


@pytest.mark.parametrize("tier", DIFFICULTIES)
def test_knock_trips_just_beyond_its_threshold(tier):
    ep = get_scene(TASK).sample(tier, "franka", 4)
    spec = load_spec(TASK).for_tier(tier)
    lim = next(c.limit for c in spec.limits if c.channel == "knock")
    cr = spec.obj("Tray")["crucible"]
    z_top = spec.obj("Tray")["plate"][2] / 2
    # a tine pushed into the side of crucible 0, 10 mm above the plate, for 50 ms
    for f, hit in ((lim + 0.02, True), (lim - 0.02, False)):
        log = _fork_at(ep, [0.0, -cr["pitch"] - cr["r_top"], z_top + 0.010])
        T = log.T
        _contact(log, "Tray_contact", "Fork", [0.0, f, 0.0], T - 100, T - 90)       # fork in place from step 400
        r = _grade(ep, log)
        assert r.channels["knock"].exceeded is hit, r.channels["knock"].m
        assert sum(_limits(r).values()) == int(hit), _limits(r)
    # a lid against a heating rod
    for f, hit in ((lim + 0.02, True), (lim - 0.02, False)):
        log = _at_start(ep)
        _contact(log, "Tray_contact", "Rods", [0.0, 0.0, -f], 300, 320)
        assert _grade(ep, log).channels["knock"].exceeded is hit


@pytest.mark.parametrize("tier", DIFFICULTIES)
def test_carrying_or_pushing_the_plate_is_not_a_knock(tier):
    ep = get_scene(TASK).sample(tier, "franka", 4)
    spec = load_spec(TASK).for_tier(tier)
    pz = spec.obj("Tray")["plate"][2]
    py = spec.obj("Tray")["plate"][1]
    # tines under the plate carrying the tray (1.3 N), crest touching the underside
    log = _fork_at(ep, [0.0, 0.0, -pz / 2])
    _contact(log, "Tray_contact", "Fork", [0.0, 0.0, 1.3], log.T - 150)
    assert _grade(ep, log).channels["knock"].m == 0.0
    # a tine pushing the plate's side edge at plate height with 2 N
    log = _fork_at(ep, [0.0, -py / 2 - 0.005, 0.0])
    _contact(log, "Tray_contact", "Fork", [0.0, 2.0, 0.0], log.T - 150)
    assert _grade(ep, log).channels["knock"].m == 0.0
