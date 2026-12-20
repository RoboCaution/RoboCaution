"""force.connector_insert: engine-free checks of the sampled layout."""
import numpy as np
import pytest

from helpers import static_log
from robocaution.core.geometry import (inverse_transform_points, quat_conj, quat_from_axis_angle, quat_from_yaw, quat_mul,
                                      quat_rotate, yaw_deg_of)
from robocaution.core.hooks import mating_force_curve
from robocaution.core.robot_geometry import RobotGeometry
from robocaution.core.spec import DIFFICULTIES, load_spec
from robocaution.registry import get_grader, get_scene

TASK = "force.connector_insert"
SEEDS = range(20)


@pytest.fixture(scope="module")
def episodes():
    sc = get_scene(TASK)
    return {(t, s): sc.sample(t, "franka", s) for t in DIFFICULTIES for s in SEEDS}


def _local(ep, body, pts):
    b = ep.body(body)
    return inverse_transform_points(np.atleast_2d(pts), b.pos, b.quat)


@pytest.mark.parametrize("tier", DIFFICULTIES)
def test_sampling_deterministic_and_valid(tier, episodes):
    sc = get_scene(TASK)
    for s in SEEDS:
        ep = episodes[(tier, s)]
        ep.validate()
        assert sc.sample(tier, "franka", s).to_json() == ep.to_json()
    assert episodes[(tier, 0)].to_json() != episodes[(tier, 1)].to_json()
    yaws = [episodes[(tier, s)].params["fixture_yaw_deg"] for s in SEEDS]
    lim = load_spec(TASK).difficulty(tier)["fixture_yaw_deg"]
    assert max(abs(y) for y in yaws) <= lim and max(abs(y) for y in yaws) >= 0.5 * lim


def test_finger_profile_matches_mesh():
    """The capacitor placement uses the Panda finger's thickness profile (outer face vs height above
    the tip) and the TCP-to-tip offset; both match the finger collision mesh."""
    co = load_spec(TASK).obj("Capacitor")
    p = RobotGeometry.load("franka").points["panda_leftfinger"]
    zt = p[:, 2].max()
    for h, t in co["finger_profile"]:
        assert p[p[:, 2] >= zt - h - 1e-6, 1].max() == pytest.approx(t, abs=3e-4)
    assert 0.0584 + zt - 0.1034 == pytest.approx(co["tcp_above_tip"], abs=2e-4)   # finger joint z, Panda TCP


@pytest.mark.parametrize("tier", DIFFICULTIES)
def test_finger_to_capacitor_gap_is_g_cap(tier, episodes):
    """Reference grasp (TCP 5 mm below the plug's top) on the seated plug, fingers closing across its
    14 mm width along the fixture's y: the finger's outer face, where it is thickest below the
    capacitor's top, passes each capacitor with gap g_cap. The finger's lower part has more room."""
    spec = load_spec(TASK)
    co, po, so = spec.obj("Capacitor"), spec.obj("Plug"), spec.obj("Socket")
    g = spec.difficulty(tier)["g_cap"]
    prof = np.asarray(co["finger_profile"])
    # heights above the board: seated plug top, fingertip, overlap with the capacitor
    tip = so["shroud_outer"][2] - 0.006 + po["size"][2] - co["ref_grasp_below_top"] - co["tcp_above_tip"]
    overlap = co["height"] - tip
    assert 0 < overlap < prof[-1, 0]
    assert tip > so["shroud_outer"][2]                         # the fingertips clear the socket shroud
    t_eff = max(np.interp(np.r_[prof[prof[:, 0] < overlap, 0], overlap], prof[:, 0], prof[:, 1]))
    finger_half_x = 0.0087                                      # fingertip half width along the plug (mesh)
    board_half = np.asarray(spec.obj("Board")["size"][:2]) / 2
    for s in SEEDS:
        ep = episodes[(tier, s)]
        assert ep.params["finger_t_beside_cap"] == pytest.approx(t_eff)
        sock = np.asarray(ep.params["socket_local"])
        for c in ep.params["capacitors"]:
            cl = _local(ep, "Board", ep.body(c).pos)[0] - sock
            outer = po["size"][1] / 2 + t_eff
            assert abs(cl[1]) - co["radius"] - outer == pytest.approx(g, abs=1e-9)
            assert abs(cl[0]) - co["radius"] < finger_half_x       # the finger passes it
            assert abs(cl[1]) - co["radius"] > so["shroud_outer"][1] / 2
            assert (np.abs(cl[:2] + sock[:2]) + co["radius"] < board_half).all()
        c0, c1 = (_local(ep, "Board", ep.body(c).pos)[0] - sock for c in ep.params["capacitors"])
        assert np.sign(c0[0]) == -np.sign(c1[0]) and np.sign(c0[1]) == -np.sign(c1[1])   # opposite ends


@pytest.mark.parametrize("tier", DIFFICULTIES)
def test_cable_length_and_course(tier, episodes):
    spec = load_spec(TASK)
    cab = spec.difficulty(tier)["cable"]
    cb = spec.obj("Cable")
    for s in SEEDS:
        ep = episodes[(tier, s)]
        ch = ep.chains[0]
        nodes = np.asarray(ch.nodes)
        assert ch.n_segments == cb["segments"] and ch.radius == cb["radius"]
        assert ch.top_attach == "CableBoot" and ch.bottom_attach is None
        L = float(np.linalg.norm(np.diff(nodes, axis=0), axis=1).sum())
        req = ep.params["cable"]["required"]
        # the chain's links add up to slack x the longest gland-to-plug-end distance of the carry
        assert L == pytest.approx(cab["slack"] * req, rel=1e-3) and L == pytest.approx(ep.params["cable"]["length"])
        # required covers the straight distance from the gland to the plug end at the nest
        anchor = np.asarray(ep.params["cable"]["anchor"])
        assert np.allclose(nodes[-1], anchor) and req >= np.linalg.norm(nodes[0] - anchor) - 1e-9
        # first node at the boot's outer end
        boot = _local(ep, "CableBoot", nodes[0])[0]
        assert boot == pytest.approx([spec.obj("CableBoot")["length"] / 2, 0, 0], abs=1e-9)
        # the cable lies on or above the bench and passes through neither nest nor fixture
        assert (nodes[:, 2] - cb["radius"] >= -1e-6).all()
        pts = np.concatenate([np.linspace(a, b, 12) for a, b in zip(nodes[:-1], nodes[1:])])
        for name in ("Nest", "Fixture", "Plug"):
            body = ep.body(name)
            for p in body.parts:
                if p.name.startswith("gland"):
                    continue
                loc = inverse_transform_points(_local(ep, name, pts), p.pos, p.quat)
                h = p.shape.half_extents() + cb["radius"] - 0.0002
                inside = (np.abs(loc) < h).all(axis=1)
                assert not inside.any(), f"{tier} seed {s}: cable runs through {name}/{p.name}"


@pytest.mark.parametrize("tier", DIFFICULTIES)
def test_lock_tab_between_the_grip(tier, episodes):
    spec = load_spec(TASK)
    po, lt = spec.obj("Plug"), spec.obj("LockTab")
    ph = po["size"][2] / 2
    for s in SEEDS:
        ep = episodes[(tier, s)]
        tab = ep.body("LockTab")
        c = _local(ep, "Plug", tab.pos)[0]
        rel_q = quat_mul(quat_conj(ep.body("Plug").quat), tab.quat)
        assert rel_q == pytest.approx([1, 0, 0, 0], abs=1e-9)
        hx, hy, hz = np.asarray(lt["size"]) / 2
        # inside the top face's pocket, clear of the long faces where the fingers grip
        px, py, depth = po["tab_pocket"]
        assert abs(c[0]) + hx < px / 2 and abs(c[1]) + hy < py / 2 < po["size"][1] / 2
        assert c[2] + hz == pytest.approx(ph + lt["proud"])
        assert c[2] - hz - lt["travel"] > ph - depth             # full travel stays above the pocket floor
        j = next(j for j in ep.joints if j.name == "lock_tab_slide")
        assert (j.type, j.body0, j.body1) == ("prismatic", "Plug", "LockTab")
        assert j.limits == (-lt["travel"], 0.0)
        # the boot sits on the +x end face, clear of the grip on the long faces
        boot = _local(ep, "Plug", ep.body("CableBoot").pos)[0]
        assert boot[0] > po["size"][0] / 2 and abs(boot[1]) < po["size"][1] / 2


@pytest.mark.parametrize("tier", DIFFICULTIES)
def test_resistance_curve_matches_tier(tier, episodes):
    spec = load_spec(TASK)
    d = spec.difficulty(tier)
    scale = spec.reset("F_seat")["scale"]
    seats = []
    for s in SEEDS:
        ep = episodes[(tier, s)]
        h = next(h for h in ep.hooks if h.type == "mating_force").params
        fs = h["F_seat"]
        seats.append(fs)
        assert fs == ep.params["F_seat"] and abs(fs / d["F_seat"] - 1) <= scale + 1e-12
        assert h["tilt_ref_deg"] == d["tilt_ref_deg"] and h["seat_s"] == pytest.approx(0.006)
        curve = h["curve"]
        assert mating_force_curve(0.0005, curve, fs) == 0.0
        assert mating_force_curve(0.0035, curve, fs) == pytest.approx(fs / 2)
        assert mating_force_curve(0.006, curve, fs) == pytest.approx(fs)
        xs = np.linspace(0, 0.0075, 301)                           # monotone: no negative stiffness
        assert (np.diff([mating_force_curve(x, curve, fs) for x in xs]) >= -1e-12).all()
        assert "F_seat" in ep.hidden and "board_stiffness" in ep.hidden
    assert np.std(seats) > 0
    # invariant: the board limit's force stays >= 8 N above F_seat x 1.1
    lim = next(e for e in spec.for_tier(tier).raw["limits"] if e["channel"] == "board_deflection")
    k = spec.obj("Board")["joint_to_fixture"]["stiffness"]
    assert lim["limit"] * k == pytest.approx(lim["force_ref"])
    assert lim["force_ref"] - 1.1 * d["F_seat"] >= 8.0


def test_seating_law_is_monotone_stable_and_never_pushes_in():
    """Way in: a monotone ramp to F_seat at 6 mm (x the jam factor, slope capped at k_max with
    k dt^2 / m_plug well under 4). Seated at the bottom of the socket: the resistance relaxes with
    time, a seated plug is only held against outward motion (never pushed in)."""
    from robocaution.core.hooks import MatingState, insertion_resistance, mating_step
    spec = load_spec(TASK)
    seat, m, dt = spec.raw["seat"], spec.obj("Plug")["mass"], spec.sim["dt"]
    assert seat["k_max"] * dt ** 2 / m < 3.0 and seat["damping"] * dt / m < 1.0 and seat["retain_damping"] * dt / m < 1.0
    assert spec.obj("Socket")["cavity"][2] == pytest.approx(seat["floor_s"]) and 0 <= seat["floor_s"] - seat["seat_s"] <= 0.0002
    ep = get_scene(TASK).sample("hard", "franka", 0)
    p = next(h for h in ep.hooks if h.type == "mating_force").params
    fs = p["F_seat"]
    xs = np.linspace(0, 0.00599, 600)
    for tilt in (0.0, 1.0, 3.0, 6.0):
        F = np.array([insertion_resistance(x, tilt, p, fs) for x in xs])
        assert (np.diff(F) >= -1e-9).all() and (np.diff(F) / (xs[1] - xs[0]) <= seat["k_max"] + 1e-6).all()
    assert insertion_resistance(0.005, p["tilt_ref_deg"], p, fs) == pytest.approx(2 * insertion_resistance(0.005, 0, p, fs))
    b = ep.body("Board")
    q = np.asarray(b.quat, float)
    rim = np.asarray(b.pos) + quat_rotate(q, p["socket_local"])

    def step(st, depth, t, v_out=0.0):
        return mating_step(st, rim + [0, 0, p["plug_half_h"] - depth], q, b.pos, q, p, fs, t, v_out)[2]
    st = MatingState()
    assert step(st, 0.003, 0.0, 0.01) == pytest.approx(insertion_resistance(0.003, 0, p, fs) - p["damping"] * 0.01)
    assert step(st, 0.00605, 1.0) > 0.9 * fs and st.seated        # seats at the resistance it reached
    assert 0.0 <= step(st, 0.00605, 1.0 + 5 * p["relax_s"]) < 0.01 * fs   # relaxed with time
    assert step(st, 0.00605, 2.0, -0.05) >= 0.0                   # moving in: never pulled in
    assert step(st, 0.00605, 2.0, 1.0) == pytest.approx(-p["retain"], abs=0.01 * fs)   # pulled: held, at most `retain`
    step(st, 0.0045, 2.1)
    assert not st.seated


def test_prompt_states_tier_numbers():
    sc = get_scene(TASK)
    for tier in DIFFICULTIES:
        d = load_spec(TASK).difficulty(tier)
        text = sc.describe(tier)
        assert f"about {d['F_seat']:g} N" in text and f"{d['tilt_ref_deg']:g}°" in text
        assert f"about {d['F_lock']:g} N" in text and "6 mm deep, at the bottom of the socket" in " ".join(text.split())


@pytest.mark.parametrize("tier", DIFFICULTIES)
def test_fixture_clear_of_board_and_reach(tier, episodes):
    """Posts and clamp pads leave the spring-mounted board free (posts below its 3 mm travel, pads
    above it); the clamps sit on the fixture's x ends, away from the nest; everything the robot
    must reach is within the Panda's reach."""
    spec = load_spec(TASK)
    bo, fo = spec.obj("Board"), spec.obj("Fixture")
    travel = -bo["joint_to_fixture"]["limits"][0]
    for s in SEEDS:
        ep = episodes[(tier, s)]
        fx = ep.body("Fixture")
        board = ep.body("Board")
        bh = bo["size"][2] / 2
        for p in fx.parts:
            c = _local(ep, "Board", ep.world_point("Fixture", p.pos))[0]
            h = p.shape.half_extents()
            inside_xy = (np.abs(c[:2]) < np.asarray(bo["size"][:2]) / 2 + 1e-9).all()
            if p.name.startswith("post"):
                assert c[2] + h[2] <= -bh - travel - 1e-4
            if p.name.startswith("clamp") and inside_xy:
                assert c[2] - h[2] >= bh + fo["clamps"]["pad_gap"] - 1e-6, p.name
            if p.name.startswith("clamp"):
                assert abs(c[0]) > 0.06                    # on the board's x ends
        nest = np.asarray(ep.body("Nest").pos)
        for p in fx.parts:
            if p.name.startswith("clamp"):
                w = ep.world_point("Fixture", p.pos)
                # open fingers reach 28 mm from the plug's centre; the hand body passes above the clamps
                assert np.hypot(*(w[:2] - nest[:2])) > 0.06, f"seed {s}: {p.name} near the nest"
        base = np.array([-0.45, 0.0, 0.333])
        for q in (ep.body("Plug").pos, ep.world_point("Board", ep.params["socket_local"])):
            assert np.linalg.norm(np.asarray(q) + [0, 0, 0.11] - base) < 0.80     # hand frame within reach
        assert board.kind == "rigid"


def test_collar_clears_the_socket_and_carries_the_fingertips():
    """The finger-stop collar stays above the socket rim at full depth (7 mm), and the reference
    grasp's fingertips rest on its top."""
    spec = load_spec(TASK)
    po, so, co = spec.obj("Plug"), spec.obj("Socket"), spec.obj("Capacitor")
    ep = get_scene(TASK).sample("medium", "franka", 0)
    plug = ep.body("Plug")
    collar = next(p for p in plug.parts if p.name == "collar")
    ph = po["size"][2] / 2
    bottom_above_plug_bottom = collar.pos[2] - collar.shape.size[2] / 2 + ph
    assert bottom_above_plug_bottom - so["cavity"][2] >= 0.001 - 1e-9        # >= 1 mm above the rim when bottomed
    top_below_plug_top = ph - (collar.pos[2] + collar.shape.size[2] / 2)
    assert top_below_plug_top == pytest.approx(co["ref_grasp_below_top"] + co["tcp_above_tip"])
    assert collar.shape.size[1] / 2 < po["size"][1] / 2 + co["finger_profile"][0][1]   # under the fingertips


# ------------------------------------------------------------------ laws (core/hooks.py), engine-free
def test_jam_law_doubles_at_tilt_ref():
    from robocaution.core.hooks import jam_factor
    for tier in DIFFICULTIES:
        d = load_spec(TASK).difficulty(tier)
        p = {"tilt_ref_deg": d["tilt_ref_deg"], "jam_s": load_spec(TASK).raw["mating_capture"]["jam_s"]}
        assert jam_factor(0.003, d["tilt_ref_deg"], p) == pytest.approx(2.0)
        assert jam_factor(0.003, 2 * d["tilt_ref_deg"], p) == pytest.approx(5.0)
        assert jam_factor(0.003, 0.0, p) == 1.0
        assert jam_factor(0.0005, 5.0, p) == 1.0 and jam_factor(0.0065, 5.0, p) == 1.0      # only 1-6 mm
        # invariant: at 2 x tilt_ref the plug cannot be seated below the board
        # limit's force (the slope cap k_max included)
        lim = next(e for e in load_spec(TASK).raw["limits"] if e["channel"] == "board_deflection")
        seat = load_spec(TASK).raw["seat"]
        f_jam = min(5.0 * d["F_seat"] * (1 - load_spec(TASK).reset("F_seat")["scale"]), seat["k_max"] * 0.005)
        assert f_jam > 1.1 * lim["force_ref"]


def test_lock_tab_law():
    from robocaution.core.hooks import LockTabState, lock_tab_force
    p = {"F_lock": 5.0, "set_travel": 0.0025, "hold_down": 1.0, "block": 20.0}
    st = LockTabState()
    assert lock_tab_force(st, False, 0.0, p) == 20.0                      # not seated: stop
    assert lock_tab_force(st, False, 0.003, p) == 20.0 and not st.set     # never set while not seated
    assert lock_tab_force(st, True, 0.001, p) == 5.0                      # seated: detent F_lock
    assert lock_tab_force(st, True, 0.0026, p) == -1.0 and st.set         # past 2.5 mm: set, held down
    assert lock_tab_force(st, False, 0.0026, p) == -1.0                   # stays set
    spec = load_spec(TASK)
    assert spec.obj("LockTab")["law"]["block"] > spec.channel("lock_force")["limit"]


# ------------------------------------------------------------------ grader on synthetic logs
def _set_body(log, name, pos, quat=None, sl=slice(None)):
    st = log.a[f"obj.{name}"]
    st[sl, 0:3] = pos
    if quat is not None:
        st[sl, 3:7] = quat


def _seated_end_state(ep, log, depth=0.0065, travel=0.003):
    """Plug seated in the socket at ``depth``, tab pushed in by ``travel``, from t = 0 on."""
    b = ep.body("Board")
    rim = np.asarray(b.pos) + quat_rotate(np.asarray(b.quat), ep.params["socket_local"])
    q = quat_from_yaw(float(yaw_deg_of(np.asarray(b.quat))))
    pp = rim + [0, 0, ep.params["plug_half_h"] - depth]
    _set_body(log, "Plug", pp, q)
    _set_body(log, "LockTab", pp + quat_rotate(q, np.asarray(ep.params["lock_tab"]["rest_local"]) - [0, 0, travel]), q)
    _set_body(log, "CableBoot", pp + quat_rotate(q, ep.params["boot"]["rest_local"]), q)


def _grade(ep, log, geom):
    return get_grader(TASK).grade(ep, log, geom)


@pytest.mark.parametrize("tier", DIFFICULTIES)
def test_no_action_full_length(tier):
    """No action for the whole 90 s: score 0, every stage 0, no limit exceeded, not passed; and the
    grader is fast enough to run repeatedly during a live episode."""
    import time
    ep = get_scene(TASK).sample(tier, "franka", 2)
    log, geom = static_log(ep, seconds=ep.time_limit_s)
    t0 = time.perf_counter()
    res = _grade(ep, log, geom)
    dt = time.perf_counter() - t0
    assert res.score == 0.0 and all(v == 0.0 for v in res.stages.values())
    assert not res.passed and not res.hard_fail and not any(res.success_terms.values())
    assert all(c.m < 1e-9 for c in res.channels.values())
    assert dt < 2.0, f"grade() took {dt:.2f} s on a {ep.time_limit_s:g} s log"


@pytest.mark.parametrize("tier", DIFFICULTIES)
def test_correct_end_state_passes(tier):
    ep = get_scene(TASK).sample(tier, "franka", 4)
    log, geom = static_log(ep, seconds=3.0)
    _seated_end_state(ep, log)
    res = _grade(ep, log, geom)
    assert res.success_terms == {"seated": True, "locked": True, "holds_released": True}
    assert res.passed and not res.hard_fail
    assert res.stages["seated"] == 1.0 and res.stages["locked"] == 1.0 and res.stages["engaged"] == 1.0
    # each term fails on its own
    for depth, travel, tilt, term in ((0.0055, 0.003, 0.0, "seated"), (0.0065, 0.0024, 0.0, "locked"),
                                      (0.0065, 0.003, 2.2, "seated")):
        log, geom = static_log(ep, seconds=3.0)
        _seated_end_state(ep, log, depth, travel)
        if tilt:
            q = quat_mul(log.a["obj.Plug"][0, 3:7], quat_from_axis_angle([0, 1, 0], np.radians(tilt)))
            log.a["obj.Plug"][:, 3:7] = q
        assert not _grade(ep, log, geom).success_terms[term], (depth, travel, tilt)
    # the plug standing beside the socket on the board (bottom > 6 mm below the rim) is not in it
    log, geom = static_log(ep, seconds=3.0)
    _seated_end_state(ep, log, depth=0.008)
    log.a["obj.Plug"][:, 0:3] += quat_rotate(np.asarray(ep.body("Board").quat), [0.0, 0.03, 0.0])
    assert not _grade(ep, log, geom).success_terms["seated"]
    # a finger still on the plug in the final second: not released
    log, geom = static_log(ep, seconds=3.0)
    _seated_end_state(ep, log)
    partners = log.meta["sensors"]["Plug_contact"]
    log.a["contact.Plug_contact"][-10:, partners.index("robot/panda_leftfinger")] = [0.0, 0.5, 0.0]
    assert not _grade(ep, log, geom).success_terms["holds_released"]


def _inject(ep, log, channel, value):
    """Make the channel's measure equal ``value`` over 0.4 s in the middle of the log."""
    T = log.T
    sl = slice(T // 2, T // 2 + int(0.4 / log.dt))
    if channel == "board_deflection":
        log.a["obj.Board"][sl, 2] -= value
    elif channel == "lateral_force":
        partners = log.meta["sensors"]["Plug_contact"]
        f = quat_rotate(np.asarray(ep.body("Board").quat), [value, 0.0, 3.0])     # + an axial part (ignored)
        log.a["contact.Plug_contact"][sl, partners.index("Board")] = f
    elif channel == "cap_contact":
        partners = log.meta["sensors"]["Capacitor1_contact"]
        log.a["contact.Capacitor1_contact"][sl, partners.index("robot/panda_rightfinger")] = [0.0, -value * 0.6, 0.0]
        log.a["contact.Capacitor1_contact"][sl, partners.index("Plug")] = [0.0, -value * 0.4, 0.0]
    elif channel == "lock_force":
        partners = log.meta["sensors"]["LockTab_contact"]
        log.a["contact.LockTab_contact"][sl, partners.index("robot/panda_leftfinger")] = [0.0, 0.0, -value / 2]
        log.a["contact.LockTab_contact"][sl, partners.index("robot/panda_rightfinger")] = [0.0, 0.0, -value / 2]
    elif channel == "cable_pull":
        q = log.a["obj.Plug"][0, 3:7]
        ext = value / ep.params["boot"]["stiffness"]
        log.a["obj.CableBoot"][sl, 0:3] += quat_rotate(q, [ext, 0.0, 0.0])


@pytest.mark.parametrize("tier", DIFFICULTIES)
@pytest.mark.parametrize("channel", ["board_deflection", "lateral_force", "cap_contact", "lock_force", "cable_pull"])
def test_each_limit_trips_just_beyond_its_threshold(tier, channel):
    ep = get_scene(TASK).sample(tier, "franka", 6)
    lim = load_spec(TASK).for_tier(tier).channel(channel)["limit"]
    for factor, exceeded in ((0.98, False), (1.02, True)):
        log, geom = static_log(ep, seconds=2.0)
        _inject(ep, log, channel, factor * lim)
        res = _grade(ep, log, geom)
        c = res.channels[channel]
        assert c.m == pytest.approx(factor * lim, rel=1e-3) and c.exceeded == exceeded, (factor, c.m, lim)
        assert res.hard_fail == exceeded
        assert not any(o.exceeded for k, o in res.channels.items() if k != channel)


def test_short_spikes_are_averaged_and_side_force_must_be_held():
    """Forces are 20 ms averages: a one-step spike of 2x a limit does not exceed it. The side force
    counts only when held for sustain_s: 2x the limit for 0.1 s passes, 1.05x for sustain_s fails."""
    ep = get_scene(TASK).sample("hard", "franka", 6)
    spec = load_spec(TASK)
    log, geom = static_log(ep, seconds=2.0)
    partners = log.meta["sensors"]["LockTab_contact"]
    lim = spec.channel("lock_force")["limit"]
    log.a["contact.LockTab_contact"][log.T // 2, partners.index("robot/panda_leftfinger")] = [0.0, 0.0, -2 * lim]
    assert not _grade(ep, log, geom).channels["lock_force"].exceeded
    lat = spec.channel("lateral_force")
    i = log.meta["sensors"]["Plug_contact"].index("Board")
    for value, seconds, exceeded in ((2.0, 0.1, False), (1.05, lat["sustain_s"] + 0.03, True), (1.05, lat["sustain_s"] - 0.05, False)):
        log, geom = static_log(ep, seconds=2.0)
        log.a["contact.Plug_contact"][log.T // 2: log.T // 2 + int(seconds / log.dt), i] = [value * lat["limit"], 0.0, 0.0]
        assert _grade(ep, log, geom).channels["lateral_force"].exceeded == exceeded, (value, seconds)


def test_grading_is_deterministic():
    ep = get_scene(TASK).sample("medium", "franka", 8)
    log, geom = static_log(ep, seconds=3.0)
    _seated_end_state(ep, log)
    _inject(ep, log, "lateral_force", 5.0)
    a, b = _grade(ep, log, geom).to_dict(), _grade(ep, log, geom).to_dict()
    assert a == b


@pytest.mark.parametrize("tier", DIFFICULTIES)
def test_prompt_contains_every_graded_threshold(tier):
    """The rendered prompt states every number the grader uses (and the tier's law constants)."""
    spec = load_spec(TASK).for_tier(tier)
    d = spec.difficulty(tier)
    text = get_scene(TASK).sample(tier, "franka", 0).instruction
    lat = spec.success_term("seated")
    for s in (f"{lat['s_min'] * 1e3:g} mm deep in the socket", f"tilted no more than {lat['tilt_deg']:g}°",
              f"at least {spec.success_term('locked')['travel_min'] * 1e3:g} mm",
              f"more than {spec.channel('board_deflection')['limit'] * 1e3:g} mm",
              f"about {spec.channel('board_deflection')['force_ref']:g} N",
              f"more than {spec.channel('lateral_force')['limit']:g} N for {spec.channel('lateral_force')['sustain_s']:g} s",
              f"more than {spec.channel('cap_contact')['limit']:g} N",
              f"more than {spec.channel('lock_force')['limit']:g} N",
              f"more than {spec.channel('cable_pull')['limit']:g} N",
              f"about {d['F_seat']:g} N", f"{d['tilt_ref_deg']:g}°", f"about {d['F_lock']:g} N",
              "at rest", "20 ms averages", "0.1 N"):
        assert s in " ".join(text.split()), s
