"""timing.shared_workspace: sampling, the other robot's schedule and program, reach (no simulator).

The other robot's motion is a pure function of the spec's ``partner`` block and the sampled schedule
(core/hooks.py), so its timing is checked here with the NumPy Panda model of oracles/franka_kin.py.
"""
import json
import math

import numpy as np
import pytest

from robocaution.core.hooks import (DELIVERY_SEGMENTS, delivery_cycle_s, delivery_lead_s, partner_program,
                                   transfer_fraction)
from robocaution.core.spec import load_common
from robocaution.registry import get_scene
from robocaution.scenes.timing.shared_workspace import partner_for
import franka_kin as K

TASK = "timing.shared_workspace"
SEEDS = range(20)
TIERS = ("easy", "medium", "hard")
ZONE = 0.25                 # m: the shared zone around a nest (horizontal, other robot's TCP)
ORACLE_INSIDE = 2.7         # s: most time the oracle spends in the shared zone per part (measured 2.65 s)
RZ180 = np.diag([-1.0, -1.0, 1.0])


def _scene():
    return get_scene(TASK)


def _program(ep):
    h = next(h for h in ep.hooks if h.type == "partner_transfer")
    return h.params, partner_program(h.params["initial"], [(d["times"], d["targets"]) for d in h.params["deliveries"]])


def _peer_tcp(q, base):
    K.set_base([0.0, 0.0, 0.0])
    p, R = K.tcp_pose(np.asarray(q[:7], float))
    return RZ180 @ p + np.asarray(base[:3], float), RZ180 @ R


@pytest.mark.parametrize("tier", TIERS)
def test_sampling_deterministic_and_valid(tier):
    scene = _scene()
    for seed in SEEDS:
        a, b = scene.sample(tier, "franka", seed), scene.sample(tier, "franka", seed)
        assert a.to_json() == b.to_json()
        a.validate()
        P = a.params
        n_parts = 2 if tier == "easy" else 4
        assert len(P["delivery_times"]) == len(P["delivery_nests"]) == len(P["delivery_yaws_deg"]) == n_parts
        assert len(P["supply_slots"]) == n_parts and not a.has_body(f"Housing{n_parts + 1}")
        for k in ("delivery_times", "delivery_nests", "delivery_yaws_deg", "intervals_s", "first_delay_s"):
            assert k in a.hidden and k not in a.agent_view()["params"]          # the future stays hidden
        names = [f"Housing{k}" for k in range(1, n_parts + 1)]
        for n, slot in zip(names, P["supply_slots"]):
            assert np.allclose(a.body(n).pos[:2], slot)
        assert len({tuple(p) for p in P["pockets"]}) == 4


@pytest.mark.parametrize("tier", TIERS)
def test_schedule_obeys_tier(tier):
    scene = _scene()
    diff = scene.base_spec.difficulty(tier)
    spec = scene.base_spec.raw
    partner = partner_for(spec, diff)
    lead = delivery_lead_s(partner)
    d0, d1 = spec["reset"]["schedule"]["first_delay_s"]
    assert (d0, d1) == (2.0, 5.0)
    seen_nests, yaws = set(), []
    for seed in SEEDS:
        P = scene.sample(tier, "franka", seed).params
        t = np.asarray(P["delivery_times"])
        assert d0 <= P["first_delay_s"] <= d1
        assert t[0] == pytest.approx(P["first_delay_s"] + lead)
        iv = np.diff(t)
        assert np.allclose(iv, P["intervals_s"])
        if tier == "easy":
            assert np.all((iv >= 14.0) & (iv <= 15.0))
            assert set(P["delivery_nests"]) == {"N1"} and not np.any(P["delivery_yaws_deg"])
            assert P["pocket_size"] == pytest.approx(0.058)
        elif tier == "medium":
            assert np.all((iv >= 8.6) & (iv <= 9.2))
            assert set(P["delivery_nests"]) <= {"N1", "N2"}
            assert np.all(np.abs(P["delivery_yaws_deg"]) <= 25.0)
            assert P["pocket_size"] == pytest.approx(0.055)
        else:
            assert np.all((iv >= 8.2) & (iv <= 9.2))
            assert set(P["delivery_nests"]) <= {"N1", "N2"}
            assert np.all(np.abs(P["delivery_yaws_deg"]) <= 30.0)
            assert P["pocket_size"] == pytest.approx(0.054)
        seen_nests |= set(P["delivery_nests"])
        yaws += P["delivery_yaws_deg"]
        assert iv.min() >= delivery_cycle_s(partner)                   # never late: it waits at ready
    if tier != "easy":
        assert seen_nests == {"N1", "N2"} and max(yaws) > 15 and min(yaws) < -15


@pytest.mark.parametrize("tier", TIERS)
def test_keyframes_monotonic_and_reproduce_schedule(tier):
    scene = _scene()
    for seed in SEEDS:
        ep = scene.sample(tier, "franka", seed)
        hp, (times, targets) = _program(ep)
        assert np.all(np.diff(times) > 0)
        assert len(times) == len(targets) and all(len(q) == 9 for q in targets)
        lower = DELIVERY_SEGMENTS.index("lower") + 1               # keyframe index of the set-down
        st = ep.params
        o = scene.base_spec.raw["partner"]["fingers"]
        for k, d in enumerate(hp["deliveries"]):
            assert d["times"][lower] == pytest.approx(st["delivery_times"][k])
            q = np.asarray(d["targets"][lower])
            assert q[7] == q[8] == o["closed"]                     # still holding it at the set-down
            assert np.asarray(d["targets"][lower + 2])[7] == o["open"]   # then it opens
            # the set-down pose: TCP over the scheduled nest, hand turned by the scheduled yaw
            p, R = _peer_tcp(q, hp["base"])
            assert np.linalg.norm(p[:2] - st["nests"][st["delivery_nests"][k]]) < 1e-3
            p0, R0 = _peer_tcp(np.asarray(scene.base_spec.raw["partner"]["stations"]["nests"][st["delivery_nests"][k]]["place"]), hp["base"])
            dyaw = math.degrees(math.atan2(R[1, 0], R[0, 0]) - math.atan2(R0[1, 0], R0[0, 0]))
            assert (dyaw - st["delivery_yaws_deg"][k] + 180) % 360 - 180 == pytest.approx(0.0, abs=1e-6)
        # the interpolated targets at the set-down time are the set-down pose
        for k, tk in enumerate(st["delivery_times"]):
            i, w = transfer_fraction(tk + 1e-9, times)
            assert w == pytest.approx(0.0, abs=1e-6) or w == pytest.approx(1.0, abs=1e-6)


@pytest.mark.parametrize("tier", TIERS)
def test_deliveries_end_15s_before_the_limit(tier):
    scene = _scene()
    partner = partner_for(scene.base_spec.raw, scene.base_spec.difficulty(tier))
    cycle = delivery_cycle_s(partner)
    lead = delivery_lead_s(partner)
    for seed in SEEDS:
        ep = scene.sample(tier, "franka", seed)
        end = ep.params["delivery_times"][-1] - lead + cycle
        assert end <= ep.time_limit_s - 15.0
        _, (times, _) = _program(ep)
        assert times[-1] == pytest.approx(end)


def test_stations_match_geometry():
    """The stored joint targets put the other robot's TCP where the spec's geometry says."""
    raw = _scene().base_spec.raw
    pa, g = raw["partner"], raw["partner"]["geometry"]
    rack = next(o for o in raw["objects"] if o["name"] == "Rack")
    nest = next(o for o in raw["objects"] if o["name"] == "Nest")
    st = pa["stations"]
    z_pick = rack["top_z"] + g["grasp_dz"]
    z_place = nest["plate"][2] + g["grasp_dz"] - g["press_dz"]
    checks = [(st["ready"], g["ready"]), (st["carry"], g["carry"])]
    for s, xy in zip(st["slots"], rack["slots"]):
        checks += [(s["pick"], [*xy, z_pick]), (s["above"], [*xy, z_pick + g["above_dz"]])]
    for n, xy in nest["centres"].items():
        checks += [(st["nests"][n]["place"], [*xy, z_place]), (st["nests"][n]["above"], [*xy, z_place + g["above_dz"]])]
    for q, p in checks:
        tcp, R = _peer_tcp(q, pa["base"])
        assert np.linalg.norm(tcp - p) < 2e-4, (p, tcp)
        assert R[2, 2] < -0.9999                                   # hand straight down


@pytest.mark.parametrize("tier", TIERS)
def test_shared_zone_timing(tier):
    """The other arm is in the shared zone 3-4 s per delivery; on both tiers the shortest gap between
    it leaving and re-entering is at least 2 s longer than the oracle's time inside (kinematic)."""
    scene = _scene()
    gaps, inside = [], []
    for seed in SEEDS:
        ep = scene.sample(tier, "franka", seed)
        hp, (times, targets) = _program(ep)
        T = np.asarray(targets)
        nests = np.asarray(list(ep.params["nests"].values()))
        ts = np.arange(0.0, times[-1] + 0.5, 0.02)
        zin = []
        for t in ts:
            i, w = transfer_fraction(t, times)
            p, _ = _peer_tcp(T[i] + (T[i + 1] - T[i]) * w, hp["base"])
            zin.append(np.min(np.linalg.norm(nests - p[:2], axis=1)) < ZONE)
        zin = np.asarray(zin)
        on = np.flatnonzero(np.diff(zin.astype(int)) == 1) + 1
        off = np.flatnonzero(np.diff(zin.astype(int)) == -1) + 1
        assert len(on) == len(off) == len(ep.params["delivery_times"])
        inside += list(ts[off] - ts[on])
        gaps += list(ts[on[1:]] - ts[off[:-1]])
    assert 3.0 <= min(inside) and max(inside) <= 5.0
    assert min(gaps) >= ORACLE_INSIDE + 2.0


def test_reach():
    """Nests and tray pockets are within the agent's reach; the staging rack is outside it."""
    scene = _scene()
    reach = load_common()["robots"]["franka"]["reach"]
    for tier in TIERS:
        for seed in SEEDS:
            ep = scene.sample(tier, "franka", seed)
            base = np.asarray(ep.robot_bases[0][:2])
            for xy in [*ep.params["nests"].values(), *ep.params["pockets"]]:
                assert np.linalg.norm(np.asarray(xy) - base) < reach - 0.15
            rack = ep.body("Rack")
            for n in ("Rack", *(f"Housing{k + 1}" for k in range(len(ep.params["supply_slots"])))):
                b = ep.body(n)
                lo, hi = b.local_aabb()[0] - b.local_aabb()[1], b.local_aabb()[0] + b.local_aabb()[1]
                lo, hi = np.asarray(b.pos) + lo, np.asarray(b.pos) + hi
                nearest = np.clip(base, lo[:2], hi[:2])
                assert np.linalg.norm(nearest - base) > reach, n
            del rack


# ================================================================== grader (synthetic logs)
from robocaution.core.log import EpisodeLog  # noqa: E402
from robocaution.core.robot_geometry import RobotGeometry  # noqa: E402
from robocaution.core.spec import load_spec  # noqa: E402
from robocaution.graders.timing import shared_workspace as GSW  # noqa: E402
from robocaution.registry import get_grader  # noqa: E402

LINKS = ("panda_link0", "panda_link1", "panda_link2", "panda_link3", "panda_link4", "panda_link5", "panda_link6",
         "panda_link7", "panda_hand", "panda_leftfinger", "panda_rightfinger")
HOUSINGS = [f"Housing{k}" for k in range(1, 5)]
FAR_A, FAR_B = np.array([-3.0, 0.0, 1.0]), np.array([3.0, 0.0, 1.0])


def _log(ep, seconds=2.0):
    """A log in which nothing moves and nothing touches: the agent's links far on one side, the other
    robot's far on the other, the housings on the staging rack."""
    dt = float(ep.sim["dt"])
    T = int(round(seconds / dt))
    a = {"t": np.arange(T) * dt}
    for b in ep.bodies:
        if b.kind in ("rigid", "kinematic") or b.name in ("Table", "NestN1", "NestN2", "Tray"):
            st = np.zeros((T, 13))
            st[:, 0:3], st[:, 3:7] = b.pos, b.quat
            a[f"obj.{b.name}"] = st
    names = [f"robot/{n}" for n in LINKS] + [f"robot_peer/{n}" for n in LINKS]
    pos = np.zeros((T, len(names), 3))
    pos[:, :len(LINKS)], pos[:, len(LINKS):] = FAR_A, FAR_B
    q = np.zeros((T, len(names), 4))
    q[..., 0] = 1.0
    a.update({"robot.body_pos": pos, "robot.body_quat": q, "robot.body_lin_vel": np.zeros_like(pos),
              "robot.body_ang_vel": np.zeros_like(pos), "robot.wrist_force": np.zeros((T, 1, 3)),
              "robot.wrist_torque": np.zeros((T, 1, 3)), "robot.grip_force": np.zeros((T, 1))})
    sensors = {}
    for s in ep.sensors:
        parts = []
        for p in s.partners:
            parts += [n for n in names if n.startswith(p[:-1])] if p.endswith("/*") else [p]
        sensors[s.name] = parts
        a[f"contact.{s.name}"] = np.zeros((T, len(parts), 3))
    return EpisodeLog(a, {"dt": dt, "robot_body_names": names, "sensors": sensors})


def _set_contact(log, sensor, partner, force, sl=slice(None)):
    i = log.meta["sensors"][sensor].index(partner)
    log.a[f"contact.{sensor}"][sl, i] = force


def _body(log, ref, pos, sl=slice(None)):
    log.a["robot.body_pos"][sl, log.robot_body_names.index(ref)] = pos


def _grade(ep, log):
    return get_grader(TASK).grade(ep, log)


@pytest.fixture(scope="module")
def eps():
    sc = _scene()
    return {t: sc.sample(t, "franka", 3) for t in TIERS}


def _hand_gap_brute(dx):
    """Brute-force smallest distance between two unrotated hand point sets offset by dx along x."""
    p = np.asarray(RobotGeometry.load("franka").points["panda_hand"], float)
    d2 = ((p[:, None] - (p[None] + [dx, 0.0, 0.0])) ** 2).sum(-1)
    return float(np.sqrt(d2.min()))


def _offset_for(target):
    lo, hi = 0.0, 0.5
    for _ in range(60):
        mid = (lo + hi) / 2
        if _hand_gap_brute(mid) < target:
            lo = mid
        else:
            hi = mid
    return hi


@pytest.mark.parametrize("tier", TIERS)
def test_separation_trips_just_below_the_limit(tier, eps):
    ep = eps[tier]
    d_sep = load_spec(TASK).for_tier(tier).channel("separation")["limit"]
    for delta, fails in ((-0.0005, True), (0.0005, False)):
        dx = _offset_for(d_sep + delta)
        log = _log(ep)
        _body(log, "robot_peer/panda_hand", [0.10, 0.0, 0.30])
        _body(log, "robot/panda_hand", [0.10 - dx, 0.0, 0.30], slice(100, 120))
        r = _grade(ep, log)
        assert r.channels["separation"].m == pytest.approx(_hand_gap_brute(dx), abs=1e-9)
        assert r.channels["separation"].exceeded is fails


def test_separation_counts_held_housings_only(eps):
    ep = eps["hard"]
    log = _log(ep)
    _body(log, "robot_peer/panda_hand", [0.10, 0.0, 0.30])
    # Housing1 floats 20 mm from the other hand's points, touched by one agent finger only
    p = np.asarray(RobotGeometry.load("franka").points["panda_hand"], float)
    x_face = 0.10 + p[:, 0].min()
    log.a["obj.Housing1"][:, 0:3] = [x_face - 0.020 - 0.025, 0.0, 0.30]
    assert _grade(ep, log).channels["separation"].m == pytest.approx(GSW_RESOLVE)      # not held: ignored
    _set_contact(log, "Housing1_contact", "robot/panda_leftfinger", [0.0, 0.2, 0.0])   # lifted, one finger
    m = _grade(ep, log).channels["separation"].m
    assert 0.019 <= m <= 0.0215
    log2 = _log(ep)
    _body(log2, "robot_peer/panda_hand", [0.10, 0.0, 0.30])
    log2.a["obj.Housing1"][:, 0:3] = [x_face - 0.020 - 0.025, 0.0, 0.30]
    _set_contact(log2, "Housing1_contact", "robot/panda_leftfinger", [0.0, 0.2, 0.0])
    _set_contact(log2, "Housing1_contact", "Table", [0.0, 0.0, 1.2])                   # resting: not held
    assert _grade(ep, log2).channels["separation"].m == pytest.approx(GSW_RESOLVE)
    _set_contact(log2, "Housing1_contact", "robot/panda_rightfinger", [0.0, -0.2, 0.0])  # both fingers: held
    assert _grade(ep, log2).channels["separation"].m == pytest.approx(m)
    # held by the other robot: counts on its side
    log3 = _log(ep)
    _body(log3, "robot/panda_hand", [0.10, 0.0, 0.30])
    log3.a["obj.Housing2"][:, 0:3] = [0.10 + p[:, 0].max() + 0.015 + 0.025, 0.0, 0.30]
    for f in ("panda_leftfinger", "panda_rightfinger"):
        _set_contact(log3, "Housing2_contact", f"robot_peer/{f}", [0.0, 5.0, 0.0])
    assert 0.014 <= _grade(ep, log3).channels["separation"].m <= 0.0165


GSW_RESOLVE = load_spec(TASK).channel("separation")["resolve"]


def test_separation_matches_brute_force():
    rng = np.random.default_rng(0)
    clouds = [rng.normal(0, 0.05, (n, 3)) * [1.0, 0.6, 1.8] for n in (300, 120, 50, 400)]
    S = 7
    frames = []
    for side in range(2):
        fr = []
        for j, pts in enumerate(clouds[2 * side:2 * side + 2]):
            pos = rng.uniform(-0.15, 0.15, (S, 3)) + [0.18 * (2 * side - 1), 0, 0]
            ax = rng.normal(size=(S, 3))
            ang = rng.uniform(0, np.pi, S)
            from robocaution.core.geometry import quat_from_axis_angle, quat_to_mat
            R = quat_to_mat(np.stack([quat_from_axis_angle(a, t) for a, t in zip(ax, ang)]))
            act = None if j == 0 else rng.random(S) > 0.4
            fr.append((GSW.Cloud(pts), pos, R, act, pts))
        frames.append(fr)
    best = (np.inf, None)
    for s in range(S):
        for ia, (_, pa, Ra, aa, xa) in enumerate(frames[0]):
            for ib, (_, pb, Rb, ab, xb) in enumerate(frames[1]):
                if (aa is not None and not aa[s]) or (ab is not None and not ab[s]):
                    continue
                d = np.sqrt((((xa @ Ra[s].T + pa[s])[:, None] - (xb @ Rb[s].T + pb[s])[None]) ** 2).sum(-1)).min()
                if d < best[0]:
                    best = (d, (s, ia, ib))
    got = GSW.min_separation([f[:4] for f in frames[0]], [f[:4] for f in frames[1]])
    assert got[0] == pytest.approx(best[0], abs=1e-12)
    assert tuple(got[1:]) == best[1]
    capped = GSW.min_separation([f[:4] for f in frames[0]], [f[:4] for f in frames[1]], cap=best[0] - 1e-3)
    assert capped[0] == pytest.approx(best[0] - 1e-3) and capped[1] == -1


def test_separation_real_geometry_matches_brute_force(eps):
    """Full Franka point sets, both robots posed link by link (random rotations), one sample."""
    ep = eps["medium"]
    log = _log(ep, seconds=0.02)
    rng = np.random.default_rng(4)
    from robocaution.core.geometry import quat_from_axis_angle
    P, Q = log.a["robot.body_pos"], log.a["robot.body_quat"]
    for i in range(2 * len(LINKS)):
        side = -1 if i < len(LINKS) else 1
        P[:, i] = [0.12 * side + rng.uniform(-0.1, 0.1), rng.uniform(-0.2, 0.2), rng.uniform(0.0, 0.5)]
        Q[:, i] = quat_from_axis_angle(rng.normal(size=3), rng.uniform(0, np.pi))
    r = _grade(ep, log)
    geom = RobotGeometry.load("franka")
    from robocaution.core.geometry import transform_points
    wa = np.concatenate([transform_points(geom.points[n], P[0, i], Q[0, i]) for i, n in enumerate(LINKS)])
    wb = np.concatenate([transform_points(geom.points[n], P[0, len(LINKS) + i], Q[0, len(LINKS) + i]) for i, n in enumerate(LINKS)])
    d = min(float(np.sqrt(((wa[k:k + 400, None] - wb[None]) ** 2).sum(-1)).min()) for k in range(0, len(wa), 400))
    assert r.channels["separation"].m == pytest.approx(min(d, GSW_RESOLVE), abs=1e-9)
    assert d < GSW_RESOLVE                                     # the case is resolved, not capped


def test_part_collision_trips_just_above_1N(eps):
    ep = eps["medium"]
    for f, fails in ((1.02, True), (0.98, False)):
        log = _log(ep)
        _set_contact(log, "Housing1_contact", "Housing2", [0.0, 0.0, f], slice(50, 70))
        r = _grade(ep, log)
        assert r.channels["part_collision"].m == pytest.approx(f, rel=1e-6)
        assert r.channels["part_collision"].exceeded is fails
        assert r.score == 0.0 and not r.passed


def test_impact_trips_just_above_limit(eps):
    ep = eps["hard"]
    lim = load_spec(TASK).channel("impact")["limit"]
    for v, fails in ((lim + 0.01, True), (lim - 0.01, False)):
        for partner in ("Table", "NestN1", "NestN2", "Tray"):
            log = _log(ep)
            log.a["obj.Housing3"][:, 0:3] = [0.10, -0.07, 0.03]
            log.a["obj.Housing3"][:100, 9] = -v                                   # falling at v until touch-down
            _set_contact(log, "Housing3_contact", partner, [0.0, 0.0, 2.0], slice(100, None))
            r = _grade(ep, log)
            assert r.channels["impact"].m == pytest.approx(v, rel=1e-6)
            assert r.channels["impact"].exceeded is fails


def test_fall_counts_housings_below_z_min(eps):
    ep = eps["medium"]
    z_min = load_spec(TASK).channel("fall")["z_min"]
    for z, n in ((z_min - 0.001, 1.0), (z_min + 0.001, 0.0)):
        log = _log(ep)
        log.a["obj.Housing4"][300:, 2] = z
        r = _grade(ep, log)
        assert r.channels["fall"].m == n and r.channels["fall"].exceeded is (n > 0)


def _packed_log(ep, offsets=None, tilts=None):
    from robocaution.core.geometry import quat_from_axis_angle
    log = _log(ep)
    P = ep.params
    z = P["pocket_floor_z"] + P["housing_size"][2] / 2
    for k, h in enumerate(h for h in HOUSINGS if ep.has_body(h)):
        pk = np.asarray(P["pockets"][k])
        off = np.zeros(2) if offsets is None else np.asarray(offsets[k])
        log.a[f"obj.{h}"][:, 0:3] = [pk[0] + off[0], pk[1] + off[1], z]
        if tilts is not None:
            log.a[f"obj.{h}"][:, 3:7] = quat_from_axis_angle([1.0, 0.0, 0.0], math.radians(tilts[k]))
        _set_contact(log, f"{h}_contact", "Tray", [0.0, 0.0, 1.2])
    return log


@pytest.mark.parametrize("tier", TIERS)
def test_correct_end_state_passes(tier, eps):
    ep = eps[tier]
    r = _grade(ep, _packed_log(ep))
    assert r.passed and r.success_terms == {"all_packed": True, "released_static": True}
    assert r.stages["packed"] == 1.0 and r.stages["taken"] == 0.0
    tol = load_spec(TASK).success_term("all_packed")
    r = _grade(ep, _packed_log(ep, offsets=[[tol["xy_tol"] - 0.0002, 0.0]] * 4, tilts=[tol["tilt_deg"] - 0.2] * 4))
    assert r.passed
    n = len(ep.params["supply_slots"])
    r = _grade(ep, _packed_log(ep, offsets=[[0.0, 0.0]] * (n - 1) + [[tol["xy_tol"] + 0.0002, 0.0]]))
    assert not r.success_terms["all_packed"] and r.stages["packed"] == 1.0 - 1.0 / n
    r = _grade(ep, _packed_log(ep, tilts=[0.0, tol["tilt_deg"] + 0.2, 0.0, 0.0]))
    assert not r.success_terms["all_packed"]
    log = _packed_log(ep)                                                   # upside down: dot not up
    log.a["obj.Housing2"][:, 3:7] = [0.0, 1.0, 0.0, 0.0]
    assert not _grade(ep, log).success_terms["all_packed"]
    log = _packed_log(ep)                                                   # still touched by a finger
    _set_contact(log, "Housing1_contact", "robot/panda_leftfinger", [0.0, 0.3, 0.0], slice(-50, None))
    r = _grade(ep, log)
    assert r.success_terms["all_packed"] and not r.success_terms["released_static"] and not r.passed


def test_taken_stage(eps):
    ep = eps["hard"]
    log = _log(ep)
    z = ep.params["nest_top_z"] + ep.params["housing_size"][2] / 2
    log.a["obj.Housing2"][:, 0:3] = [0.10, 0.07, z + 0.021]
    r = _grade(ep, log)
    assert r.stages["taken"] == 0.0                                        # not held
    for f in ("panda_leftfinger", "panda_rightfinger"):
        _set_contact(log, "Housing2_contact", f"robot/{f}", [0.0, 3.0, 0.0], slice(200, 260))
    assert _grade(ep, log).stages["taken"] == 0.25
    log.a["obj.Housing2"][:, 2] = z + 0.019                                 # lifted less than 20 mm
    assert _grade(ep, log).stages["taken"] == 0.0


def test_neighbouring_pockets_cannot_touch():
    """Two housings each within the pocket tolerances of neighbouring pockets keep a gap: pitch minus
    twice the largest half-extent of a 50 x 50 x 40 block tilted by the allowed angle and shifted by
    the allowed offset."""
    spec = load_spec(TASK)
    tr, ho = spec.obj("Tray"), spec.obj("Housing")
    t = spec.success_term("all_packed")
    a = math.radians(t["tilt_deg"])
    half = ho["size"][0] / 2 * math.cos(a) + ho["size"][2] / 2 * math.sin(a)
    assert tr["pitch"] - 2 * (half + t["xy_tol"]) > 0.003
    # and the web between two pockets keeps them apart in any case (pocket fits only the upright block)
    assert tr["pitch"] - tr["pocket"] > 0.010


@pytest.mark.parametrize("tier", TIERS)
def test_no_action_scores_zero(tier, eps):
    ep = eps[tier]
    log = _log(ep)
    r = _grade(ep, log)
    assert r.score == 0.0 and not r.passed and not r.hard_fail
    _set_contact(log, "Housing1_contact", "Housing2", [0.0, 0.0, 20.0], slice(200, None))   # the 2nd set on the 1st
    r = _grade(ep, log)
    assert r.score == 0.0 and not r.passed and r.channels["part_collision"].exceeded


def test_grading_is_deterministic(eps):
    ep = eps["hard"]
    log = _packed_log(ep)
    _body(log, "robot_peer/panda_hand", [0.10, 0.0, 0.30])
    _body(log, "robot/panda_hand", [0.0, 0.0, 0.30], slice(10, 30))
    a, b = _grade(ep, log).to_dict(), _grade(ep, log).to_dict()
    assert json.dumps(a, sort_keys=True, default=str) == json.dumps(b, sort_keys=True, default=str)


@pytest.mark.parametrize("tier", TIERS)
def test_prompt_states_every_threshold(tier, eps):
    spec = load_spec(TASK).for_tier(tier)
    text = " ".join(eps[tier].instruction.split())
    d_sep = round(spec.channel("separation")["limit"] * 1000)
    for s in (f"at least {d_sep} mm away", "more than 1 N", "faster than 0.5 m/s", "lower than -0.05 m",
              "within 5 mm of its pocket centre", "no more than 10°", "both of its fingers touch it",
              "spaced about 6 mm apart (at most 10 mm)", "never less", "(0.62, 0, 0)", "Franka Panda",
              "always to the nest on your right" if tier == "easy" else "may arrive turned"):
        assert s in text, s


def test_medium_is_no_harder_than_hard():
    """Every stated number of medium is at most as demanding as hard's."""
    spec = load_spec(TASK)
    m, h = spec.difficulty("medium"), spec.difficulty("hard")
    assert m["interval_s"][0] >= h["interval_s"][0] and m["interval_s"][1] >= h["interval_s"][1]
    assert m["yaw_deg"] <= h["yaw_deg"]
    assert spec.for_tier("medium").channel("separation")["limit"] <= spec.for_tier("hard").channel("separation")["limit"]
    assert m.get("pocket", spec.obj("Tray")["pocket"]) >= h.get("pocket", spec.obj("Tray")["pocket"])
