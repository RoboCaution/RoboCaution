"""timing.conveyor_kitting: the stream sampler, the reference schedule and the driven bodies
(engine-free)."""
import json

import numpy as np
import pytest

from robocaution.core.hooks import train_position
from robocaution.core.sampling import Rng
from robocaution.core.spec import load_spec
from robocaution.registry import get_scene
from robocaution.scenes.timing.conveyor_kitting import (carrier_y, jar_window, pocket_window, reference_schedule,
                                                       sample_stream)

TASK = "timing.conveyor_kitting"
TIERS = ("easy", "medium", "hard")
SEEDS = range(20)
SPEC = load_spec(TASK)
CFG = dict(SPEC.raw["stream"])


def _stream(tier, seed):
    return sample_stream(Rng(seed), SPEC.difficulty(tier), CFG, SPEC.raw["reset"], SPEC.obj("Tray"), SPEC.time_limit_s)


@pytest.fixture(scope="module")
def episodes():
    sc = get_scene(TASK)
    return {(tier, seed): sc.sample(tier, "franka", seed) for tier in TIERS for seed in (0, 1, 7)}


@pytest.mark.parametrize("tier", TIERS)
def test_sampling_is_deterministic(tier, episodes):
    for seed in SEEDS:
        assert json.dumps(_stream(tier, seed), sort_keys=True) == json.dumps(_stream(tier, seed), sort_keys=True)
    sc = get_scene(TASK)
    assert sc.sample(tier, "franka", 7).to_json() == episodes[(tier, 7)].to_json()
    assert _stream(tier, 0)["jars"] != _stream(tier, 1)["jars"] or _stream(tier, 0)["pockets"] != _stream(tier, 1)["pockets"]


@pytest.mark.parametrize("tier", TIERS)
def test_counts_and_colours(tier):
    d = SPEC.difficulty(tier)
    for seed in SEEDS:
        st = _stream(tier, seed)
        assert len(st["trays"]) == d["trays"]
        assert len(st["pockets"]) == d["trays"] * d["pockets_per_tray"]
        assert len(st["jars"]) == d["jars"]
        assert len({j["carrier"] for j in st["jars"]}) == len(st["jars"])
        assert {p["color"] for p in st["pockets"]} == set(d["colors"])          # every colour is needed
        extras = [j for j in st["jars"] if not j["needed"]]
        assert {j["color"] for j in extras} == set(d["colors"])                 # extras of every colour
        needed = sorted(j["carrier"] for j in st["jars"] if j["needed"])
        assert any(abs(j["carrier"] - k) == 1 for j in extras for k in needed)  # one right beside a needed jar
        assert abs(st["v_in"] / d["v_in"] - 1) <= SPEC.raw["reset"]["speed"]["scale"] + 1e-12
        assert abs(st["v_out"] / d["v_out"] - 1) <= SPEC.raw["reset"]["speed"]["scale"] + 1e-12


@pytest.mark.parametrize("tier", TIERS)
def test_every_pocket_has_a_jar_of_its_colour(tier):
    for seed in SEEDS:
        st = _stream(tier, seed)
        jars = {j["name"]: j for j in st["jars"]}
        assert set(st["assignment"]) == {p["name"] for p in st["pockets"]}
        assert len(set(st["assignment"].values())) == len(st["pockets"])
        for p in st["pockets"]:
            assert jars[st["assignment"][p["name"]]]["color"] == p["color"]


@pytest.mark.parametrize("tier", TIERS)
def test_reference_schedule_is_feasible(tier):
    d = SPEC.difficulty(tier)
    T, pick, slack = d["cycle_s"], d["cycle_s"] * CFG["pick_share"], CFG["slack_s"]
    for seed in SEEDS:
        st = _stream(tier, seed)
        sched = reference_schedule(st, CFG)
        assert sched is not None and sched == st["schedule"], seed
        jars = {j["name"]: j for j in st["jars"]}
        pockets = {p["name"]: p for p in st["pockets"]}
        assert {s["pocket"] for s in sched} == set(pockets)
        prev_end = 0.0
        for s in sched:
            assert s["start"] >= CFG["first_pick_s"] - 1e-9
            assert s["start"] >= prev_end - 1e-9                                 # one robot, one cycle at a time
            assert s["end"] - s["start"] == pytest.approx(T)
            prev_end = s["end"]
            # the pick: jar inside reach_far from the start of the cycle to the end of the pick, + slack
            y_start = carrier_y(jars[s["jar"]]["carrier"], s["start"], st["train_y0"], st["carrier_pitch"], st["v_in"])
            y_end = carrier_y(jars[s["jar"]]["carrier"], s["pick_end"] + slack, st["train_y0"], st["carrier_pitch"], st["v_in"])
            lo, hi = CFG["reach_far"]
            assert lo - 1e-9 <= y_end < y_start <= hi + 1e-9
            # the place: pocket inside reach_near from the end of the pick to the end of the cycle, + slack
            p = pockets[s["pocket"]]
            lo, hi = CFG["reach_near"]
            assert lo - 1e-9 <= p["y0"] + st["v_out"] * (s["start"] + pick)
            assert p["y0"] + st["v_out"] * (s["end"] + slack) <= hi + 1e-9
            a, b = jar_window(jars[s["jar"]]["carrier"] * st["carrier_pitch"] + st["train_y0"], st["v_in"], CFG["reach_far"])
            assert b - (s["pick_end"]) >= slack - 1e-9
            a, b = pocket_window(p["y0"], st["v_out"], CFG["reach_near"])
            assert b - s["end"] >= slack - 1e-9 and a <= s["pick_end"] + 1e-9
        assert prev_end + slack <= SPEC.time_limit_s


@pytest.mark.parametrize("tier", TIERS)
def test_driven_bodies_move_at_constant_velocity(tier, episodes):
    for seed in (0, 1, 7):
        ep = episodes[(tier, seed)]
        p = ep.params
        hooks = {h.params["body"]: h.params["motion"] for h in ep.hooks if h.type == "train"}
        assert set(hooks) == {t["name"] for t in p["trains"]} | {t["name"] for t in p["trays"]}
        for t in p["trains"]:
            m = hooks[t["name"]]
            assert m["velocity"] == [0.0, -p["v_in"], 0.0]
            assert list(ep.body(t["name"]).pos) == pytest.approx(m["origin"])
        for t in p["trays"]:
            assert hooks[t["name"]]["velocity"] == [0.0, p["v_out"], 0.0]
        # carrier k's centre from its train body equals carrier_y(k, t) at any t
        far_x = p["far_x"]
        for j in p["stream"]:
            t_body = next(t for t in p["trains"] if j["carrier"] in t["carriers"])
            body = ep.body(t_body["name"])
            part = next(q for q in body.parts if q.name == f"c{j['carrier'] - t_body['carriers'][0]:02d}_base")
            for t in (0.0, 13.37, 45.0, ep.time_limit_s):
                c = train_position(t, **hooks[t_body["name"]]) + np.asarray(part.pos)
                assert c[0] == pytest.approx(far_x)
                assert c[1] == pytest.approx(carrier_y(j["carrier"], t, p["train_y0"], p["carrier_pitch"], p["v_in"]), abs=1e-9)
            jb = ep.body(j["name"])                                              # the jar stands in its recess
            assert jb.pos[0] == pytest.approx(far_x) and jb.pos[2] == pytest.approx(p["jar_base_z"])
            assert jb.pos[1] == pytest.approx(carrier_y(j["carrier"], 0.0, p["train_y0"], p["carrier_pitch"], p["v_in"]))
        assert train_position(2.0, origin=[1, 2, 3], velocity=[0, -0.5, 0]).tolist() == [1, 1, 3]


@pytest.mark.parametrize("tier", TIERS)
def test_nothing_runs_off_a_line(tier, episodes):
    """Carriers cover the cell from behind one wall to behind the other for the whole episode, and
    every driven body stays on its conveyor bed."""
    for seed in (0, 1, 7):
        ep = episodes[(tier, seed)]
        p = ep.params
        T = ep.time_limit_s
        far, near = ep.body("FarConveyor"), ep.body("NearConveyor")
        half_far = far.parts[0].shape.size[1] / 2
        half_near = near.parts[0].shape.size[1] / 2
        y_first = carrier_y(0, np.array([0.0, T]), p["train_y0"], p["carrier_pitch"], p["v_in"])
        y_last = carrier_y(p["n_carriers"] - 1, np.array([0.0, T]), p["train_y0"], p["carrier_pitch"], p["v_in"])
        assert y_first[0] <= -CFG["margin_y"] + SPEC.raw["reset"]["carriers"]["offset"] + 1e-9
        assert y_last[1] >= CFG["margin_y"]
        assert y_first[1] > -half_far and y_last[0] < half_far
        for t in p["trays"]:
            assert -half_near < t["y0"] and t["y0"] + p["v_out"] * T < half_near


# ============================================================================ grader (synthetic logs)
import math  # noqa: E402

from helpers import static_log  # noqa: E402

from robocaution.core.layout import Episode  # noqa: E402
from robocaution.core.spec import prompt_sections  # noqa: E402
from robocaution.registry import get_grader  # noqa: E402

LOG_DT = 0.01                      # coarser than the physics step: the grader reads dt from the log


def _ep(tier, seed=3):
    ep = Episode.from_json(get_scene(TASK).sample(tier, "franka", seed).to_json())
    ep.sim = {**ep.sim, "dt": LOG_DT}
    return ep


def running_log(ep, seconds):
    """A log in which the lines run and nothing else happens: trains and trays at their constant
    velocities (the `train` hooks), every jar riding in its carrier's recess."""
    log, geom = static_log(ep, seconds)
    t = log.t
    for h in ep.hooks:
        if h.type != "train":
            continue
        m = h.params["motion"]
        st = log.a[f"obj.{h.params['body']}"]
        st[:, 0:3] = np.asarray(m["origin"]) + np.outer(t, m["velocity"])
        st[:, 7:10] = m["velocity"]
    p = ep.params
    for j in p["stream"]:
        st = log.a[f"obj.{j['name']}"]
        st[:, 1] = carrier_y(j["carrier"], t, p["train_y0"], p["carrier_pitch"], p["v_in"])
        st[:, 8] = -p["v_in"]
    return log, geom


def _grade(ep, log, geom):
    return get_grader(TASK).grade(ep, log, geom)


def _sensor(log, jar):
    return log.a[f"contact.{jar}_contact"], log.meta["sensors"][f"{jar}_contact"]


def _set_contact(log, jar, partner, sl, force):
    f, names = _sensor(log, jar)
    f[sl, names.index(partner)] = force


def _quat_tilt(deg):
    a = math.radians(deg) / 2
    return np.array([math.cos(a), math.sin(a), 0.0, 0.0])


def kitted_log(ep, seconds, wrong=None):
    """Every pocket filled by its assigned jar: gripped by both fingers at t_g (riding its carrier),
    carried in 2 s to its pocket, released at t_r and from then on riding in the pocket. ``wrong``:
    put an extra jar of another colour into that pocket instead."""
    log, geom = running_log(ep, seconds)
    p, t = ep.params, log.t
    tray_o = SPEC.obj("Tray")
    floor_local = tray_o["base_t"] + tray_o["inlay_t"]
    jars = {j["name"]: j for j in p["stream"]}
    pockets = {q["name"]: q for q in p["pockets"]}
    hooks = {h.params["body"]: h.params["motion"] for h in ep.hooks if h.type == "train"}
    for i, s in enumerate(p["schedule"]):
        name = s["jar"]
        if s["pocket"] == wrong:
            name = next(j["name"] for j in p["stream"]
                        if not j["needed"] and j["color"] != pockets[s["pocket"]]["color"])
        pk = pockets[s["pocket"]]
        tg, tr = 2.0 + 4.0 * i, 4.5 + 4.0 * i
        st = log.a[f"obj.{name}"]
        m = hooks[pk["tray"]]
        tray = np.asarray(m["origin"]) + np.outer(t, m["velocity"])
        target = tray + [0.0, pk["local_y"], floor_local]
        k_g, k_r = int(round(tg / LOG_DT)), int(round(tr / LOG_DT))
        start = st[k_g, 0:3].copy()
        u = np.clip((t - tg) / (tr - 0.5 - tg), 0.0, 1.0)[:, None]
        path = start + u * (target - start) + np.sin(np.pi * u) * [0, 0, 0.12]
        st[k_g:, 0:3] = np.where((t[k_g:] < tr - 0.5)[:, None], path[k_g:], target[k_g:])
        st[k_g:, 7:10] = np.gradient(st[k_g:, 0:3], LOG_DT, axis=0)
        for fn, sgn in (("robot/panda_leftfinger", 1), ("robot/panda_rightfinger", -1)):
            _set_contact(log, name, fn, slice(k_g, k_r), [sgn * 8.0, 0.0, 0.0])
    return log, geom


@pytest.mark.parametrize("tier", TIERS)
def test_no_action_with_running_lines_scores_zero(tier):
    ep = _ep(tier)
    res = _grade(ep, *running_log(ep, 90.0))
    assert res.score == 0.0 and all(v == 0.0 for v in res.stages.values())
    assert not res.passed and not res.success and not res.hard_fail
    assert res.success_terms == {"all_kitted": False, "released": True}
    assert all(c.m < 1e-9 for c in res.channels.values()), {k: c.m for k, c in res.channels.items()}


@pytest.mark.parametrize("tier", TIERS)
def test_correct_kitting_passes_even_after_the_trays_left_the_cell(tier):
    ep = _ep(tier)
    T = ep.time_limit_s
    log, geom = kitted_log(ep, T)
    for tr in ep.params["trays"]:                                    # both trays are behind the wall at the end
        assert log.a[f"obj.{tr['name']}"][-1, 1] > CFG["cell_y"] + 0.2
    res = _grade(ep, log, geom)
    assert res.passed, (res.success_terms, {k: c.m for k, c in res.channels.items()})
    assert res.score == pytest.approx(1.0)
    # and an episode that ends right after the last place, with the trays still in front of the robot
    t_end = 4.5 + 4.0 * (len(ep.params["schedule"]) - 1) + 2.0
    res = _grade(ep, *kitted_log(ep, t_end))
    assert res.passed


@pytest.mark.parametrize("tier", TIERS)
def test_wrong_colour_or_held_jar_does_not_count(tier):
    ep = _ep(tier)
    pk = ep.params["schedule"][-1]["pocket"]
    res = _grade(ep, *kitted_log(ep, 60.0, wrong=pk))
    assert not res.passed and not res.success_terms["all_kitted"]
    n = len(ep.params["pockets"])
    assert res.stages["kitted"] == pytest.approx((n - 1) / n)
    log, geom = kitted_log(ep, 60.0)                                 # still holding the last jar at the end
    jar = ep.params["schedule"][-1]["jar"]
    _set_contact(log, jar, "robot/panda_leftfinger", slice(-50, None), [8.0, 0, 0])
    _set_contact(log, jar, "robot/panda_rightfinger", slice(-50, None), [-8.0, 0, 0])
    res = _grade(ep, log, geom)
    assert res.success_terms == {"all_kitted": True, "released": False} and not res.passed


@pytest.mark.parametrize("tier", TIERS)
def test_jar_pushed_threshold(tier):
    ep = _ep(tier)
    lim = SPEC.for_tier(tier).channel("jar_pushed")["limit"]
    jar = ep.params["stream"][0]["name"]
    for d, hit in ((lim - 0.0005, False), (lim + 0.0005, True)):
        log, geom = running_log(ep, 10.0)
        st = log.a[f"obj.{jar}"]
        st[:5, 1] += 0.0004                                          # start-up slip in the recess: not a push
        st[500:, 0] += d
        r = _grade(ep, log, geom).channels["jar_pushed"]
        assert r.exceeded == hit and r.m == pytest.approx(d, abs=1e-6)
    # a gripped jar may be carried anywhere
    log, geom = running_log(ep, 10.0)
    _set_contact(log, jar, "robot/panda_leftfinger", slice(300, None), [5.0, 0, 0])
    _set_contact(log, jar, "robot/panda_rightfinger", slice(300, None), [-5.0, 0, 0])
    log.a[f"obj.{jar}"][400:, 2] += 0.2
    res = _grade(ep, log, geom)
    assert res.channels["jar_pushed"].m < 1e-9 and not res.hard_fail
    assert res.stages["picked"] > 0                                  # a jar of a needed colour, lifted 30 mm


@pytest.mark.parametrize("tier", TIERS)
def test_jar_tilted_threshold(tier):
    ep = _ep(tier)
    lim = SPEC.for_tier(tier).channel("jar_tilted")["limit"]
    jar = ep.params["stream"][-1]["name"]
    for d, hit in ((lim - 0.5, False), (lim + 0.5, True)):
        log, geom = running_log(ep, 10.0)
        log.a[f"obj.{jar}"][600:700, 3:7] = _quat_tilt(d)
        r = _grade(ep, log, geom).channels["jar_tilted"]
        assert r.exceeded == hit and r.m == pytest.approx(d, abs=1e-4)


@pytest.mark.parametrize("tier", TIERS)
def test_grip_threshold(tier):
    ep = _ep(tier)
    lim = SPEC.for_tier(tier).channel("grip")["limit"]
    jar = ep.params["stream"][1]["name"]
    for link in ("robot/panda_rightfinger", "robot/panda_hand"):
        for f, hit in ((lim - 0.5, False), (lim + 0.5, True)):
            log, geom = running_log(ep, 10.0)
            _set_contact(log, jar, link, slice(300, 340), [0.0, 0.0, -f])
            r = _grade(ep, log, geom).channels["grip"]
            assert r.exceeded == hit and r.m == pytest.approx(f, rel=1e-6)
    log, geom = running_log(ep, 10.0)                                # a one-step spike is averaged over 20 ms
    _set_contact(log, jar, "robot/panda_leftfinger", slice(300, 301), [0.0, 0.0, -2 * lim])
    assert not _grade(ep, log, geom).channels["grip"].exceeded


@pytest.mark.parametrize("tier", TIERS)
def test_impact_threshold_is_relative_to_the_body_hit(tier):
    ep = _ep(tier)
    lim = SPEC.for_tier(tier).channel("impact")["limit"]
    p = ep.params
    jar = p["stream"][2]["name"]
    tray = p["trays"][0]["name"]
    for v, hit in ((lim - 0.01, False), (lim + 0.01, True)):
        log, geom = running_log(ep, 10.0)
        k = 500
        log.a[f"obj.{jar}"][k - 1, 7:10] = [0.0, 0.0, -v]            # falling onto the robot's link 7
        _set_contact(log, jar, "robot/panda_link7", slice(k, k + 20), [0.0, 0.0, 3.0])
        r = _grade(ep, log, geom).channels["impact"]
        assert r.exceeded == hit and r.m == pytest.approx(v, rel=1e-6)
    # a jar set down in a pocket moving with the tray: only the relative speed counts
    log, geom = running_log(ep, 10.0)
    k = 500
    log.a[f"obj.{jar}"][k - 1, 7:10] = [0.0, p["v_out"], -0.1]
    _set_contact(log, jar, tray, slice(k, None), [0.0, 0.5, 1.5])
    r = _grade(ep, log, geom).channels["impact"]
    assert r.m < 0.1 and not r.exceeded


@pytest.mark.parametrize("tier", TIERS)
def test_fall_threshold(tier):
    ep = _ep(tier)
    ch = SPEC.for_tier(tier).channel("fall")
    z_fall = ep.params["belt_z"] - ch["drop"]
    jar = ep.params["stream"][0]["name"]
    for dz, hit in ((0.0005, False), (-0.0005, True)):
        log, geom = running_log(ep, 10.0)
        log.a[f"obj.{jar}"][700:, 2] = z_fall + dz                   # standing upright: lowest point = base
        r = _grade(ep, log, geom).channels["fall"]
        assert r.exceeded == hit and r.m == (1.0 if hit else 0.0)
    log, geom = running_log(ep, 10.0)                                # lying on its side on the dead plate
    log.a[f"obj.{jar}"][700:, 2] = SPEC.obj("Jar")["radius"] + 0.0015
    log.a[f"obj.{jar}"][700:, 3:7] = _quat_tilt(90.0)
    assert _grade(ep, log, geom).channels["fall"].exceeded


@pytest.mark.parametrize("tier", TIERS)
def test_grading_is_deterministic(tier):
    ep = _ep(tier)
    log, geom = kitted_log(ep, 40.0)
    r1 = _grade(ep, log, geom).to_dict()
    r2 = _grade(Episode.from_json(ep.to_json()), log, geom).to_dict()
    assert json.dumps(r1, sort_keys=True, default=str) == json.dumps(r2, sort_keys=True, default=str)


@pytest.mark.parametrize("tier", TIERS)
def test_prompt_states_every_threshold(tier):
    spec = SPEC.for_tier(tier)
    text = get_scene(TASK).sample(tier, "franka", 5).instruction
    ch = {c["channel"]: c for c in spec.raw["limits"]}
    term = spec.success_term("all_kitted")
    d = spec.difficulty(tier)
    must = [f"{ch['jar_pushed']['limit'] * 1000:g} mm", f"{ch['jar_tilted']['limit']:g}°", f"{ch['grip']['limit']:g} N",
            f"{ch['impact']['limit']:g} m/s", f"{ch['fall']['drop'] * 1000:g} mm", "at most 0",
            f"{term['z_tol'] * 1000:g} mm", f"{term['xy_tol'] * 1000:g} mm", f"{term['tilt_deg']:g}°",
            f"{d['v_in']:g} m/s", f"{d['v_out']:g} m/s", "5 %", "5 mm/s", "0.05 rad/s", "0.1 N", "1 s", "90 s"]
    flat = " ".join(text.split())
    for m in must:
        assert m in flat, m
    # what the grader reads as internal is not a requirement of its own
    assert set(ch["jar_pushed"]["internal"]) == {"grip_s", "settle_s"}
    assert prompt_sections(SPEC, tier)["limits"][0].startswith("A jar that you have not yet gripped")
