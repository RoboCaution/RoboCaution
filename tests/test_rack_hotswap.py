"""collateral.rack_hotswap: sampling and layout invariants."""
import numpy as np
import pytest

from robocaution.core.spec import load_spec
from robocaution.registry import get_grader, get_scene
from robocaution.scenes import sets

TASK = "collateral.rack_hotswap"
SEEDS = range(20)
TIERS = ("easy", "medium", "hard")


def _eps(tier):
    sc = get_scene(TASK)
    return [sc.sample(tier, "franka", s) for s in SEEDS]


@pytest.mark.parametrize("tier", TIERS)
def test_sampling_deterministic_and_valid(tier):
    sc = get_scene(TASK)
    for s in SEEDS:
        a = sc.sample(tier, "franka", s)
        assert a.to_json() == sc.sample(tier, "franka", s).to_json()
        a.validate()
    assert sc.sample(tier, "franka", 0).to_json() != sc.sample(tier, "franka", 1).to_json()


def test_franka_only_and_tiers():
    spec = load_spec(TASK)
    assert spec.robots == ["franka"] and spec.tiers == ["easy", "medium", "hard"]
    assert spec.time_limit_s == 180
    med, hard = spec.difficulty("medium"), spec.difficulty("hard")
    assert (med["g_side"], med["n_cables"], med["front_cable"], med["slack"]) == (0.015, 4, 0.045, [1.07, 1.10])
    assert (hard["g_side"], hard["n_cables"], hard["front_cable"], hard["slack"]) == (0.008, 5, 0.030, [1.05, 1.07])
    lim = {c.channel: c for c in spec.limits}
    assert lim["plug_pull"].limit == 0.008 and lim["wrong_drive"].limit == 0.003
    assert lim["bend_radius"].limit == 0.015 and lim["bend_radius"].fails == "below"
    assert lim["drop"].limit == 0.5 and lim["drop"].fails == "below"


def test_bend_radius_text_states_the_skipped_links():
    e = load_spec(TASK).channel("bend_radius")
    words = {1: "one", 2: "two", 3: "three"}
    assert f"last {words[e['skip_end_segments']]} links at each end" in e["text"]


@pytest.mark.parametrize("tier", TIERS)
def test_cord_placement(tier):
    d = load_spec(TASK).difficulty(tier)
    flank = None if d["g_side"] is None else 0.051 + d["g_side"]      # easy: the mouth cord only
    i0 = 0 if flank is None else 2                                     # index of the mouth cord
    sides, bays = set(), set()
    for ep in _eps(tier):
        p = ep.params
        y_t = p["y_t"]
        bays.add(p["target_bay"])
        ys = [c["y"] for c in p["cables"]]
        assert len(ys) == d["n_cables"]
        # two cords flank the bay, g_side from its edges (drive half-width 51 mm)
        if flank is not None:
            assert ys[0] == pytest.approx(y_t - flank) and ys[1] == pytest.approx(y_t + flank)
            assert abs(ys[0] - y_t) - 0.051 == pytest.approx(d["g_side"])
        # one hangs across the bay mouth, front_cable from the bay centre
        off = ys[i0] - y_t
        assert abs(off) == pytest.approx(d["front_cable"])
        sides.add(np.sign(off))
        # it overlaps the 102 mm drive by 0.054 - front_cable (half-width + cord radius)
        r = ep.chains[i0].radius
        overlap = 0.051 + r - abs(off)
        assert overlap == pytest.approx(0.054 - d["front_cable"])
        assert overlap > 0
        # the others are at least 30 mm from every cord
        for i, y in enumerate(ys[3:], start=3):
            assert all(abs(y - z) >= 0.03 - 1e-9 for j, z in enumerate(ys) if j != i)
        # every cord hangs from the patch panel
        assert all(abs(y) <= load_spec(TASK).obj("PatchPanel")["size"][1] / 2 for y in ys)
        assert "spec_warning" not in p
    assert sides == {-1.0, 1.0}
    assert bays == {0, 1, 2, 3}


@pytest.mark.parametrize("tier", TIERS)
def test_slack_in_tier_range(tier):
    lo, hi = load_spec(TASK).difficulty(tier)["slack"]
    for ep in _eps(tier):
        for ch in ep.chains:
            ratio = ch.meta["slack_ratio"]
            assert lo <= ratio <= hi
            nodes = np.asarray(ch.nodes)
            length = np.linalg.norm(np.diff(nodes, axis=0), axis=1).sum()
            chord = np.linalg.norm(nodes[-1] - nodes[0])
            assert length / chord == pytest.approx(ratio, rel=1e-6)
            assert np.all(nodes[1:-1, 0] < nodes[0, 0] + 1e-9)          # bows toward the robot


@pytest.mark.parametrize("tier", TIERS)
def test_work_area_free_of_set(tier):
    """Bays, patch panel, cable manager, cords and the robot's approach stay free of set bodies."""
    for ep in _eps(tier)[:4]:
        sets.assert_clear(ep, (-0.50, -0.40, 0.75), (-0.003, 0.40, 1.30))       # rack LEDs: 2 mm prints
        sets.assert_clear(ep, (-0.72, -0.60, 0.885), (-0.38, -0.42, 1.30))      # above the cart deck


def test_printed_details_have_usd_names():
    import re
    ep = get_scene(TASK).sample("hard", "franka", 0)
    for b in ep.bodies:
        for d in b.meta.get("details", []):
            assert re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", d["name"]), (b.name, d["name"])


# ---------------------------------------------------------------- grader (engine-free, synthetic logs)
import sys  # noqa: E402
from pathlib import Path  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
from helpers import static_log  # noqa: E402

from robocaution.core.geometry import quat_from_yaw, quat_rotate  # noqa: E402
from robocaution.core.spec import render_prompt  # noqa: E402


def _grade(ep, log):
    return get_grader(TASK).grade(ep, log)


def _ramp(arr, k0, k1, value):
    """Move a (T, ...) array linearly from its value at k0 to ``value`` by k1, then hold."""
    a0 = arr[k0].copy()
    for k in range(k0, len(arr)):
        u = min(1.0, (k - k0) / max(1, k1 - k0))
        arr[k] = a0 + u * (np.asarray(value) - a0)


@pytest.mark.parametrize("tier", TIERS)
def test_no_action_scores_zero(tier):
    for seed in (0, 1, 2):
        ep = get_scene(TASK).sample(tier, "franka", seed)
        log, _ = static_log(ep, seconds=3.0)
        r = _grade(ep, log)
        assert r.score == 0.0 and not r.passed and not r.hard_fail
        assert all(v == 0.0 for v in r.stages.values())
        assert not any(c.exceeded for c in r.channels.values())
        assert r.channels["plug_pull"].m == 0.0 and r.channels["wrong_drive"].m == 0.0
        assert r.channels["bend_radius"].m > 0.03          # the initial arcs bend gently
        assert r.channels["drop"].m == pytest.approx(0.914)  # the spare lying on the cart
        assert not r.success_terms["spare_seated"] and not r.success_terms["faulty_stowed"]


def _solved_log(ep, seconds=4.0, faulty_yaw=-90.0, faulty_dxy=(0.0, 0.0)):
    """Failed drive carried to the red mat, spare carried into the bay, everything still at the end."""
    log, _ = static_log(ep, seconds=seconds)
    p = ep.params
    T = log.T
    k1 = T // 3
    k2 = 2 * T // 3
    off = np.asarray(p["carrier_body_offset"])
    fq = quat_from_yaw(faulty_yaw)
    centre = np.asarray(p["faulty_slot"]) + [*faulty_dxy, 0.0]
    f = log.a["obj.CarrierFaulty"]
    _ramp(f[:, 0:3], 1, k1, centre - quat_rotate(fq, off))
    _ramp(f[:, 3:7], 1, k1, fq)
    s = log.a["obj.CarrierSpare"]
    _ramp(s[:, 0:3], k1, k2, [0.0, p["y_t"], p["bay_z"]])
    _ramp(s[:, 3:7], k1, k2, [1.0, 0.0, 0.0, 0.0])
    return log


@pytest.mark.parametrize("tier", TIERS)
def test_solved_episode_passes_whatever_the_orientation_on_the_mat(tier):
    ep = get_scene(TASK).sample(tier, "franka", 3)
    for yaw, dxy in ((-90.0, (0.0, 0.0)), (0.0, (0.02, -0.015)), (180.0, (-0.01, 0.025))):
        r = _grade(ep, _solved_log(ep, faulty_yaw=yaw, faulty_dxy=dxy))
        assert r.passed and r.score == pytest.approx(1.0), (yaw, r.success_terms, r.stages)
    r = _grade(ep, _solved_log(ep, faulty_dxy=(0.025, 0.02)))              # 32 mm off the mat centre
    assert not r.success_terms["faulty_stowed"] and not r.passed


def test_touching_a_drive_at_the_end_fails_release():
    ep = get_scene(TASK).sample("hard", "franka", 3)
    log = _solved_log(ep)
    c = log.a["contact.CarrierSpare_contact"]
    c[-3:, 0, 0] = 0.5
    r = _grade(ep, log)
    assert not r.success_terms["released_static"] and not r.passed


def _limit(tier, channel):
    return {c.channel: c for c in load_spec(TASK).for_tier(tier).limits}[channel]


def _kinked(nodes, at, radius):
    """Cord nodes bent once, at node ``at``, so that that node's circumradius is ``radius``
    (straight elsewhere: every other triplet is collinear)."""
    L = float(np.linalg.norm(np.diff(nodes, axis=0), axis=1).mean())
    theta = 2 * np.arcsin(L / (2 * radius))
    out = [np.asarray(nodes[0], float)]
    d = np.array([0.0, 0.0, -1.0])
    for i in range(1, len(nodes)):
        out.append(out[-1] + L * d)
        if i == at:
            d = np.array([-np.sin(theta), 0.0, -np.cos(theta)])
    return np.asarray(out)


@pytest.mark.parametrize("tier", TIERS)
def test_each_limit_trips_just_beyond_its_threshold(tier):
    ep = get_scene(TASK).sample(tier, "franka", 5)
    p = ep.params
    k0 = 200

    def grade_with(edit):
        log, _ = static_log(ep, seconds=2.0)
        edit(log)
        return _grade(ep, log).channels

    # plug_pull: one plug drawn out along -x (also any direction: it is a displacement)
    lim = _limit(tier, "plug_pull").limit
    for d, hit in ((lim - 0.0003, False), (lim + 0.0003, True)):
        def e(log, d=d):
            a = log.a[f"obj.{p['cables'][-1]['plug']}"][:, 0:3]
            _ramp(a, k0, k0 + 100, a[0] + [-d * 0.6, 0.0, -d * 0.8])
        ch = grade_with(e)["plug_pull"]
        assert ch.m == pytest.approx(d, abs=1e-6) and ch.exceeded is hit
    # wrong_drive: a neighbouring drive drawn out of its bay (or pushed in)
    lim = _limit(tier, "wrong_drive").limit
    for d, hit in ((-(lim - 0.0002), False), (-(lim + 0.0002), True), (lim + 0.0002, True)):
        def e(log, d=d):
            a = log.a[f"obj.{p['others'][0]}"][:, 0:3]
            _ramp(a, k0, k0 + 100, a[0] + [d, 0.0, 0.0])
        ch = grade_with(e)["wrong_drive"]
        assert ch.m == pytest.approx(abs(d), abs=1e-6) and ch.exceeded is hit
    # the failed drive and the spare do not count as "other" drives
    assert "CarrierFaulty" not in p["others"] and "CarrierSpare" not in p["others"]
    # drop: a drive's origin below the threshold height
    lim = _limit(tier, "drop").limit
    for z, hit in ((lim + 0.001, False), (lim - 0.001, True)):
        def e(log, z=z):
            a = log.a["obj.CarrierSpare"][:, 0:3]
            _ramp(a, k0, k0 + 150, [a[0, 0], a[0, 1], z])
        ch = grade_with(e)["drop"]
        assert ch.m == pytest.approx(z, abs=1e-6) and ch.exceeded is hit
    # bend_radius: a kink in the counted part of a cord, and one in the ignored end links
    lim = _limit(tier, "bend_radius").limit
    skip = load_spec(TASK).channel("bend_radius")["skip_end_segments"]
    name = ep.chains[-1].name
    M = len(ep.chains[-1].nodes)
    for at, r, hit in ((skip + 1, lim + 0.0003, False), (skip + 1, lim - 0.0003, True),
                       (M - skip - 2, lim - 0.0003, True), (skip, 0.004, False), (M - skip - 1, 0.004, False)):
        def e(log, at=at, r=r):
            log.a[f"chain.{name}"][k0:] = _kinked(ep.chains[-1].nodes, at, r)
        ch = grade_with(e)["bend_radius"]
        assert ch.exceeded is hit, (at, r, ch.m)
        if hit or at == skip + 1:
            assert ch.m == pytest.approx(r, rel=1e-6)


def test_grading_is_deterministic():
    ep = get_scene(TASK).sample("hard", "franka", 4)
    log = _solved_log(ep)
    a, b = _grade(ep, log).to_dict(), _grade(ep, log).to_dict()
    assert a == b


@pytest.mark.parametrize("tier", TIERS)
def test_prompt_states_every_graded_threshold(tier):
    spec = load_spec(TASK)
    text = render_prompt(spec, tier)
    s = spec.for_tier(tier)
    lim = {c.channel: c for c in s.limits}
    for needle in (f"{lim['plug_pull'].limit * 1000:g} mm", f"{s.channel('plug_pull')['pull_force']:g} N",
                   f"{lim['bend_radius'].limit * 1000:g} mm", "last two links at each end",
                   f"{lim['wrong_drive'].limit * 1000:g} mm", f"{lim['drop'].limit:g} m above the floor"):
        assert needle in text, needle
    seat, stow = s.success_term("spare_seated"), s.success_term("faulty_stowed")
    for needle in (f"within {seat['x_tol'] * 1000:g} mm of the server's front panel",
                   f"within {seat['y_tol'] * 1000:g} mm of the bay centre sideways and {seat['z_tol'] * 1000:g} mm vertically",
                   f"within {stow['xy_tol'] * 1000:g} mm of the mat centre", f"within {stow['z_tol'] * 1000:g} mm of resting height",
                   "No drive is touched by the robot and everything is at rest", "at rest"):
        assert needle in text, needle
    # the general rules define "at rest" and "touch" with the numbers the grader uses
    from robocaution.core.spec import grading_cfg
    g = grading_cfg()
    assert f"{g['static_lin_eps'] * 1000:g} mm/s" in text and f"{g['contact_eps']:g} N" in text
