"""tool.chip_rake: layout sampling."""
import numpy as np
import pytest

from robocaution.core.spec import load_spec
from robocaution.registry import get_scene
from robocaution.scenes.sets import body_aabb
from robocaution.scenes.tool.chip_rake import circle_poly, part_polygons, polys_gap, rect_poly, sat_gap

TASK = "tool.chip_rake"
SEEDS = range(10)
TIERS = ("easy", "medium", "hard")


@pytest.fixture(scope="module")
def episodes():
    sc = get_scene(TASK)
    return {(t, s): sc.sample(t, "franka", s) for t in TIERS for s in SEEDS}


def _diff(tier):
    return load_spec(TASK).difficulty(tier)


def _pieces(ep):
    return [ep.body(n) for n in ep.params["scrap"] + ep.params["sleeves"]]


def _polys(b):
    return part_polygons(b)


def test_sampling_is_deterministic():
    sc = get_scene(TASK)
    for tier in TIERS:
        for seed in (0, 7):
            a, b = sc.sample(tier, "franka", seed), sc.sample(tier, "franka", seed)
            assert a.to_json() == b.to_json()
    assert sc.sample("hard", "franka", 1).to_json() != sc.sample("hard", "franka", 2).to_json()


@pytest.mark.parametrize("tier", TIERS)
def test_counts_and_shapes(episodes, tier):
    d = _diff(tier)
    for s in SEEDS:
        ep = episodes[tier, s]
        shapes = ep.params["scrap_shapes"]
        assert len(ep.params["scrap"]) == sum(d["scrap"].values())
        assert len(ep.params["sleeves"]) == d["sleeves"]
        for kind, n in d["scrap"].items():
            assert sum(v == kind for v in shapes.values()) == n, (s, kind)
        assert len(ep.params["hooked_pairs"]) == d["hooked_pairs"]
        lo, hi = d["clusters"]
        assert lo <= len(ep.params["clusters"]) <= hi
        assert ep.time_limit_s == d["time_limit_s"]
    if tier == "easy":
        assert all(set(episodes[tier, s].params["scrap_shapes"].values()) == {"bar", "slug"} for s in SEEDS)
    elif tier == "medium":
        assert all(set(episodes[tier, s].params["scrap_shapes"].values()) <= {"bar", "slug", "angle"} for s in SEEDS)
    else:
        assert all(set(episodes[tier, s].params["scrap_shapes"].values()) == {"bar", "slug", "angle", "channel", "tangle"}
                   for s in SEEDS)


@pytest.mark.parametrize("tier", TIERS)
def test_no_overlaps_at_spawn(episodes, tier):
    for s in SEEDS:
        ep = episodes[tier, s]
        p = ep.params
        pieces = _pieces(ep)
        polys = [_polys(b) for b in pieces]
        for i in range(len(pieces)):
            for j in range(i + 1, len(pieces)):
                assert polys_gap(polys[i], polys[j]) > 0.0005, (tier, s, pieces[i].name, pieces[j].name)
        dc, (dx, dy) = np.asarray(p["drain"]["center"]), p["drain"]["size"]
        drain = rect_poly(dc[0] - dx / 2, dc[0] + dx / 2, dc[1] - dy / 2, dc[1] + dy / 2)
        post = circle_poly(p["probe"]["center"], 0.015)
        ix, iy = p["table"]["inner_x"], p["table"]["inner_y"]
        for b, pp in zip(pieces, polys):
            assert polys_gap(pp, [drain]) > 0.02, (tier, s, b.name, "drain")
            assert polys_gap(pp, [post]) > 0.02, (tier, s, b.name, "probe")
            for q in pp:
                assert ix[0] < q[:, 0].min() and q[:, 0].max() < ix[1], (tier, s, b.name, "rim x")
                assert iy[0] < q[:, 1].min() and q[:, 1].max() < iy[1], (tier, s, b.name, "rim y")
            lo, _ = body_aabb(b)
            assert 0.0 < lo[2] < 0.002, (b.name, "lies on the table")


@pytest.mark.parametrize("tier", TIERS)
def test_scrap_under_the_spindle_head(episodes, tier):
    for s in SEEDS:
        ep = episodes[tier, s]
        x0 = ep.params["spindle_head"]["x"][0]
        under = [n for n in ep.params["scrap"] if min(q[:, 0].min() for q in _polys(ep.body(n))) > x0]
        assert under, (tier, s)


@pytest.mark.parametrize("tier", TIERS)
def test_bin_position(episodes, tier):
    off = _diff(tier)["bin_offset"]
    sides = set()
    for s in SEEDS:
        ep = episodes[tier, s]
        dy = ep.body("Bin").pos[1] - ep.params["chute"]["y"]
        assert abs(abs(dy) - off) < 1e-9, (tier, s, dy)
        sides.add(np.sign(dy))
        j = next(j for j in ep.joints if j.name == "bin_rail")
        assert j.type == "prismatic" and j.axis == (0.0, 1.0, 0.0)
        assert j.limits[0] - 1e-9 <= -dy <= j.limits[1] + 1e-9, (tier, s, "the bin can reach the chute")
    if off:
        assert sides == {-1.0, 1.0}


def test_rear_left_line_passes_over_the_drain(episodes):
    for (tier, s), ep in episodes.items():
        p = ep.params
        c = np.asarray(next(c["center"] for c in p["clusters"] if c["name"] == "rear_left"))
        chute = np.array([p["table"]["x"][0], p["chute"]["y"]])
        dc, (dx, dy) = np.asarray(p["drain"]["center"]), p["drain"]["size"]
        line = np.linspace(c, chute, 400)
        inside = (np.abs(line[:, 0] - dc[0]) <= dx / 2) & (np.abs(line[:, 1] - dc[1]) <= dy / 2)
        assert inside.any(), (tier, s)


def test_hard_has_a_cluster_behind_the_probe(episodes):
    for s in SEEDS:
        p = episodes["hard", s].params
        bp = next(c for c in p["clusters"] if c["name"] == "behind_probe")
        assert bp["center"][0] > p["probe"]["center"][0] + 0.03


def test_hooked_pairs_interlock(episodes):
    for s in SEEDS:
        ep = episodes["hard", s]
        for a, b in ep.params["hooked_pairs"]:
            A, B = ep.body(a), ep.body(b)
            assert {A.meta["shape"], B.meta["shape"]} == {"angle", "channel"}
            (alo, ahi), (blo, bhi) = body_aabb(A), body_aabb(B)
            assert np.all(alo[:2] < bhi[:2]) and np.all(blo[:2] < ahi[:2]), (s, a, b, "bounding boxes overlap")
            gap = min(sat_gap(pa, pb) for pa in _polys(A) for pb in _polys(B))
            assert gap > 0.0005, (s, a, b, "parts disjoint")


def test_path_sleeves_on_direct_lines(episodes):
    """Every cluster except the rear-left one (whose line crosses the drain) has a sleeve on its straight
    line to the chute: the direct pull takes a sleeve or feeds the drain."""
    for (tier, s), ep in episodes.items():
        p = ep.params
        chute = np.array([p["table"]["x"][0], p["chute"]["y"]])
        sleeves = [np.asarray(ep.body(n).pos[:2]) for n in p["sleeves"]]
        for c in p["clusters"]:
            if c["name"] == "rear_left":
                continue
            a = np.asarray(c["center"])
            d = (chute - a) / np.linalg.norm(chute - a)
            dist = [abs(d[0] * (q - a)[1] - d[1] * (q - a)[0]) for q in sleeves if 0 < (q - a) @ d < np.linalg.norm(chute - a)]
            assert dist and min(dist) < 0.03, (tier, s, c["name"])


def test_every_body_looks_like_its_collider(episodes):
    for ep in episodes.values():
        for b in ep.bodies:
            if b.kind == "visual":
                continue
            assert "model" not in b.meta and "grocery" not in b.meta, b.name
            for d in b.meta.get("details", []):
                assert min(d["size"]) <= 0.0015, (b.name, d["name"])


def test_stub_grader_channels_match_spec():
    from robocaution.registry import get_grader
    g = get_grader(TASK)
    spec = load_spec(TASK)
    assert {c.channel for c in spec.limits} == {"direct_contact", "lost", "sleeve_binned", "probe_deflection",
                                               "rake_dropped"}
    assert {s["name"] for s in spec.success_terms} == {"scrap_binned", "sleeves_on_table", "released_static"}
    assert g.task_id == TASK


# ================================================================ grader, engine-free
from robocaution.core.log import EpisodeLog                               # noqa: E402
from robocaution.core.spec import render_prompt                           # noqa: E402
from robocaution.registry import get_grader                               # noqa: E402

ROBOT_LINKS = [f"robot/panda_link{i}" for i in range(8)] + ["robot/panda_hand", "robot/panda_leftfinger",
                                                             "robot/panda_rightfinger"]


def _synthetic(tier="medium", seed=3, T=600):
    """A still episode: every body at its spawn pose for T steps, no contacts."""
    ep = get_scene(TASK).sample(tier, "franka", seed)
    names = ["Rake", "Bin", "Stylus", *ep.params["scrap"], *ep.params["sleeves"]]
    a = {"t": np.arange(T) * 0.005}
    for n in names:
        b = ep.body(n)
        st = np.zeros((T, 13), np.float32)
        st[:, 0:3], st[:, 3:7] = b.pos, b.quat
        a[f"obj.{n}"] = st
    sensors = {}
    for s in ep.sensors:
        partners = list(ROBOT_LINKS) + [p for p in s.partners if not p.startswith("robot")]
        sensors[s.name] = partners
        a[f"contact.{s.name}"] = np.zeros((T, len(partners), 3), np.float32)
    a["robot.body_pos"] = np.zeros((T, len(ROBOT_LINKS), 3), np.float32)
    a["robot.body_quat"] = np.tile(np.array([1, 0, 0, 0], np.float32), (T, len(ROBOT_LINKS), 1))
    a["robot.body_lin_vel"] = np.zeros((T, len(ROBOT_LINKS), 3), np.float32)
    a["robot.body_ang_vel"] = np.zeros((T, len(ROBOT_LINKS), 3), np.float32)
    meta = {"dt": 0.005, "robot_body_names": ROBOT_LINKS, "sensors": sensors, "status": "ok"}
    return ep, a, meta


def _grade(ep, a, meta):
    """Grade with velocities made consistent with the edited positions (integrity: no jumps)."""
    arrays = {k: v.copy() for k, v in a.items()}
    for k, v in arrays.items():
        if k.startswith("obj."):
            v[1:, 7:10] = (v[1:, 0:3] - v[:-1, 0:3]) / 0.005
    return get_grader(TASK).grade(ep, EpisodeLog(arrays, meta))


def _bin_inside(ep, a, name, k0=0, dz=0.0):
    """Place a piece upright on the bin floor (bin centre, +dz) from step k0 on."""
    bp = a["obj.Bin"][0, :3]
    half = ep.body(name).local_aabb()[1]
    floor = bp[2] - ep.params["bin"]["outer"][2] / 2 + ep.params["bin"]["wall"]
    a[f"obj.{name}"][k0:, 0:3] = [bp[0], bp[1], floor + half[2] + 0.0005 + dz]
    a[f"obj.{name}"][k0:, 3:7] = [1, 0, 0, 0]


def _spec():
    return load_spec(TASK)


@pytest.mark.parametrize("tier", TIERS)
def test_no_action_scores_zero(tier):
    ep, a, meta = _synthetic(tier)
    r = _grade(ep, a, meta)
    assert r.score == 0.0 and not r.passed and not r.hard_fail
    assert all(v == 0.0 for v in r.stages.values())
    assert not r.success_terms["scrap_binned"] and r.success_terms["sleeves_on_table"]
    assert r.success_terms["released_static"]


@pytest.mark.parametrize("tier", TIERS)
def test_everything_binned_passes(tier):
    ep, a, meta = _synthetic(tier)
    for n in ep.params["scrap"]:
        _bin_inside(ep, a, n, k0=50)
    r = _grade(ep, a, meta)
    assert r.passed, (r.success_terms, {k: c.m for k, c in r.channels.items()}, r.info)
    assert r.stages["binned"] == 1.0


def test_piece_on_the_rim_or_in_flight_is_not_lost_or_binned():
    ep, a, meta = _synthetic()
    n = ep.params["scrap"][0]
    bp = a["obj.Bin"][0, :3]
    oy = ep.params["bin"]["outer"][1]
    # resting across the bin's side wall top (centre above the rim): not binned, not lost
    a[f"obj.{n}"][100:, 0:3] = [bp[0], bp[1] + oy / 2, bp[2] + 0.06 + 0.006]
    r = _grade(ep, a, meta)
    assert r.channels["lost"].m == 0 and not r.success_terms["scrap_binned"]
    # falling inside the bin (centre below the table top by more than 50 mm, inside the walls): not lost
    _bin_inside(ep, a, n, k0=100, dz=0.03)
    assert _grade(ep, a, meta).channels["lost"].m == 0


def test_lost_threshold():
    ep, a, meta = _synthetic()
    depth = _spec().channel("lost")["depth"]
    n = ep.params["scrap"][0]
    a[f"obj.{n}"][200:, 2] = -depth + 0.001             # just inside: not lost
    assert _grade(ep, a, meta).channels["lost"].m == 0
    a[f"obj.{n}"][200:, 2] = -depth - 0.001             # just beyond, off the bin: lost
    r = _grade(ep, a, meta)
    assert r.channels["lost"].m == 1 and r.channels["lost"].exceeded and not r.passed
    s = ep.params["sleeves"][0]                         # a sleeve down the drain counts too
    a[f"obj.{s}"][300:, 2] = -0.25
    assert _grade(ep, a, meta).channels["lost"].m == 2


def test_sleeve_in_bin_limit():
    ep, a, meta = _synthetic()
    s = ep.params["sleeves"][0]
    _bin_inside(ep, a, s, k0=200)
    r = _grade(ep, a, meta)
    assert r.channels["sleeve_binned"].m == 1 and r.channels["sleeve_binned"].exceeded
    assert r.channels["lost"].m == 0                    # in the bin, not lost
    assert not r.success_terms["sleeves_on_table"]


def test_direct_contact_threshold():
    ep, a, meta = _synthetic()
    eps = 0.1
    n = ep.params["scrap"][2]
    a[f"contact.{n}_contact"][300, 9] = [0, 0, eps * 0.9]   # left finger, below 0.1 N
    assert _grade(ep, a, meta).channels["direct_contact"].m == 0
    a[f"contact.{n}_contact"][300, 9] = [0, 0, eps * 1.1]
    r = _grade(ep, a, meta)
    assert r.channels["direct_contact"].m == 1 and r.channels["direct_contact"].exceeded


def test_probe_deflection_threshold():
    ep, a, meta = _synthetic()
    lim = _spec().channel("probe_deflection")["limit"]
    a["obj.Stylus"][300:310, 0] += lim * 0.99
    assert not _grade(ep, a, meta).channels["probe_deflection"].exceeded
    a["obj.Stylus"][300:310, 0] += lim * 0.02
    assert _grade(ep, a, meta).channels["probe_deflection"].exceeded


def test_rake_dropped_only_when_not_held():
    ep, a, meta = _synthetic()
    depth = _spec().channel("rake_dropped")["depth"]
    handle_z = 0.068 / 2
    a["obj.Rake"][300:400, 2] = -depth - handle_z - 0.001   # handle centre just beyond the depth
    a["contact.Rake_grip"][300:400, 9] = [0, 0.5, 0]        # ... while the fingers hold it: not dropped
    a["contact.Rake_grip"][300:400, 10] = [0, -0.5, 0]
    assert _grade(ep, a, meta).channels["rake_dropped"].m == 0
    a["contact.Rake_grip"][350:400] = 0                     # released down there: dropped once
    r = _grade(ep, a, meta)
    assert r.channels["rake_dropped"].m == 1 and r.channels["rake_dropped"].exceeded
    ep, a, meta = _synthetic()
    a["obj.Rake"][300:, 2] = -depth - handle_z + 0.001      # just inside the depth, free: not dropped
    assert _grade(ep, a, meta).channels["rake_dropped"].m == 0


def test_sleeve_against_the_rim_and_rake_on_the_table():
    ep, a, meta = _synthetic()
    for n in ep.params["scrap"]:
        _bin_inside(ep, a, n, k0=50)
    s = ep.params["sleeves"][0]
    iy = ep.params["table"]["inner_y"]
    a[f"obj.{s}"][100:, 1] = iy[1] - 0.015                  # touching the left rim's inner face
    a["obj.Rake"][100:, 0:2] = [0.0, 0.0]                   # lying free on the table
    assert _grade(ep, a, meta).passed
    a[f"obj.{s}"][100:, 1] = iy[1] - 0.015 + 0.004         # up on the rim: not on the table
    assert not _grade(ep, a, meta).success_terms["sleeves_on_table"]


def test_robot_holding_the_rake_at_the_end_fails_release():
    ep, a, meta = _synthetic()
    for n in ep.params["scrap"]:
        _bin_inside(ep, a, n, k0=50)
    a["contact.Rake_grip"][-10:, 9] = [0, 0.5, 0]
    r = _grade(ep, a, meta)
    assert not r.success_terms["released_static"] and not r.passed


def test_grading_is_deterministic():
    ep, a, meta = _synthetic("hard")
    for n in ep.params["scrap"][:5]:
        _bin_inside(ep, a, n, k0=100)
    r1, r2 = _grade(ep, a, meta).to_dict(), _grade(ep, a, meta).to_dict()
    assert r1 == r2


@pytest.mark.parametrize("tier", TIERS)
def test_prompt_states_every_threshold(tier):
    spec = _spec().for_tier(tier)
    text = render_prompt(_spec(), tier)
    assert "50 mm" in text and "2 mm" in text and "4 N" in text and "at most 0" in text
    assert "1 s" in text and "0.1 N" in text
    for c in spec.limits:
        assert c.text.split(":")[0].split(".")[0][:30] in " ".join(text.split()), c.channel
    if tier == "hard":
        assert "pushed aside on its rail" in text
