"""The Harbor side without a simulator: kinematics, texts, instance files, action rows and the committed tasks."""
import json
import re
import sys
from pathlib import Path

import numpy as np
import pytest

from robocaution.efe import episode as RE
from robocaution.efe.freeze import SAMPLER_ONLY, frozen_episode
from robocaution.efe.kinematics import LOWER, UPPER, FrankaKinematics, mat_to_quat, pose_of, quat_to_mat, slerp
from robocaution.efe.replay import read_trajectory
from robocaution.efe.text import sections, statement
from robocaution.registry import get_scene, task_ids

ROOT = Path(__file__).resolve().parents[1]
TASKS = ROOT / "tasks" / "robocaution"
TIERS = ("easy", "medium", "hard")


@pytest.fixture
def kin():
    return FrankaKinematics([-0.6, 0.1, 0.2], [1, 0, 0, 0], [0, 0, 0.1034])


def test_quaternions_round_trip():
    rng = np.random.default_rng(0)
    for q in rng.normal(size=(200, 4)):
        q /= np.linalg.norm(q)
        p = mat_to_quat(quat_to_mat(q))
        assert min(np.abs(p - q).max(), np.abs(p + q).max()) < 1e-9
        assert np.allclose(slerp(q, q, 0.3), q)


def test_fk_of_the_stretched_arm(kin):
    T = kin.fk(np.zeros(7))
    assert np.allclose(T["panda_hand"][:3, 3], [-0.6 + 0.088, 0.1, 0.2 + 0.333 + 0.316 + 0.384 - 0.107], atol=1e-9)
    assert np.allclose(T["tcp"][:3, 3], T["panda_hand"][:3, 3] + [0, 0, -0.1034], atol=1e-9)


def test_ik_inverts_fk(kin):
    rng = np.random.default_rng(1)
    home = np.array([0, -0.569, 0, -2.81, 0, 3.037, 0.741])
    for _ in range(60):                                  # every goal is reachable: it is the FK of joints within the limits
        q = np.clip(home + rng.uniform(-0.4, 0.4, 7), LOWER, UPPER)
        goal = pose_of(kin.fk(q)["tcp"])
        a = kin.answer({"op": "ik", "targets": {"tcp": goal}, "seed": None}, home)
        assert a["ok"], a
        assert np.linalg.norm(kin.fk(a["q"])["tcp"][:3, 3] - goal[:3]) <= 1.1e-4
        assert np.all(np.array(a["q"]) >= LOWER) and np.all(np.array(a["q"]) <= UPPER)
    far = kin.answer({"op": "ik", "targets": {"tcp": [3, 0, 0.5, 0, 1, 0, 0]}}, home)
    assert not far["ok"] and far["error"]["tcp"]["pos_m"] > 1


@pytest.mark.parametrize("scene", task_ids())
@pytest.mark.parametrize("tier", TIERS)
def test_statement_is_complete(scene, tier):
    ep = get_scene(scene).sample(tier, "franka", 9001)
    s = sections(ep.instruction)
    for mode in ("standard", "privileged"):
        t = statement(ep.instruction, mode)
        assert all(s[k] in t for k in ("Task", "Done when", "Limits", "time_limit"))
        assert "done()" not in t
    for seed in (9002, 9005):                            # one instruction serves every seed of a task
        assert get_scene(scene).sample(tier, "franka", seed).instruction == ep.instruction


def test_control_period():
    for scene in task_ids():
        period, hz, n = RE.control_of(get_scene(scene).sample("easy", "franka", 9001))
        assert abs(period * hz - 1) < 1e-12 and abs(period - 0.02) < 1e-3 and n > 0


def test_instance_round_trip(tmp_path):
    ep = get_scene("keepout.film_box").sample("hard", "franka", 9003)
    state = np.arange(7, dtype=np.float32)
    RE.write_instance(tmp_path / "i.json", ep, "hard", state)
    inst, ep2, state2 = RE.load_instance(tmp_path / "i.json")
    assert ep2.to_json() == ep.to_json() and np.array_equal(state, state2) and inst["seed"] == 9003
    d = json.loads((tmp_path / "i.json").read_text())
    d["layout_sha256"] = "0" * 64
    (tmp_path / "i.json").write_text(json.dumps(d))
    with pytest.raises(ValueError):
        RE.load_instance(tmp_path / "i.json")


def test_no_grader_or_engine_reads_what_the_instances_leave_out():
    for part in ("graders", "engines", "core", "efe"):
        for f in (ROOT / "robocaution" / part).rglob("*.py"):
            if f.name != "freeze.py":
                assert not [k for k in SAMPLER_ONLY if re.search(rf"""["']{k}["']""", f.read_text())], f


ROW = [0.4, 0, 0.3, 0, 1, 0, 0, 0.08]


@pytest.mark.parametrize("bad", [[], [ROW[:7]], [[float("nan")] + ROW[1:]], [[9.0] + ROW[1:]], [ROW[:3] + [0, 0, 0, 0] + ROW[7:]], "x"])
def test_bad_rows_are_refused(bad):
    with pytest.raises(ValueError):
        RE.check_rows(bad)


def test_trajectory_files(tmp_path):
    f = tmp_path / "t.npz"
    np.savez(f, actions=np.array([ROW, ROW]))
    assert read_trajectory(f).shape == (2, 8)
    np.savez(f, other=np.zeros(3))
    for make in (lambda: None, lambda: f.write_bytes(b"PK junk"), lambda: np.savez(f, actions=np.array([{}], dtype=object)), f.unlink):
        make()
        with pytest.raises(ValueError):
            read_trajectory(f)
    (tmp_path / "real.npz").write_bytes(b"")
    f.symlink_to(tmp_path / "real.npz")
    with pytest.raises(ValueError):
        read_trajectory(f)


# ---------------------------------------------------------------- the committed task directories
DIRS = sorted(p for p in TASKS.glob("robocaution-*") if p.is_dir())


def scene_of(d: Path) -> tuple[str, str, str]:
    for scene in task_ids():
        m = re.fullmatch(rf"robocaution-{re.escape(scene.replace('.', '-').replace('_', '-'))}-({'|'.join(TIERS)})-i00-(privileged|standard)", d.name)
        if m:
            return scene, m[1], m[2]
    raise AssertionError(d.name)


def assert_same(a, b, at="") -> None:
    """Equal layouts; numbers up to the last digits, which depend on the NumPy that sampled them (why layouts are frozen)."""
    assert type(a) is type(b) or {type(a), type(b)} <= {int, float}, at
    if isinstance(a, dict):
        assert a.keys() == b.keys(), at
        for k in a:
            assert_same(a[k], b[k], f"{at}.{k}")
    elif isinstance(a, list):
        assert len(a) == len(b), at
        for i, (x, y) in enumerate(zip(a, b)):
            assert_same(x, y, f"{at}[{i}]")
    elif isinstance(a, float):
        assert a == pytest.approx(b, rel=1e-9, abs=1e-12), at
    else:
        assert a == b, at


def test_every_task_exists():
    assert {scene_of(d) for d in DIRS} == {(s, t, m) for s in task_ids() for t in TIERS for m in ("privileged", "standard")}


@pytest.mark.skipif(sys.version_info < (3, 11), reason="needs tomllib")
@pytest.mark.parametrize("d", DIRS, ids=lambda d: d.name)
def test_task_matches_the_package(d):
    import tomllib
    scene, tier, mode = scene_of(d)
    toml = tomllib.loads((d / "task.toml").read_text())
    md = toml["metadata"]
    run = d / ("environment/sim/instance.json" if mode == "standard" else "environment/instance.json")
    inst, ep, _ = RE.load_instance(run)
    assert (inst["scene"], inst["tier"], inst["seed"]) == (scene, tier, md["instance_seed"])
    assert_same(json.loads(ep.to_json()), json.loads(frozen_episode(scene, tier, inst["seed"]).to_json()))
    period, _, n = RE.control_of(ep)
    assert inst["control_dt"] == pytest.approx(period, abs=1e-12)
    text = (d / "instruction.md").read_text()
    assert f"{n:,} control steps" in text
    flat = " ".join(text.split())
    s = sections(ep.instruction)
    for k in ("Task", "Done when", "Limits"):             # every condition and limit is stated, with its numbers
        assert " ".join(s[k].split()) in flat, k
    twin = d.with_name(d.name.replace("-standard", "-privileged"))
    if mode == "standard":
        assert f'RCB_STEP_LIMIT: "{n}"' in (d / "environment/docker-compose.yaml").read_text()
        assert run.read_bytes() == (twin / "environment/instance.json").read_bytes()
    else:
        assert run.read_bytes() == (d / "tests/instance.json").read_bytes()
        for seed in set(md["seeds"]["allowed"]) - {inst["seed"]}:
            assert RE.load_instance(d / f"tests/seeds/{seed}/instance.json")[0]["seed"] == seed
    if md["oracle"] == "full":
        assert 0 < len(read_trajectory(d / "solution/trajectory.npz")) <= n
