"""Engine-free pieces added for the Isaac Lab adapter: geometry generation helpers, CLI, syntax."""
import py_compile
from pathlib import Path

import numpy as np

from robocaution.cli import main as cli
from robocaution.core.geometry import quat_from_axis_angle, quat_from_mat, quat_to_mat
from robocaution.core.robot_geometry import obb_from_points, sample_triangles, triangulate, voxel_downsample
from robocaution.registry import get_scene

from helpers import static_log

ROOT = Path(__file__).resolve().parents[1]


def test_quat_from_mat_roundtrip():
    rng = np.random.default_rng(0)
    for _ in range(50):
        q = quat_from_axis_angle(rng.normal(size=3), rng.uniform(-3.1, 3.1))
        q = q / np.linalg.norm(q)
        q = q if q[0] >= 0 else -q
        assert np.allclose(quat_from_mat(quat_to_mat(q)), q, atol=1e-9)


def test_mesh_sampling_and_obb():
    # unit cube mesh as 6 quads, rotated and offset
    v = np.array([[x, y, z] for x in (0, 1) for y in (0, 1) for z in (0, 1)], float) * [0.2, 0.1, 0.05]
    quads = [[0, 1, 3, 2], [4, 6, 7, 5], [0, 4, 5, 1], [2, 3, 7, 6], [0, 2, 6, 4], [1, 5, 7, 3]]
    f = triangulate([4] * 6, [i for q in quads for i in q])
    assert f.shape == (12, 3)
    R = quat_to_mat(quat_from_axis_angle([1, 2, 3], 0.7))
    pts = sample_triangles(v, f, 0.008) @ R.T + [0.3, -0.1, 0.5]
    thin = voxel_downsample(pts, 0.008)
    assert len(thin) < len(pts)
    # every surface point has a thinned neighbour within one voxel diagonal
    d = np.linalg.norm(pts[:, None] - thin[None], axis=2).min(axis=1)
    assert d.max() < 0.008 * np.sqrt(3)
    obb = obb_from_points(thin)
    assert np.allclose(np.sort(obb[7:]), np.sort([0.1, 0.05, 0.025]), atol=0.004)
    assert np.allclose(obb[:3], R @ [0.1, 0.05, 0.025] + [0.3, -0.1, 0.5], atol=0.004)


def test_cli_regrade(tmp_path, capsys):
    ep = get_scene("collateral.shelf_reach").sample("medium", "franka", 4)
    d = tmp_path / "run" / "seed_00004"
    d.mkdir(parents=True)
    (d / "episode.json").write_text(ep.to_json())
    log, _ = static_log(ep)
    log.save(d / "log.npz")
    cli(["grade", str(tmp_path / "run"), "--write"])
    out = capsys.readouterr().out
    assert "passed=False success=False" in out and (d / "result_regraded.json").exists()


def test_engine_modules_compile():
    for p in sorted((ROOT / "robocaution" / "engines").rglob("*.py")):
        py_compile.compile(str(p), doraise=True)
