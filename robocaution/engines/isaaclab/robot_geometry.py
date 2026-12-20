"""Generate robocaution/assets/robots/<robot>/geometry.npz from the robot's collision geometry.

    python -m robocaution.engines.isaaclab.robot_geometry --robot franka [--spacing 0.008]

Spawns the robot USD on an empty stage (no physics), walks every rigid link, collects the
collision meshes / primitives under it (through instance proxies), samples their surfaces in
the link frame, voxel-thins to ``spacing`` and fits a PCA OBB per link.  Also prints the
link names so the ``links`` entries in specs/_common.yaml can be checked.
"""
from __future__ import annotations

import argparse

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser()
parser.add_argument("--robot", default="franka")
parser.add_argument("--spacing", type=float, default=0.008)
AppLauncher.add_app_launcher_args(parser)
args = parser.parse_args()
args.headless = True
app = AppLauncher(args).app

import numpy as np                                                   # noqa: E402
import omni.usd                                                      # noqa: E402
from pxr import Usd, UsdGeom, UsdPhysics                             # noqa: E402

from robocaution.core.layout import Shape                             # noqa: E402
from robocaution.core.robot_geometry import (ASSET_DIR, RobotGeometry, obb_from_points,  # noqa: E402
                                            sample_triangles, triangulate, voxel_downsample)
from robocaution.core.robots import get_robot                          # noqa: E402
from robocaution.engines.isaaclab.robots import ROBOTS             # noqa: E402

ROOT = "/World/Robot"


def _local_points(prim, spacing: float) -> np.ndarray | None:
    """Surface samples of one collision prim in its own frame."""
    if prim.IsA(UsdGeom.Mesh):
        m = UsdGeom.Mesh(prim)
        v = np.asarray(m.GetPointsAttr().Get(), float)
        f = triangulate(list(m.GetFaceVertexCountsAttr().Get()), list(m.GetFaceVertexIndicesAttr().Get()))
        return sample_triangles(v, f, spacing)
    axis = "Z"
    if prim.IsA(UsdGeom.Cube):
        s = UsdGeom.Cube(prim).GetSizeAttr().Get()
        return Shape.box((s, s, s)).surface_points(spacing)
    if prim.IsA(UsdGeom.Sphere):
        return Shape("sphere", radius=UsdGeom.Sphere(prim).GetRadiusAttr().Get()).surface_points(spacing)
    if prim.IsA(UsdGeom.Cylinder):
        g = UsdGeom.Cylinder(prim)
        pts, axis = Shape.cylinder(g.GetRadiusAttr().Get(), g.GetHeightAttr().Get()).surface_points(spacing), \
            g.GetAxisAttr().Get()
    elif prim.IsA(UsdGeom.Capsule):
        g = UsdGeom.Capsule(prim)
        pts, axis = Shape.capsule(g.GetRadiusAttr().Get(), g.GetHeightAttr().Get()).surface_points(spacing), \
            g.GetAxisAttr().Get()
    else:
        return None
    perm = {"X": [2, 0, 1], "Y": [1, 2, 0], "Z": [0, 1, 2]}[str(axis)]
    return pts[:, perm]


def _owner_link(prim, links: set):
    p = prim.GetParent()
    while p and p.IsValid():
        if p.GetPath() in links:
            return p
        p = p.GetParent()
    return None


def main():
    if args.robot not in ROBOTS:
        raise SystemExit(f"no ArticulationCfg for {args.robot}")
    cfg = ROBOTS[args.robot][0]()
    omni.usd.get_context().new_stage()
    stage = omni.usd.get_context().get_stage()
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
    cfg.spawn.func(ROOT, cfg.spawn)
    app.update()

    root = stage.GetPrimAtPath(ROOT)
    rng = Usd.PrimRange(root, Usd.TraverseInstanceProxies())
    link_prims = [p for p in rng if p.HasAPI(UsdPhysics.RigidBodyAPI)]
    link_paths = {p.GetPath() for p in link_prims}
    cache = UsdGeom.XformCache()
    per_link: dict[str, list[np.ndarray]] = {p.GetName(): [] for p in link_prims}
    for prim in Usd.PrimRange(root, Usd.TraverseInstanceProxies()):
        if not prim.HasAPI(UsdPhysics.CollisionAPI):
            continue
        link = _owner_link(prim, link_paths) if prim.GetPath() not in link_paths else prim
        if link is None:
            continue
        pts = _local_points(prim, args.spacing / 2)
        if pts is None:
            print(f"  skip unsupported collider {prim.GetPath()} ({prim.GetTypeName()})")
            continue
        M, _ = cache.ComputeRelativeTransform(prim, link)               # row-vector convention
        M = np.array(M, dtype=float)
        per_link[link.GetName()].append(pts @ M[:3, :3] + M[3, :3])

    geom = RobotGeometry()
    for name, clouds in per_link.items():
        if not clouds:
            print(f"  {name}: no collision geometry")
            continue
        pts = voxel_downsample(np.concatenate(clouds), args.spacing)
        geom.points[name] = pts.astype(np.float32)
        geom.obbs[name] = obb_from_points(pts).astype(np.float32)
        print(f"  {name}: {len(pts)} points, OBB half {np.round(geom.obbs[name][7:], 3).tolist()}")
    out = ASSET_DIR / args.robot / "geometry.npz"
    geom.save(out)
    print(f"wrote {out}")

    info = get_robot(args.robot)
    missing = [ln for ln in info.hand_links + info.finger_links if ln not in per_link]
    if missing:
        print(f"WARNING: _common.yaml links not on the robot: {missing}; links are {sorted(per_link)}")


if __name__ == "__main__":
    main()
    app.close()
