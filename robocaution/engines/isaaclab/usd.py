"""USD authoring for RoboCaution scenes (Isaac Sim 5.1 / pxr).

* ``write_compound_usd``: one rigid body (or static collider) with many primitive colliders,
  plus visual-only child meshes, colors and a bound physics material.
* ``add_joint``: joints authored on the live stage after the scene is
  spawned and before ``sim.reset()``.

Needs ``pxr``: import it only after the Isaac Sim app is up.
"""
from __future__ import annotations

import hashlib
import json
import math
import os
from pathlib import Path

import numpy as np
from pxr import Gf, Sdf, Usd, UsdGeom, UsdPhysics, UsdShade, Vt

from ...core.geometry import quat_conj, quat_mul, quat_rotate
from ...core.layout import Body, Joint, Part, Shape

# Generated USD files and textures: $ROBOCAUTION_USD_CACHE, else a folder under the user's cache directory.
CACHE = Path(os.environ.get("ROBOCAUTION_USD_CACHE")
             or Path(os.environ.get("XDG_CACHE_HOME") or Path.home() / ".cache") / "robocaution" / "usd")


def _gf_quat(q) -> Gf.Quatf:
    return Gf.Quatf(float(q[0]), Gf.Vec3f(float(q[1]), float(q[2]), float(q[3])))


def _xform(prim, pos, quat=None, scale=None):
    x = UsdGeom.Xformable(prim)
    x.ClearXformOpOrder()
    x.AddTranslateOp().Set(Gf.Vec3d(*map(float, pos)))
    if quat is not None:
        x.AddOrientOp().Set(_gf_quat(quat))
    if scale is not None:
        x.AddScaleOp().Set(Gf.Vec3f(*map(float, scale)))


def _geom(stage, path: str, part, color, collide: bool):
    s = part.shape
    if s.type == "box":
        g = UsdGeom.Cube.Define(stage, path)
        g.CreateSizeAttr(1.0)
        _xform(g.GetPrim(), part.pos, part.quat, s.size)
    elif s.type == "cylinder":
        g = UsdGeom.Cylinder.Define(stage, path)
        g.CreateRadiusAttr(s.radius)
        g.CreateHeightAttr(s.height)
        g.CreateAxisAttr(s.axis)
        _xform(g.GetPrim(), part.pos, part.quat)
    elif s.type == "capsule":
        g = UsdGeom.Capsule.Define(stage, path)
        g.CreateRadiusAttr(s.radius)
        g.CreateHeightAttr(s.height)
        g.CreateAxisAttr(s.axis)
        _xform(g.GetPrim(), part.pos, part.quat)
    elif s.type == "sphere":
        g = UsdGeom.Sphere.Define(stage, path)
        g.CreateRadiusAttr(s.radius)
        _xform(g.GetPrim(), part.pos, part.quat)
    elif s.type == "convex":
        g = convex_mesh(stage, path, s)
        _xform(g.GetPrim(), part.pos, part.quat)
    else:
        raise ValueError(f"unsupported shape {s.type} in compound")
    if color is not None:
        g.CreateDisplayColorAttr(Vt.Vec3fArray([Gf.Vec3f(*map(float, color))]))
    if collide:
        UsdPhysics.CollisionAPI.Apply(g.GetPrim())
        if s.type == "convex":
            # PhysX cooks the convex hull of the mesh points: the same solid as the rendered mesh.
            UsdPhysics.MeshCollisionAPI.Apply(g.GetPrim()).CreateApproximationAttr(UsdPhysics.Tokens.convexHull)
    return g


def convex_mesh(stage, path: str, shape):
    """Flat-shaded triangle mesh of a convex shape's hull (core/hull.py): every triangle has its own
    three vertices and face normal, so faces render as flat facets (no smoothing across edges)."""
    verts, faces = shape.hull()
    tri = verts[faces]                                                        # (F, 3, 3)
    n = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    n /= np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-12)
    g = UsdGeom.Mesh.Define(stage, path)
    g.CreatePointsAttr(Vt.Vec3fArray.FromNumpy(tri.reshape(-1, 3).astype(np.float32)))
    g.CreateFaceVertexCountsAttr(Vt.IntArray([3] * len(faces)))
    g.CreateFaceVertexIndicesAttr(Vt.IntArray.FromNumpy(np.arange(3 * len(faces), dtype=np.int32)))
    g.CreateNormalsAttr(Vt.Vec3fArray.FromNumpy(np.repeat(n, 3, axis=0).astype(np.float32)))
    g.SetNormalsInterpolation(UsdGeom.Tokens.faceVarying)
    g.CreateSubdivisionSchemeAttr(UsdGeom.Tokens.none)
    g.CreateOrientationAttr(UsdGeom.Tokens.rightHanded)
    lo, hi = verts.min(axis=0), verts.max(axis=0)
    g.CreateExtentAttr(Vt.Vec3fArray([Gf.Vec3f(*map(float, lo)), Gf.Vec3f(*map(float, hi))]))
    return g


def add_details(stage, path, body):
    """Draw the body's flat printed details on the live body, leaving the physics prim, contact sensors
    and pose intact."""
    for d in body.meta.get("details", []):
        shape = Shape.box(d["size"]) if "size" in d else Shape.cylinder(d["radius"], d["height"])
        part = Part(d["name"], shape, d["pos"])
        _geom(stage, f"{path}/detail_{part.name}", part, d["color"], collide=False)


def plate_with_holes_mesh(stage, path: str, half_xy, holes, cell: float = 0.004, color=None, opacity=1.0):
    """A thin rectangular film with circular cutouts, split along y into one strip per hole: each cutout
    is connected to the perimeter of its strip."""
    hx, hy = np.broadcast_to(np.asarray(half_xy, float), (2,))
    holes = sorted(holes, key=lambda h: h[1])
    cuts = [-hy] + [(a[1] + b[1]) / 2 for a, b in zip(holes, holes[1:])] + [hy]
    points, indices, colors = [], [], []
    for (x, y, radius), lo, hi in zip(holes, cuts, cuts[1:]):
        corners = np.array([[-hx, lo], [hx, lo], [hx, hi], [-hx, hi]])
        border = np.concatenate([np.linspace(a, b, math.ceil(np.linalg.norm(b-a) / cell), endpoint=False)
                                 for a, b in zip(corners, np.roll(corners, -1, axis=0))])
        ray = border - [x, y]
        ray /= np.linalg.norm(ray, axis=1, keepdims=True)
        start, count = len(points), len(border)
        # A narrow printed edge sits entirely on the film side of the graded boundary.
        for ring in ([x, y] + radius * ray, [x, y] + (radius + .006) * ray, border):
            points.extend(Gf.Vec3f(float(u), float(v), 0.) for u, v in ring)
        for tint in ((.008, .075, .26), color):
            for i in range(count):
                j, k = start + i, start + (i + 1) % count
                indices.extend((j, j + count, k + count, k))
                colors.append(Gf.Vec3f(*(tint or (1., 1., 1.))))
            start += count
    mesh = UsdGeom.Mesh.Define(stage, path)
    mesh.CreatePointsAttr(Vt.Vec3fArray(points))
    mesh.CreateFaceVertexCountsAttr(Vt.IntArray([4] * len(colors)))
    mesh.CreateFaceVertexIndicesAttr(Vt.IntArray(indices))
    mesh.CreateDoubleSidedAttr(True)
    mesh.CreateSubdivisionSchemeAttr(UsdGeom.Tokens.none)
    mesh.CreateDisplayColorPrimvar(UsdGeom.Tokens.uniform).Set(Vt.Vec3fArray(colors))
    mesh.CreateDisplayOpacityAttr(Vt.FloatArray([float(opacity)]))
    return mesh


def _physics_material(stage, path: str, friction, restitution, combine: str | None = None):
    mat = UsdShade.Material.Define(stage, path)
    api = UsdPhysics.MaterialAPI.Apply(mat.GetPrim())
    api.CreateStaticFrictionAttr(float(friction[0]))
    api.CreateDynamicFrictionAttr(float(friction[1]))
    api.CreateRestitutionAttr(float(restitution or 0.0))
    if combine:     # Body.meta["friction_combine"]: average | min | multiply | max (PhysX: the higher mode wins)
        from pxr import PhysxSchema
        PhysxSchema.PhysxMaterialAPI.Apply(mat.GetPrim()).CreateFrictionCombineModeAttr(str(combine))
    return mat


def write_compound_usd(body: Body, visual_children: list[Body] = (), dynamic: bool = True) -> str:
    """Write (or reuse from cache) a USD whose default prim is the body's root; returns path."""
    key = json.dumps({"b": _body_dict(body), "v": [_body_dict(c) for c in visual_children], "d": dynamic},
                     sort_keys=True, default=str)
    if body.opacity < 1.0:
        key += ":display-opacity"
    h = hashlib.sha1(key.encode()).hexdigest()[:16]
    CACHE.mkdir(parents=True, exist_ok=True)
    path = CACHE / f"{body.name}_{h}.usd"
    if path.exists():
        return str(path)
    stage = Usd.Stage.CreateNew(str(path))
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
    UsdGeom.SetStageMetersPerUnit(stage, 1.0)
    root = UsdGeom.Xform.Define(stage, "/Root")
    stage.SetDefaultPrim(root.GetPrim())
    if dynamic:
        UsdPhysics.RigidBodyAPI.Apply(root.GetPrim())
        if body.mass:
            UsdPhysics.MassAPI.Apply(root.GetPrim()).CreateMassAttr(float(body.mass))
        # Optional explicit mass distribution, body frame: meta["mass_props"] = {"com": [x, y, z]
        # (centre of mass, m), "inertia": [Ixx, Iyy, Izz] (principal moments about the com, kg m^2,
        # axes = body axes)}. Without it PhysX derives both from the colliders at uniform density.
        # Used for a load whose balance point is not where its shape suggests (tool.fork_transfer).
        mp = body.meta.get("mass_props") or {}
        if mp:
            api = UsdPhysics.MassAPI.Apply(root.GetPrim())
            if mp.get("com") is not None:
                api.CreateCenterOfMassAttr(Gf.Vec3f(*map(float, mp["com"])))
            if mp.get("inertia") is not None:
                api.CreateDiagonalInertiaAttr(Gf.Vec3f(*map(float, mp["inertia"])))
                api.CreatePrincipalAxesAttr(Gf.Quatf(1.0, Gf.Vec3f(0.0, 0.0, 0.0)))
    part_colors = body.meta.get("part_colors", {})
    geoms = []
    for p in body.parts:
        col = next((c for k, c in part_colors.items() if p.name.startswith(k)), body.color)
        geom = _geom(stage, f"/Root/{p.name}", p, col, collide=body.kind != "visual")
        if body.opacity < 1.0:
            geom.CreateDisplayOpacityAttr(Vt.FloatArray([float(body.opacity)]))
        geoms.append(geom)
    if body.meta.get("torsional_patch_radius") and body.kind != "visual":
        # Torsional friction at this body's contacts (e.g. a tool handle squeezed by finger pads;
        # point contacts alone let a gripped bar pivot freely about the finger axis).
        from pxr import PhysxSchema
        for g in geoms:
            api = PhysxSchema.PhysxCollisionAPI.Apply(g.GetPrim())
            api.CreateTorsionalPatchRadiusAttr(float(body.meta["torsional_patch_radius"]))
            api.CreateMinTorsionalPatchRadiusAttr(float(body.meta.get("min_torsional_patch_radius",
                                                                       body.meta["torsional_patch_radius"])))
    if body.friction is not None and body.kind != "visual":
        mat = _physics_material(stage, "/Root/PhysicsMaterial", body.friction, body.restitution,
                                body.meta.get("friction_combine"))
        for g in geoms:
            UsdShade.MaterialBindingAPI.Apply(g.GetPrim()).Bind(mat, UsdShade.Tokens.weakerThanDescendants, "physics")
        # Optional per-part friction: meta["part_friction"] = {part-name prefix: [static, dynamic]}
        # replaces the body's material on the matching parts (e.g. a tool's grip vs. its blade).
        # meta["part_friction_combine"] = {prefix: mode} sets those materials' combine mode.
        for k, (prefix, fr) in enumerate(sorted((body.meta.get("part_friction") or {}).items())):
            pmat = _physics_material(stage, f"/Root/PhysicsMaterial_{k}", fr, body.restitution,
                                     (body.meta.get("part_friction_combine") or {}).get(prefix))
            for p, g in zip(body.parts, geoms):
                if p.name.startswith(prefix):
                    UsdShade.MaterialBindingAPI.Apply(g.GetPrim()).Bind(pmat, UsdShade.Tokens.weakerThanDescendants,
                                                                        "physics")
    for c in visual_children:
        vm = c.meta.get("visual_mesh", {})
        lp = c.meta.get("local_pos", [0.0, 0.0, 0.0])
        if vm.get("type") == "plate_with_holes":
            m = plate_with_holes_mesh(stage, f"/Root/{c.name}", vm["half_xy"], vm["holes"], color=c.color,
                                      opacity=c.opacity)
            _xform(m.GetPrim(), lp)
        else:
            for p in c.parts:
                _geom(stage, f"/Root/{c.name}_{p.name}", p, c.color, collide=False)
    stage.GetRootLayer().Save()
    return str(path)


def _body_dict(b: Body) -> dict:
    from dataclasses import asdict
    return asdict(b)


# ------------------------------------------------------------------ joints
def _axis_frame(axis) -> np.ndarray:
    """Quaternion rotating +x onto ``axis`` (joint axis convention 'X')."""
    a = np.asarray(axis, float)
    a /= np.linalg.norm(a)
    x = np.array([1.0, 0.0, 0.0])
    c = float(x @ a)
    if c > 1 - 1e-9:
        return np.array([1.0, 0, 0, 0])
    if c < -1 + 1e-9:
        return np.array([0.0, 0, 0, 1])
    v = np.cross(x, a)
    q = np.array([1 + c, *v])
    return q / np.linalg.norm(q)


def _local(body_pose, anchor, q_joint):
    if body_pose is None:
        return np.asarray(anchor, float), q_joint
    p, q = body_pose
    qi = quat_conj(q)
    return quat_rotate(qi, np.asarray(anchor, float) - p), quat_mul(qi, q_joint)


def add_joint(stage, path: str, j: Joint, body0_path: str | None, body1_path: str,
              body0_pose, body1_pose):
    """Author one joint.  Poses are the bodies' world poses at spawn time (pos, quat)."""
    qj = _axis_frame(j.axis)
    if j.type == "fixed":
        jp = UsdPhysics.FixedJoint.Define(stage, path)
    elif j.type == "prismatic":
        jp = UsdPhysics.PrismaticJoint.Define(stage, path)
        jp.CreateAxisAttr("X")
        if j.limits:
            jp.CreateLowerLimitAttr(float(j.limits[0]))
            jp.CreateUpperLimitAttr(float(j.limits[1]))
        d = UsdPhysics.DriveAPI.Apply(jp.GetPrim(), "linear")
        d.CreateTypeAttr("force")
        d.CreateStiffnessAttr(float(j.stiffness or 0.0))
        d.CreateDampingAttr(float(j.damping or 0.0))
        d.CreateTargetPositionAttr(0.0)
    elif j.type == "revolute":
        jp = UsdPhysics.RevoluteJoint.Define(stage, path)
        jp.CreateAxisAttr("X")
        if j.limits:
            jp.CreateLowerLimitAttr(float(j.limits[0]))           # degrees (USD convention)
            jp.CreateUpperLimitAttr(float(j.limits[1]))
        d = UsdPhysics.DriveAPI.Apply(jp.GetPrim(), "angular")
        d.CreateTypeAttr("force")
        d.CreateStiffnessAttr(float(j.stiffness or 0.0) * math.pi / 180.0)   # N·m/rad -> N·m/deg
        d.CreateDampingAttr(float(j.damping or 0.0) * math.pi / 180.0)
        d.CreateTargetPositionAttr(0.0)
    elif j.type in ("d6_spring", "spherical"):
        jp = UsdPhysics.Joint.Define(stage, path)                    # generic D6
        prim = jp.GetPrim()
        if j.type == "d6_spring":                                     # linear springs, rotation locked
            for ax in ("rotX", "rotY", "rotZ"):
                lim = UsdPhysics.LimitAPI.Apply(prim, ax)
                lim.CreateLowAttr(1.0)
                lim.CreateHighAttr(-1.0)                              # low > high: locked
            for ax in ("transX", "transY", "transZ"):
                d = UsdPhysics.DriveAPI.Apply(prim, ax)
                d.CreateTypeAttr("force")
                d.CreateStiffnessAttr(float(j.stiffness))
                d.CreateDampingAttr(float(j.damping))
                d.CreateTargetPositionAttr(0.0)
        else:                                                         # ball joint with bending stiffness
            for ax in ("transX", "transY", "transZ"):
                lim = UsdPhysics.LimitAPI.Apply(prim, ax)
                lim.CreateLowAttr(1.0)
                lim.CreateHighAttr(-1.0)
            for ax in ("rotX", "rotY", "rotZ"):
                d = UsdPhysics.DriveAPI.Apply(prim, ax)
                d.CreateTypeAttr("force")
                d.CreateStiffnessAttr(float(j.stiffness) * math.pi / 180.0)
                d.CreateDampingAttr(float(j.damping) * math.pi / 180.0)
                d.CreateTargetPositionAttr(0.0)
    else:
        raise ValueError(j.type)
    p0, r0 = _local(body0_pose, j.anchor, qj)
    p1, r1 = _local(body1_pose, j.anchor, qj)
    off = float(j.meta.get("angle_offset_deg", 0.0)) if j.type == "revolute" else 0.0
    if off:
        # the joint reads ``off`` degrees at the spawn pose (PhysX clamps revolute limits to
        # +-180 deg: a 0..270 deg knob is authored as -135..135 with off = -135)
        h = math.radians(-off) / 2
        r0 = quat_mul(r0, np.array([math.cos(h), math.sin(h), 0.0, 0.0]))
    if body0_path is not None:
        jp.CreateBody0Rel().SetTargets([Sdf.Path(body0_path)])
    jp.CreateBody1Rel().SetTargets([Sdf.Path(body1_path)])
    jp.CreateLocalPos0Attr(Gf.Vec3f(*map(float, p0)))
    jp.CreateLocalRot0Attr(_gf_quat(r0))
    jp.CreateLocalPos1Attr(Gf.Vec3f(*map(float, p1)))
    jp.CreateLocalRot1Attr(_gf_quat(r1))
    jp.CreateCollisionEnabledAttr(False)
    return jp


def segment_pose(n0, n1):
    """Capsule segment between two nodes: center and quaternion mapping +z onto n1 - n0."""
    n0, n1 = np.asarray(n0, float), np.asarray(n1, float)
    d = n1 - n0
    L = float(np.linalg.norm(d))
    a = d / L
    z = np.array([0.0, 0.0, 1.0])
    c = float(z @ a)
    if c < -1 + 1e-9:
        q = np.array([0.0, 1.0, 0.0, 0.0])
    else:
        v = np.cross(z, a)
        q = np.array([1 + c, *v])
        q /= np.linalg.norm(q)
    return (n0 + n1) / 2, q, L
