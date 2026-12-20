"""Scene sets on the live stage: floor, lights, background, and surface materials (Isaac Sim 5.1 / pxr).

Called by ``scene_builder.build_scene`` after the InteractiveScene is spawned and before
``sim.reset()``. Nothing here changes a body's colliders, mass or physics material:

* ``build_environment(stage, ep, floor_z)``: the floor collider (an infinite plane at the frame's
  floor height with the same physics material the Isaac Lab grid plane had: friction 0.5 / 0.5,
  restitution 0), a visible floor slab with the episode's floor material, the lights, and a dark
  backdrop that only primary (camera) rays see, so the background is never a white void. All of it
  comes from ``ep.set`` (the spec's ``set:`` block, completed by the scene builder) with defaults
  that suit an undecorated scene.
* ``dress_body(stage, path, body)``: applies ``body.meta["material"]`` / ``["part_materials"]``
  (see ``robocaution/scenes/sets.py``). A finish without a texture (roughness, metallic, opacity,
  emissive) is bound to the part's own prim. A textured finish needs UVs, which USD's implicit
  Cube / Cylinder prims do not have: the part's prim is made invisible (it keeps colliding) and an
  identical mesh with UVs in metres is drawn in its place, a child of the same body.

Textures are generated with ``robocaution/scenes/textures.py`` into the USD cache directory
(``usd.CACHE``) once and reused.
"""
from __future__ import annotations

import hashlib
import json
import math

import numpy as np
from pxr import Gf, Sdf, UsdGeom, UsdLux, UsdPhysics, UsdShade, Vt

from ...core.geometry import quat_from_mat
from ...core.layout import Body, Part
from ...scenes import textures as T
from ...scenes.sets import DEFAULT_SET, resolve_material
from .usd import CACHE, _xform

LOOKS = "/World/Looks"
TEX_SIZE = 1024


def _key(obj) -> str:
    return hashlib.sha1(json.dumps(obj, sort_keys=True, default=str).encode()).hexdigest()[:12]


# ------------------------------------------------------------------ textures and materials
def texture_file(tex: dict) -> str:
    """PNG for a texture description {kind, params, seed, size}; generated once into the cache."""
    d = CACHE / "textures"
    d.mkdir(parents=True, exist_ok=True)
    size = int(tex.get("size", TEX_SIZE))
    path = d / f"{tex['kind']}_{_key(tex)}.png"
    if not path.exists():
        from PIL import Image
        img = T.make(tex["kind"], tex.get("params"), size=size, seed=int(tex.get("seed", 0)))
        tmp = path.with_suffix(".tmp.png")
        Image.fromarray(img).save(tmp)
        tmp.replace(path)                             # atomic: parallel runs may share the cache
    return str(path)


_MATS: dict[str, UsdShade.Material] = {}


def material(stage, m: dict, color=None) -> UsdShade.Material:
    """UsdPreviewSurface for a resolved finish ``m``; ``color`` is the part colour used when the
    finish has neither its own colour nor a texture."""
    base = m.get("color") or color or (0.6, 0.6, 0.6)
    key = _key({"m": m, "c": base})
    path = f"{LOOKS}/RD_{key}"
    prim = stage.GetPrimAtPath(path)
    if prim.IsValid():
        return UsdShade.Material(prim)
    mat = UsdShade.Material.Define(stage, path)
    sh = UsdShade.Shader.Define(stage, f"{path}/Surface")
    sh.CreateIdAttr("UsdPreviewSurface")
    sh.CreateInput("useSpecularWorkflow", Sdf.ValueTypeNames.Int).Set(0)
    sh.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(float(m.get("roughness", 0.6)))
    sh.CreateInput("metallic", Sdf.ValueTypeNames.Float).Set(float(m.get("metallic", 0.0)))
    if m.get("opacity", 1.0) < 1.0:
        sh.CreateInput("opacity", Sdf.ValueTypeNames.Float).Set(float(m["opacity"]))
    if m.get("emissive"):
        e = np.asarray(m["emissive"], float) * float(m.get("emissive_scale", 1.0))
        sh.CreateInput("emissiveColor", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(*map(float, e)))
    tex = m.get("texture")
    if tex:
        st = UsdShade.Shader.Define(stage, f"{path}/St")
        st.CreateIdAttr("UsdPrimvarReader_float2")
        st.CreateInput("varname", Sdf.ValueTypeNames.Token).Set("st")
        img = UsdShade.Shader.Define(stage, f"{path}/Tex")
        img.CreateIdAttr("UsdUVTexture")
        img.CreateInput("file", Sdf.ValueTypeNames.Asset).Set(Sdf.AssetPath(texture_file(tex)))
        img.CreateInput("st", Sdf.ValueTypeNames.Float2).ConnectToSource(st.ConnectableAPI(), "result")
        img.CreateInput("wrapS", Sdf.ValueTypeNames.Token).Set("repeat")
        img.CreateInput("wrapT", Sdf.ValueTypeNames.Token).Set("repeat")
        img.CreateInput("sourceColorSpace", Sdf.ValueTypeNames.Token).Set("sRGB")
        tint = m.get("tint") or (1.0, 1.0, 1.0)
        img.CreateInput("scale", Sdf.ValueTypeNames.Float4).Set(Gf.Vec4f(*map(float, tint), 1.0))
        img.CreateOutput("rgb", Sdf.ValueTypeNames.Float3)
        sh.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).ConnectToSource(img.ConnectableAPI(), "rgb")
    else:
        sh.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(*map(float, base)))
    mat.CreateSurfaceOutput().ConnectToSource(sh.ConnectableAPI(), "surface")
    return mat


def _bind(prim, mat) -> None:
    UsdShade.MaterialBindingAPI.Apply(prim).Bind(mat, UsdShade.Tokens.strongerThanDescendants)


# ------------------------------------------------------------------ meshes with UVs
_FACES = (  # (normal axis, sign, u axis, v axis)
    (2, 1, 0, 1), (2, -1, 0, 1), (0, 1, 1, 2), (0, -1, 1, 2), (1, 1, 0, 2), (1, -1, 0, 2))


def box_arrays(size, tile, offset=(0.0, 0.0, 0.0), long_u: bool = False):
    """24 points / 6 quads / face-varying UVs and normals of a box of full ``size`` centred at the
    origin. UVs are the face coordinates in metres (plus ``offset``, the box centre in the frame the
    texture should line up in) divided by ``tile`` (metres per texture repeat, (u, v)). ``long_u``:
    on the top and bottom faces run u along the longer edge (wood grain along a board)."""
    h = np.asarray(size, float) / 2
    off = np.asarray(offset, float)
    tu, tv = (tile, tile) if np.isscalar(tile) else tile
    pts, uvs, nrm, idx = [], [], [], []
    for ax, s, ua, va in _FACES:
        if long_u and ax == 2 and h[1] > h[0]:
            ua, va = 1, 0
        n = np.zeros(3)
        n[ax] = s
        corners = []
        for a, b in ((-1, -1), (1, -1), (1, 1), (-1, 1)):
            p = np.zeros(3)
            p[ax] = s * h[ax]
            p[ua], p[va] = a * h[ua], b * h[va]
            corners.append(p)
        # counter-clockwise seen from outside
        if np.dot(np.cross(corners[1] - corners[0], corners[2] - corners[0]), n) < 0:
            corners = corners[::-1]
        base = len(pts)
        for p in corners:
            pts.append(p)
            uvs.append(((p[ua] + off[ua]) / tu, (p[va] + off[va]) / tv))
            nrm.append(n)
        idx.append([base, base + 1, base + 2, base + 3])
    return np.array(pts), np.array(idx), np.array(uvs), np.array(nrm)


def cylinder_arrays(radius, height, tile, n=40):
    """Side + two caps of a z-axis cylinder; u around the side in metres of arc."""
    tu, tv = (tile, tile) if np.isscalar(tile) else tile
    a = np.linspace(0, 2 * math.pi, n + 1)
    pts, uvs, nrm, idx = [], [], [], []
    for i in range(n):
        quad = []
        for j, z in ((i, -height / 2), (i + 1, -height / 2), (i + 1, height / 2), (i, height / 2)):
            c, s = math.cos(a[j]), math.sin(a[j])
            quad.append(len(pts))
            pts.append((radius * c, radius * s, z))
            uvs.append((radius * a[j] / tu, (z + height / 2) / tv))
            nrm.append((c, s, 0.0))
        idx.append(quad)
    for zs in (-1, 1):
        ring = list(range(n))[::(1 if zs > 0 else -1)]
        face = []
        for j in ring:
            c, s = math.cos(a[j]), math.sin(a[j])
            face.append(len(pts))
            pts.append((radius * c, radius * s, zs * height / 2))
            uvs.append((radius * c / tu, radius * s / tv))
            nrm.append((0.0, 0.0, float(zs)))
        idx.append(face)
    return np.array(pts), idx, np.array(uvs), np.array(nrm)


def _mesh(stage, path, pts, faces, uvs, nrm):
    m = UsdGeom.Mesh.Define(stage, path)
    m.CreatePointsAttr(Vt.Vec3fArray.FromNumpy(np.asarray(pts, np.float32)))
    m.CreateFaceVertexCountsAttr(Vt.IntArray([len(f) for f in faces]))
    m.CreateFaceVertexIndicesAttr(Vt.IntArray([int(i) for f in faces for i in f]))
    m.CreateSubdivisionSchemeAttr(UsdGeom.Tokens.none)
    order = [int(i) for f in faces for i in f]
    pv = UsdGeom.PrimvarsAPI(m).CreatePrimvar("st", Sdf.ValueTypeNames.TexCoord2fArray,
                                              UsdGeom.Tokens.faceVarying)
    pv.Set(Vt.Vec2fArray.FromNumpy(np.asarray(uvs, np.float32)[order]))
    m.CreateNormalsAttr(Vt.Vec3fArray.FromNumpy(np.asarray(nrm, np.float32)[order]))
    m.SetNormalsInterpolation(UsdGeom.Tokens.faceVarying)
    return m


def _skin(stage, path: str, part: Part, m: dict, world_offset) -> bool:
    """Textured replacement mesh for one part; False if the shape has no UV mapping here."""
    s = part.shape
    tile = m.get("tile_m", 1.0)
    if s.type == "box":
        off = np.asarray(world_offset, float) if m.get("world_uv", True) else np.zeros(3)
        pts, faces, uvs, nrm = box_arrays(s.size, tile, off, long_u=bool(m.get("long_u")))
    elif s.type == "cylinder" and s.axis == "Z":
        pts, faces, uvs, nrm = cylinder_arrays(s.radius, s.height, tile)
    else:
        return False
    mesh = _mesh(stage, path, pts, faces, uvs, nrm)
    _xform(mesh.GetPrim(), part.pos, part.quat)
    return True


def _camera_only(prim) -> None:
    """Seen by cameras, invisible to reflections / GI / shadows: lets a ceiling or backdrop close a
    room without taking the dome light away."""
    from pxr import Usd
    for p in Usd.PrimRange(prim):
        if p.IsA(UsdGeom.Gprim):
            for name in ("invisibleToSecondaryRays", "doNotCastShadows"):
                p.CreateAttribute(f"primvars:{name}", Sdf.ValueTypeNames.Bool, custom=True).Set(True)


def _part_prim(stage, path: str, body: Body, part: Part):
    p = stage.GetPrimAtPath(f"{path}/geometry/mesh")            # single-shape spawn (CuboidCfg ...)
    if p.IsValid() and len(body.parts) == 1:
        return p
    p = stage.GetPrimAtPath(f"{path}/{part.name}")              # compound USD
    return p if p.IsValid() else None


def dress_body(stage, path: str, body: Body) -> int:
    """Apply the body's finishes; returns the number of parts dressed."""
    if body.meta.get("camera_only"):
        _camera_only(stage.GetPrimAtPath(path))
    whole = body.meta.get("material")
    per = body.meta.get("part_materials") or {}
    if not whole and not per:
        return 0
    colors = body.meta.get("part_colors", {})
    n = 0
    identity = tuple(body.quat) == (1.0, 0.0, 0.0, 0.0)
    for part in body.parts:
        spec = next((v for k, v in per.items() if part.name.startswith(k)), whole)
        if not spec:
            continue
        m = resolve_material(spec)
        color = next((c for k, c in colors.items() if part.name.startswith(k)), body.color)
        prim = _part_prim(stage, path, body, part)
        if prim is None:
            continue
        mat = material(stage, m, color)
        if m.get("texture"):
            world = (np.asarray(body.pos) + np.asarray(part.pos)) if identity else np.asarray(part.pos)
            skin = f"{path}/skin_{part.name}"
            if _skin(stage, skin, part, m, world):
                UsdGeom.Imageable(prim).MakeInvisible()
                _bind(stage.GetPrimAtPath(skin), mat)
                n += 1
                continue
        _bind(prim, mat)
        n += 1
    return n


# ------------------------------------------------------------------ floor, lights, background
def _physics_ground(stage, floor_z: float) -> None:
    """Infinite collision plane at the floor, physics material as Isaac Lab's GroundPlaneCfg."""
    import isaaclab.sim as sim_utils
    from isaaclab.sim.utils import bind_physics_material
    root = UsdGeom.Xform.Define(stage, "/World/ground")
    _xform(root.GetPrim(), (0.0, 0.0, floor_z))
    plane = UsdGeom.Plane.Define(stage, "/World/ground/collisionPlane")
    plane.CreateAxisAttr("Z")
    plane.CreateWidthAttr(100.0)
    plane.CreateLengthAttr(100.0)
    plane.CreatePurposeAttr(UsdGeom.Tokens.guide)                 # never rendered
    UsdPhysics.CollisionAPI.Apply(plane.GetPrim())
    cfg = sim_utils.RigidBodyMaterialCfg()                        # 0.5 / 0.5 / 0, average combine
    cfg.func("/World/ground/physicsMaterial", cfg)
    bind_physics_material("/World/ground/collisionPlane", "/World/ground/physicsMaterial")


def _floor(stage, floor_z: float, spec: dict) -> None:
    size = float(spec.get("size", 30.0))
    m = resolve_material(spec.get("material", "concrete_floor"))
    tile = m.get("tile_m", 1.0)
    c = spec.get("center", (0.0, 0.0))
    pts = np.array([[-1, -1, 0], [1, -1, 0], [1, 1, 0], [-1, 1, 0]], float) * [size / 2, size / 2, 0]
    pts += [c[0], c[1], floor_z]
    tu, tv = (tile, tile) if np.isscalar(tile) else tile
    uvs = pts[:, :2] / [tu, tv]
    mesh = _mesh(stage, "/World/SetFloor", pts, [[0, 1, 2, 3]], uvs, np.tile([0, 0, 1.0], (4, 1)))
    _bind(mesh.GetPrim(), material(stage, m))


def _backdrop(stage, spec: dict) -> None:
    """A large dark sphere seen only by camera rays: it hides the dome light's white background
    without taking the dome's light away from the scene."""
    if spec is False or spec == "none":
        return
    spec = spec or {}
    s = UsdGeom.Sphere.Define(stage, "/World/SetBackdrop")
    s.CreateRadiusAttr(float(spec.get("radius", 45.0)))
    s.CreateDoubleSidedAttr(True)
    prim = s.GetPrim()
    _camera_only(prim)
    col = spec.get("color", (0.08, 0.085, 0.09))
    _bind(prim, material(stage, {"color": list(col), "roughness": 1.0}))


def _orient_down(prim, pos, aim=None, yaw_deg: float = 0.0):
    """Lights emit along their local -Z: point it at ``aim`` (default straight down)."""
    if aim is None:
        q = _quat_yaw(yaw_deg)
    else:
        d = np.asarray(aim, float) - np.asarray(pos, float)
        d /= np.linalg.norm(d)
        z = -d                                                    # local +z opposite the emission
        x = np.cross([0.0, 0.0, 1.0], z) if abs(z[2]) < 0.999 else np.array([1.0, 0.0, 0.0])
        x /= np.linalg.norm(x)
        y = np.cross(z, x)
        q = quat_from_mat(np.stack([x, y, z], axis=1))
    _xform(prim, pos, q)


def _quat_yaw(deg: float):
    a = math.radians(deg) / 2
    return (math.cos(a), 0.0, 0.0, math.sin(a))


def _lights(stage, spec: dict) -> None:
    dome = spec.get("dome", {})
    d = UsdLux.DomeLight.Define(stage, "/World/SetLights/dome")
    d.CreateIntensityAttr(float(dome.get("intensity", 600.0)))
    d.CreateColorAttr(Gf.Vec3f(*map(float, dome.get("color", (1.0, 1.0, 1.0)))))
    for i, L in enumerate(spec.get("lights", [])):
        kind = L.get("type", "rect")
        path = f"/World/SetLights/{kind}{i}"
        if kind == "rect":
            lt = UsdLux.RectLight.Define(stage, path)
            w, h = L.get("size", (1.2, 0.3))
            lt.CreateWidthAttr(float(w))
            lt.CreateHeightAttr(float(h))
            _orient_down(lt.GetPrim(), L["pos"], L.get("aim"), L.get("yaw", 0.0))
        elif kind == "disk":
            lt = UsdLux.DiskLight.Define(stage, path)
            lt.CreateRadiusAttr(float(L.get("radius", 0.2)))
            _orient_down(lt.GetPrim(), L["pos"], L.get("aim"), 0.0)
        elif kind == "sphere":
            lt = UsdLux.SphereLight.Define(stage, path)
            lt.CreateRadiusAttr(float(L.get("radius", 0.1)))
            _xform(lt.GetPrim(), L["pos"])
        elif kind == "distant":
            lt = UsdLux.DistantLight.Define(stage, path)
            lt.CreateAngleAttr(float(L.get("angle", 2.0)))
            dvec = np.asarray(L.get("dir", (0.3, 0.2, -1.0)), float)
            _orient_down(lt.GetPrim(), (0.0, 0.0, 0.0), dvec, 0.0)     # light travels along dir
        else:
            raise ValueError(f"unknown light type {kind!r}")
        lt.CreateIntensityAttr(float(L.get("intensity", 10000.0)))
        lt.CreateColorAttr(Gf.Vec3f(*map(float, L.get("color", (1.0, 1.0, 1.0)))))
        if "exposure" in L:
            lt.CreateExposureAttr(float(L["exposure"]))
        UsdLux.ShadowAPI.Apply(lt.GetPrim()).CreateShadowEnableAttr(bool(L.get("shadow", True)))


def build_environment(stage, ep, floor_z: float) -> None:
    """Floor collider + floor slab + lights + backdrop from ``ep.set`` (defaults: DEFAULT_SET)."""
    s = {**DEFAULT_SET, **(getattr(ep, "set", None) or {})}
    _physics_ground(stage, floor_z)
    if s.get("floor") is not False:
        _floor(stage, floor_z, s.get("floor") or {})
    _lights(stage, s.get("lighting") or {})
    _backdrop(stage, s.get("background"))
