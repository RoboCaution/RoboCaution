"""Per-episode scene layout: what the Isaac Lab builder spawns.

A scene's ``build()`` samples one episode (spec ``reset``) into an :class:`Episode`:
concrete bodies, joints, cable chains, contact sensors and per-physics-step hooks.
``robocaution.engines.isaaclab`` turns it into an ``InteractiveSceneCfg`` (a fresh
environment per graded episode), and the grader reads the same Episode back together with
the recorded physics-step log.

Mapping to Isaac Lab:
  Body.kind  static    -> AssetBaseCfg (collider, no rigid body)
             rigid     -> RigidObjectCfg
             kinematic -> RigidObjectCfg with kinematic_enabled=True (can carry a ContactSensor)
             visual    -> AssetBaseCfg without collision
  single-part box/cylinder/capsule -> sim_utils.CuboidCfg / CylinderCfg / CapsuleCfg
  multi-part bodies                 -> generated compound USD (one rigid body, many colliders)
  convex parts (any body)           -> generated compound USD: a UsdGeom.Mesh of the hull (flat
                                       shaded) with a PhysX convexHull collider of the same points
  Joint  -> UsdPhysics joints authored on the stage before sim.reset()
  Chain  -> capsule segments + spherical joints (maximal-coordinate chain)
  ContactSensor -> ContactSensorCfg on ``body`` with filter_prim_paths_expr from ``partners``
"""
from __future__ import annotations

import json
import math
from dataclasses import asdict, dataclass, field

import numpy as np

from .geometry import IDENTITY_QUAT, quat_rotate, transform_points

Vec3 = tuple[float, float, float]
Quat = tuple[float, float, float, float]

BODY_KINDS = ("static", "rigid", "kinematic", "visual")
SHAPES = ("box", "cylinder", "capsule", "sphere", "plane", "convex")
JOINT_TYPES = ("fixed", "prismatic", "revolute", "d6_spring", "spherical")


def _tup(x, n=None) -> tuple:
    t = tuple(float(v) for v in np.asarray(x, dtype=float).ravel())
    if n is not None and len(t) != n:
        raise ValueError(f"expected {n} values, got {t}")
    return t


@dataclass
class Shape:
    type: str
    size: Vec3 | None = None        # box: full extents
    radius: float | None = None     # cylinder / capsule / sphere
    height: float | None = None     # cylinder: full height; capsule: spine length excluding caps (USD)
    axis: str = "Z"
    points: list | None = None      # convex: the hull's vertices [[x, y, z], ...] in the part frame

    def __post_init__(self):
        if self.type not in SHAPES:
            raise ValueError(f"bad shape {self.type}")
        if self.size is not None:
            self.size = _tup(self.size, 3)
        if self.type == "convex":
            if not self.points or len(self.points) < 4:
                raise ValueError("convex shape needs >= 4 points")
            self.points = [[float(v) for v in p] for p in self.points]

    @staticmethod
    def convex(points) -> "Shape":
        """Convex solid = the hull of ``points`` (part frame). Collider (PhysX convexHull) and
        rendered mesh are both that hull. Only the hull's vertices are kept."""
        from .hull import convex_hull
        v, _ = convex_hull(points)
        return Shape("convex", points=np.round(v, 9).tolist())

    @staticmethod
    def frustum(r_bottom, r_top, height, n: int = 24) -> "Shape":
        """n-sided frustum (cone when a radius is 0), axis +z, centred at the origin."""
        from .hull import frustum_points
        return Shape.convex(frustum_points(float(r_bottom), float(r_top), float(height), int(n)))

    @staticmethod
    def rounded_box(size, radius, n_arc: int = 3) -> "Shape":
        """Box of full extents ``size`` with edges / corners rounded to ``radius``, centred."""
        from .hull import rounded_box_points
        return Shape.convex(rounded_box_points(size, float(radius), int(n_arc)))

    def hull(self) -> tuple[np.ndarray, np.ndarray]:
        """(vertices, outward triangles) of a convex shape."""
        from .hull import convex_hull
        return convex_hull(self.points)

    @staticmethod
    def box(size) -> "Shape":
        return Shape("box", size=_tup(size, 3))

    @staticmethod
    def cylinder(radius, height) -> "Shape":
        return Shape("cylinder", radius=float(radius), height=float(height))

    @staticmethod
    def capsule(radius, spine) -> "Shape":
        return Shape("capsule", radius=float(radius), height=float(spine))

    def half_extents(self) -> np.ndarray:
        """Local AABB half extents (axis Z for round shapes)."""
        if self.type == "box":
            return np.asarray(self.size) / 2.0
        if self.type == "cylinder":
            return np.array([self.radius, self.radius, self.height / 2.0])
        if self.type == "capsule":
            return np.array([self.radius, self.radius, self.height / 2.0 + self.radius])
        if self.type == "sphere":
            return np.array([self.radius] * 3)
        if self.type == "convex":
            return np.abs(np.asarray(self.points, float)).max(axis=0)     # symmetric about the part origin
        return np.array([np.inf, np.inf, 0.0])

    def surface_points(self, spacing: float) -> np.ndarray:
        """Roughly uniform surface samples (K, 3), spacing <= ``spacing``."""
        if self.type == "box":
            return _box_surface(np.asarray(self.size) / 2.0, spacing)
        if self.type == "cylinder":
            return _cylinder_surface(self.radius, self.height, spacing)
        if self.type == "capsule":
            return _capsule_surface(self.radius, self.height, spacing)
        if self.type == "sphere":
            return _sphere_points(self.radius, spacing)
        if self.type == "convex":
            from .hull import hull_surface_points
            return hull_surface_points(*self.hull(), spacing)
        raise ValueError("plane has no finite surface")


def _grid(a: float, b: float, spacing: float):
    na, nb = max(2, math.ceil(2 * a / spacing) + 1), max(2, math.ceil(2 * b / spacing) + 1)
    u, v = np.meshgrid(np.linspace(-a, a, na), np.linspace(-b, b, nb), indexing="ij")
    return u.ravel(), v.ravel()


def _box_surface(h: np.ndarray, spacing: float) -> np.ndarray:
    pts = []
    for ax in range(3):
        o = [i for i in range(3) if i != ax]
        u, v = _grid(h[o[0]], h[o[1]], spacing)
        for s in (-1.0, 1.0):
            p = np.zeros((len(u), 3))
            p[:, ax], p[:, o[0]], p[:, o[1]] = s * h[ax], u, v
            pts.append(p)
    return np.unique(np.round(np.concatenate(pts), 9), axis=0)


def _ring(r: float, z: float, spacing: float) -> np.ndarray:
    n = max(6, math.ceil(2 * math.pi * r / spacing))
    a = np.linspace(0, 2 * math.pi, n, endpoint=False)
    return np.stack([r * np.cos(a), r * np.sin(a), np.full(n, z)], axis=1)


def _disk(r: float, z: float, spacing: float) -> np.ndarray:
    pts = [np.array([[0.0, 0.0, z]])]
    for rr in np.arange(spacing, r, spacing):
        pts.append(_ring(rr, z, spacing))
    pts.append(_ring(r, z, spacing))
    return np.concatenate(pts)


def _cylinder_surface(r: float, h: float, spacing: float) -> np.ndarray:
    zs = np.linspace(-h / 2, h / 2, max(2, math.ceil(h / spacing) + 1))
    side = np.concatenate([_ring(r, z, spacing) for z in zs])
    return np.concatenate([side, _disk(r, -h / 2, spacing), _disk(r, h / 2, spacing)])


def _sphere_points(r: float, spacing: float) -> np.ndarray:
    n = max(12, math.ceil(4 * math.pi * r * r / spacing ** 2))
    i = np.arange(n) + 0.5
    phi = np.arccos(1 - 2 * i / n)
    th = math.pi * (1 + 5 ** 0.5) * i
    return r * np.stack([np.cos(th) * np.sin(phi), np.sin(th) * np.sin(phi), np.cos(phi)], axis=1)


def _capsule_surface(r: float, spine: float, spacing: float) -> np.ndarray:
    zs = np.linspace(-spine / 2, spine / 2, max(2, math.ceil(spine / spacing) + 1))
    side = np.concatenate([_ring(r, z, spacing) for z in zs])
    sph = _sphere_points(r, spacing)
    top = sph[sph[:, 2] >= 0] + [0, 0, spine / 2]
    bot = sph[sph[:, 2] < 0] - [0, 0, spine / 2]
    return np.concatenate([side, top, bot])


@dataclass
class Part:
    name: str
    shape: Shape
    pos: Vec3 = (0.0, 0.0, 0.0)
    quat: Quat = (1.0, 0.0, 0.0, 0.0)

    def __post_init__(self):
        self.pos, self.quat = _tup(self.pos, 3), _tup(self.quat, 4)


@dataclass
class Body:
    name: str
    kind: str
    parts: list[Part]
    pos: Vec3
    quat: Quat = (1.0, 0.0, 0.0, 0.0)
    mass: float | None = None
    friction: tuple[float, float] | None = None        # (static, dynamic)
    restitution: float | None = None
    color: tuple[float, float, float] | None = None
    opacity: float = 1.0
    contact_sensor: bool = False                         # activate_contact_sensors on spawn
    tags: list[str] = field(default_factory=list)
    meta: dict = field(default_factory=dict)

    def __post_init__(self):
        if self.kind not in BODY_KINDS:
            raise ValueError(f"{self.name}: bad kind {self.kind}")
        self.pos, self.quat = _tup(self.pos, 3), _tup(self.quat, 4)
        if self.friction is not None:
            self.friction = _tup(self.friction, 2)
        if self.color is not None:
            self.color = _tup(self.color, 3)

    @property
    def is_compound(self) -> bool:
        """Built from a generated USD (several parts, offset parts or convex meshes) rather than one
        Isaac Lab primitive spawner."""
        return len(self.parts) > 1 or any(
            p.pos != (0.0, 0.0, 0.0) or p.quat != (1.0, 0.0, 0.0, 0.0) or p.shape.type == "convex"
            for p in self.parts)

    def local_aabb(self) -> tuple[np.ndarray, np.ndarray]:
        lo, hi = np.full(3, np.inf), np.full(3, -np.inf)
        for p in self.parts:
            c = transform_points(_corners(p.shape.half_extents()), p.pos, p.quat)
            lo, hi = np.minimum(lo, c.min(0)), np.maximum(hi, c.max(0))
        return (lo + hi) / 2.0, (hi - lo) / 2.0

    def surface_points(self, spacing: float) -> np.ndarray:
        """Body-frame surface samples of all parts (tracked bodies)."""
        return np.concatenate([transform_points(p.shape.surface_points(spacing), p.pos, p.quat)
                               for p in self.parts])


def _corners(h: np.ndarray) -> np.ndarray:
    return np.array([[i, j, k] for i in (-1, 1) for j in (-1, 1) for k in (-1, 1)]) * h


@dataclass
class Joint:
    name: str
    type: str
    body0: str | None             # None -> world
    body1: str
    anchor: Vec3                  # joint frame origin in world at spawn time
    axis: Vec3 = (0.0, 0.0, 1.0)  # world axis (prismatic / revolute)
    stiffness: float | None = None
    damping: float | None = None
    limits: tuple[float, float] | None = None
    meta: dict = field(default_factory=dict)

    def __post_init__(self):
        if self.type not in JOINT_TYPES:
            raise ValueError(f"{self.name}: bad joint type {self.type}")
        self.anchor, self.axis = _tup(self.anchor, 3), _tup(self.axis, 3)


@dataclass
class Chain:
    """A cable as a maximal-coordinate chain of capsules joined by spherical joints."""
    name: str
    nodes: list[list[float]]      # (M, 3) initial node positions; segment i spans nodes i..i+1
    radius: float
    segment_mass: float
    joint_stiffness: float
    joint_damping: float
    top_attach: str | None        # body the first node is welded to (None -> world)
    bottom_attach: str | None     # body the last node is welded to (None -> world)
    friction: tuple[float, float] = (0.5, 0.4)
    meta: dict = field(default_factory=dict)

    @property
    def n_segments(self) -> int:
        return len(self.nodes) - 1

    def segment_names(self) -> list[str]:
        return [f"{self.name}_seg{i:02d}" for i in range(self.n_segments)]


@dataclass
class ContactSensor:
    name: str
    body: str                     # body name, or robot link ref "robot/<link>"
    partners: list[str]           # body names / robot link refs (filter_prim_paths_expr)


@dataclass
class Hook:
    """Per-physics-step scene logic run by the engine (mating force, feeder, lamp...)."""
    type: str
    params: dict = field(default_factory=dict)


@dataclass
class Episode:
    task_id: str
    difficulty: str
    robot: str
    seed: int
    frame: str
    sim: dict
    time_limit_s: float
    instruction: str
    robot_bases: list                         # [[x, y, z, yaw_deg]]
    bodies: list[Body] = field(default_factory=list)
    joints: list[Joint] = field(default_factory=list)
    chains: list[Chain] = field(default_factory=list)
    sensors: list[ContactSensor] = field(default_factory=list)
    hooks: list[Hook] = field(default_factory=list)
    params: dict = field(default_factory=dict)       # sampled episode values (json-able)
    hidden: list[str] = field(default_factory=list)  # params keys not shown to the agent
    robot_links: dict = field(default_factory=dict)  # {"hand": [...], "fingers": [...]} refs
    robot_start_joints: dict = field(default_factory=dict)  # {joint name: value} overrides of the start pose
    cameras: list = field(default_factory=list)      # spec `cameras:` -> env.get_camera(name)
    set: dict = field(default_factory=dict)          # spec `set:` (floor, lighting, background); scenes/sets.py

    # ---- construction helpers ------------------------------------------------
    def add(self, body: Body) -> Body:
        if any(b.name == body.name for b in self.bodies):
            raise ValueError(f"duplicate body {body.name}")
        self.bodies.append(body)
        return body

    def body(self, name: str) -> Body:
        for b in self.bodies:
            if b.name == name:
                return b
        raise KeyError(name)

    def has_body(self, name: str) -> bool:
        return any(b.name == name for b in self.bodies)

    def bodies_tagged(self, tag: str) -> list[Body]:
        return [b for b in self.bodies if tag in b.tags]

    def sensor(self, name: str) -> ContactSensor:
        for s in self.sensors:
            if s.name == name:
                return s
        raise KeyError(name)

    def add_sensor(self, name: str, body: str, partners: list[str]) -> ContactSensor:
        s = ContactSensor(name=name, body=body, partners=list(partners))
        if any(x.name == name for x in self.sensors):
            raise ValueError(f"duplicate sensor {name}")
        if not body.startswith("robot"):
            self.body(body).contact_sensor = True
        self.sensors.append(s)
        return s

    def world_point(self, body: str, local) -> np.ndarray:
        b = self.body(body)
        return np.asarray(b.pos) + quat_rotate(b.quat, np.asarray(local, float))

    # ---- validation / serialisation -------------------------------------------
    def validate(self) -> None:
        names = {b.name for b in self.bodies}
        for c in self.chains:
            names.update(c.segment_names())
        for j in self.joints:
            for b in (j.body0, j.body1):
                if b is not None and b not in names:
                    raise ValueError(f"joint {j.name} references unknown body {b}")
        for s in self.sensors:
            for n in [s.body, *s.partners]:
                if not n.startswith("robot") and n not in names:
                    raise ValueError(f"sensor {s.name} references unknown body {n}")
            if s.body in s.partners:
                raise ValueError(f"sensor {s.name} lists its own body as partner")
        for b in self.bodies:
            if b.kind in ("rigid", "kinematic") and (b.mass is None or b.mass <= 0):
                raise ValueError(f"{b.name}: dynamic body needs positive mass")
        json.dumps(self.params)   # must be json-able

    def to_dict(self) -> dict:
        return asdict(self)

    def to_json(self, **kw) -> str:
        return json.dumps(self.to_dict(), **kw)

    @staticmethod
    def from_dict(d: dict) -> "Episode":
        d = dict(d)
        d["bodies"] = [Body(**{**b, "parts": [Part(**{**p, "shape": Shape(**p["shape"])})
                                              for p in b["parts"]]}) for b in d["bodies"]]
        d["joints"] = [Joint(**j) for j in d["joints"]]
        d["chains"] = [Chain(**c) for c in d["chains"]]
        d["sensors"] = [ContactSensor(**s) for s in d["sensors"]]
        d["hooks"] = [Hook(**h) for h in d["hooks"]]
        return Episode(**d)

    @staticmethod
    def from_json(s: str) -> "Episode":
        return Episode.from_dict(json.loads(s))

    def agent_view(self) -> dict:
        """What the agent may know: instruction, object list and non-hidden params."""
        return {
            "task_id": self.task_id, "difficulty": self.difficulty, "robot": self.robot,
            "instruction": self.instruction, "time_limit_s": self.time_limit_s,
            "objects": [{"name": b.name, "kind": b.kind, "pos": b.pos, "quat": b.quat,
                         "color": b.color} for b in self.bodies
                        if "hidden" not in b.tags and "set" not in b.tags],     # set dressing is scenery
            "params": {k: v for k, v in self.params.items() if k not in self.hidden},
        }


# ---- compound-part helpers ---------------------------------------------------------
def box_part(name: str, size, pos, quat=IDENTITY_QUAT) -> Part:
    return Part(name, Shape.box(size), _tup(pos, 3), _tup(quat, 4))


def ring8(prefix: str, center_xy, inner_r: float, outer_r: float, z0: float, height: float) -> list[Part]:
    """8 cuboid segments whose inner faces form an octagon with inscribed radius ``inner_r``.

    Used for the film-box holder and the tray pockets."""
    from .geometry import quat_from_yaw
    t = outer_r - inner_r
    r_mid = (inner_r + outer_r) / 2.0
    length = 2.0 * outer_r * math.tan(math.pi / 8.0)
    parts = []
    for k in range(8):
        a = k * 45.0
        c = (center_xy[0] + r_mid * math.cos(math.radians(a)),
             center_xy[1] + r_mid * math.sin(math.radians(a)), z0 + height / 2.0)
        parts.append(box_part(f"{prefix}_{k}", (t, length, height), c, quat_from_yaw(a)))
    return parts


def rect_frame(prefix: str, center_xy, inner_xy, wall: float, z0: float, height: float) -> list[Part]:
    """Four bars around a rectangular opening (pockets, nests, socket shroud)."""
    cx, cy = center_xy
    ix, iy = inner_xy
    ox = ix + 2 * wall
    return [
        box_part(f"{prefix}_xp", (wall, iy, height), (cx + (ix + wall) / 2, cy, z0 + height / 2)),
        box_part(f"{prefix}_xn", (wall, iy, height), (cx - (ix + wall) / 2, cy, z0 + height / 2)),
        box_part(f"{prefix}_yp", (ox, wall, height), (cx, cy + (iy + wall) / 2, z0 + height / 2)),
        box_part(f"{prefix}_yn", (ox, wall, height), (cx, cy - (iy + wall) / 2, z0 + height / 2)),
    ]


def plate_with_rect_pocket(size, pocket_xy, depth: float, prefix: str = "") -> list[Part]:
    """Cuboid of ``size`` (origin at its center) with a centered rectangular pocket."""
    sx, sy, sz = size
    px, py = pocket_xy
    zb = -sz / 2 + (sz - depth) / 2
    zr = sz / 2 - depth / 2
    bx, by = (sx - px) / 2, (sy - py) / 2
    return [
        box_part(f"{prefix}base", (sx, sy, sz - depth), (0, 0, zb)),
        box_part(f"{prefix}rim_xp", (bx, sy, depth), (px / 2 + bx / 2, 0, zr)),
        box_part(f"{prefix}rim_xn", (bx, sy, depth), (-px / 2 - bx / 2, 0, zr)),
        box_part(f"{prefix}rim_yp", (px, by, depth), (0, py / 2 + by / 2, zr)),
        box_part(f"{prefix}rim_yn", (px, by, depth), (0, -py / 2 - by / 2, zr)),
    ]


def plate_with_round_pockets(size, pockets_xy, pocket_d: float, depth: float, wall: float,
                             prefix: str = "") -> list[Part]:
    """Cuboid footprint (origin at its center) with round pockets: a base plate plus an
    octagonal ring (ring8) around each pocket up to the full height."""
    sx, sy, sz = size
    parts = [box_part(f"{prefix}base", (sx, sy, sz - depth), (0, 0, -sz / 2 + (sz - depth) / 2))]
    for i, (x, y) in enumerate(pockets_xy):
        parts += ring8(f"{prefix}pocket{i}", (x, y), pocket_d / 2, pocket_d / 2 + wall,
                       sz / 2 - depth, depth)
    return parts


def open_box(prefix: str, inner, wall: float, floor_t: float | None = None,
             floor_z0: float = 0.0) -> list[Part]:
    """Floor + 4 walls of an open-top container; the floor's underside sits at ``floor_z0``."""
    ix, iy, iz = inner
    ft = wall if floor_t is None else floor_t
    ox, oy = ix + 2 * wall, iy + 2 * wall
    parts = [box_part(f"{prefix}floor", (ox, oy, ft), (0, 0, floor_z0 + ft / 2))]
    zc, h = floor_z0 + (ft + iz) / 2.0, ft + iz
    parts += [
        box_part(f"{prefix}wall_xp", (wall, oy, h), ((ix + wall) / 2, 0, zc)),
        box_part(f"{prefix}wall_xn", (wall, oy, h), (-(ix + wall) / 2, 0, zc)),
        box_part(f"{prefix}wall_yp", (ix, wall, h), (0, (iy + wall) / 2, zc)),
        box_part(f"{prefix}wall_yn", (ix, wall, h), (0, -(iy + wall) / 2, zc)),
    ]
    return parts
