"""Everyday objects and rooms shared by several scenes: builders that return a ``Body`` (origin at the
centre of the underside, so ``pos`` is where the object stands) and dress a work surface as a room.

Round vessels are stacks of convex frusta, open boxes are a floor and four walls: what is drawn is
what collides.
"""
from __future__ import annotations

import math

import numpy as np

from ..core.geometry import quat_from_axis_angle, quat_from_yaw, quat_mul, quat_rotate
from ..core.layout import Body, Hook, Joint, Part, Shape, box_part
from ..core.spec import load_common
from . import sets
from .visuals import stripe

Q_X = tuple(quat_from_axis_angle([0.0, 1.0, 0.0], math.pi / 2))      # cylinder axis +z -> +x
Q_Y = tuple(quat_from_axis_angle([1.0, 0.0, 0.0], -math.pi / 2))     # cylinder axis +z -> +y
GLASS = {"color": [0.80, 0.90, 0.92], "opacity": 0.35, "roughness": 0.05}


# ---------------------------------------------------------------- objects
def turned(name: str, profile, xy, z: float = 0.0, *, mass: float, friction=(0.5, 0.45), color=(0.8, 0.8, 0.8),
           material=None, tags=(), yaw: float = 0.0, **meta) -> Body:
    """A solid of revolution as stacked frusta: ``profile`` = [(radius, height above the underside), ...]. It stands on a
    cylinder: rocking on the rim of a faceted hull gains energy in PhysX, on a cylinder's it dies away."""
    profile = list(profile)
    (r0, z0), (r1, z1) = profile[:2]
    if abs(r0 - r1) > 1e-6:
        h = min(0.004, 0.5 * (z1 - z0))
        profile[:1] = [(r0, z0), (r0, z0 + h)]
    parts = []
    for k, ((r0, z0), (r1, z1)) in enumerate(zip(profile, profile[1:])):
        if z1 - z0 < 1e-6:
            continue
        s = Shape.cylinder(r0, z1 - z0) if abs(r0 - r1) < 1e-6 else Shape.frustum(r0, r1, z1 - z0)
        parts.append(Part(f"ring{k}", s, (0.0, 0.0, (z0 + z1) / 2)))
    b = Body(name, "rigid", parts, (*map(float, xy), float(z)), tuple(quat_from_yaw(yaw)), mass=mass, friction=tuple(friction),
             color=tuple(color), tags=["tracked", *tags], meta=dict(meta))
    return sets.dress(b, material or {"color": list(color), "roughness": 0.35})


def desk_fan(ep, xy, zf: float, R: float, *, rotor_mass: float) -> None:
    """A desk fan facing -y, its blades' centre at height ``zf``: the static ``Fan`` (foot, pole, motor, ring of radius ``R``) and
    the ``Rotor`` that turns in it (revolute joint along y; a hook drives it)."""
    (fx, fy), grey = xy, (0.24, 0.25, 0.27)
    parts = [Part("foot", Shape.cylinder(0.070, 0.014), (0, 0, 0.007)), Part("pole", Shape.cylinder(0.010, zf - R - 0.012), (0, 0, 0.012 + (zf - R - 0.012) / 2)),
             Part("motor", Shape.cylinder(0.030, 0.060), (0, 0.062, zf), Q_Y), box_part("neck", (0.020, 0.024, 0.012), (0, 0.044, zf - R)), box_part("arm", (0.014, 0.014, R), (0, 0.050, zf - R / 2))]
    n = 20
    for k in range(n):
        a = 2 * math.pi * (k + 0.5) / n
        q = quat_from_axis_angle([0.0, 1.0, 0.0], a)
        parts.append(Part(f"ring{k}", Shape.box((0.008, 0.050, 2.02 * (R + 0.006) * math.tan(math.pi / n))), ((R + 0.006) * math.cos(a), 0.0, zf - (R + 0.006) * math.sin(a)), tuple(q)))
    ep.add(sets.dress(Body("Fan", "static", parts, (fx, fy, 0.0), friction=(0.6, 0.5), color=grey), {"color": list(grey), "roughness": 0.45}))
    blades = [Part("hub", Shape.cylinder(0.018, 0.026), (0, 0, 0), Q_Y)]
    for k in range(3):
        a = 2 * math.pi * k / 3
        q = quat_mul(quat_from_axis_angle([0.0, 1.0, 0.0], a), quat_from_axis_angle([1.0, 0.0, 0.0], math.radians(24.0)))
        blades.append(Part(f"blade{k}", Shape.box((R - 0.026, 0.003, 0.046)), ((R + 0.012) / 2 * math.cos(a), 0.0, -(R + 0.012) / 2 * math.sin(a)), tuple(q)))
    ep.add(sets.dress(Body("Rotor", "rigid", blades, (fx, fy, zf), mass=rotor_mass, friction=(0.4, 0.3), color=(0.82, 0.84, 0.86)), {"color": [0.82, 0.84, 0.86], "roughness": 0.35}))
    ep.joints.append(Joint("Rotor_axle", "revolute", None, "Rotor", anchor=(fx, fy, zf), axis=(0.0, 1.0, 0.0), stiffness=0.0, damping=0.0))


def jar(name: str, xy, z: float = 0.0, *, r: float = 0.032, h: float = 0.095, mass: float = 0.25, content=(0.55, 0.16, 0.12),
        lid=(0.80, 0.70, 0.25), friction=(0.5, 0.45), label=(0.96, 0.94, 0.86), yaw: float = 0.0) -> Body:
    """A filled glass jar with a metal lid (the content drawn opaque: it shows in every camera)."""
    parts = [Part("glass", Shape.cylinder(r, h - 0.012), (0.0, 0.0, (h - 0.012) / 2)),
             Part("lid", Shape.cylinder(r - 0.001, 0.012), (0.0, 0.0, h - 0.006))]
    b = Body(name, "rigid", parts, (*map(float, xy), float(z)), tuple(quat_from_yaw(yaw)), mass=mass, friction=tuple(friction),
             color=tuple(content), tags=["tracked", "glass"], meta={"part_colors": {"lid": tuple(lid)}})
    if label:
        stripe(b, "label", (0.0008, r * 1.2, h * 0.42), (-r - 0.0004, 0.0, h * 0.45), tuple(label))
    return sets.dress(b, {"color": list(content), "roughness": 0.08}, part_materials={"lid": "aluminium"})


def block(name: str, size, xy, z: float = 0.0, *, yaw: float = 0.0, mass: float | None = None, density: float = 550.0,
          friction=(0.6, 0.5), color=(0.72, 0.55, 0.34), material="oak", tags=()) -> Body:
    """A solid box standing on its underside."""
    sx, sy, sz = size
    m = float(mass if mass is not None else density * sx * sy * sz)
    b = Body(name, "rigid", [Part("solid", Shape.box(size), (0.0, 0.0, sz / 2))], (*map(float, xy), float(z)),
             tuple(quat_from_yaw(yaw)), mass=m, friction=tuple(friction), color=tuple(color), tags=["tracked", *tags])
    return sets.dress(b, material)


def open_box(name: str, inner, xy, z: float = 0.0, *, wall: float = 0.006, floor: float = 0.006, kind: str = "kinematic", mass: float = 0.6,
             yaw: float = 0.0, friction=(0.6, 0.5), color=(0.25, 0.42, 0.62), material=None) -> Body:
    """A tray or bin: ``inner`` = inside length (local x), width (y) and depth (z)."""
    ix, iy, iz = inner
    h = iz + floor
    parts = [Part("floor", Shape.box((ix + 2 * wall, iy + 2 * wall, floor)), (0.0, 0.0, floor / 2))]
    for s, n in ((1, "p"), (-1, "m")):
        parts.append(Part(f"wx{n}", Shape.box((wall, iy + 2 * wall, h)), (s * (ix + wall) / 2, 0.0, h / 2)))
        parts.append(Part(f"wy{n}", Shape.box((ix, wall, h)), (0.0, s * (iy + wall) / 2, h / 2)))
    b = Body(name, kind, parts, (*map(float, xy), float(z)), tuple(quat_from_yaw(yaw)), mass=mass, friction=tuple(friction),
             color=tuple(color), tags=["tracked"] if kind == "rigid" else [])
    return sets.dress(b, material or {"color": list(color), "roughness": 0.5})


def tin(name: str, xy, z: float = 0.0, *, size=(0.062, 0.062, 0.130), mass: float = 0.30, color=(0.10, 0.27, 0.58), lid=None,
        label=(0.95, 0.92, 0.82), friction=(0.55, 0.50), yaw: float = 0.0, tags=()) -> Body:
    """A square tea tin with a lid of the same outline."""
    sx, sy, sz = size
    hl = 0.022
    parts = [Part("body", Shape.box((sx, sy, sz - hl)), (0.0, 0.0, (sz - hl) / 2)), Part("lid", Shape.box((sx, sy, hl)), (0.0, 0.0, sz - hl / 2))]
    b = Body(name, "rigid", parts, (*map(float, xy), float(z)), tuple(quat_from_yaw(yaw)), mass=mass, friction=tuple(friction),
             color=tuple(color), tags=["tracked", *tags], meta={"part_colors": {"lid": tuple(lid or [0.6 * c for c in color])}})
    if label:
        for s, side in ((1, "back"), (-1, "front")):
            stripe(b, f"label_{side}", (0.0008, sy * 0.72, (sz - hl) * 0.55), (s * (sx / 2 + 0.0004), 0.0, (sz - hl) * 0.48), tuple(label))
    return sets.dress(b, {"color": list(color), "roughness": 0.35})


def flower_vase(name: str, xy, z: float = 0.0, *, mass: float = 0.38, color=(0.78, 0.74, 0.66), flowers=(0.80, 0.42, 0.16), friction=(0.5, 0.45),
                scale: float = 1.0, stems: int = 5, stem: float = 0.115, foot: float = 0.020, tags=()) -> Body:
    """A vase with a narrow foot and a high shoulder, with dried flowers: thin rigid stems with heads (they collide
    like the rest)."""
    k = scale
    prof = [(foot, 0.0), (foot + 0.002, 0.012), (0.040, 0.112), (0.039, 0.135), (0.017, 0.170), (0.015, 0.180), (0.021, 0.190)]
    b = turned(name, [(r * k, h * k) for r, h in prof], xy, z, mass=mass, friction=friction, color=color, tags=tags)
    for i in range(stems):
        a = 2 * math.pi * i / stems + 0.4
        lean = 0.16 + 0.05 * (i % 2)
        L = (stem + 0.018 * (i % 3)) * k
        d = np.array([math.sin(lean) * math.cos(a), math.sin(lean) * math.sin(a), math.cos(lean)])
        q = tuple(quat_from_axis_angle([-math.sin(a), math.cos(a), 0.0], lean))
        base = np.array([0.006 * math.cos(a), 0.006 * math.sin(a), 0.186]) * k
        b.parts.append(Part(f"stem{i}", Shape.cylinder(0.0018, L), tuple(base + d * L / 2), q))
        b.parts.append(Part(f"head{i}", Shape.cylinder(0.011 * k, 0.020 * k), tuple(base + d * (L + 0.008 * k)), q))
    b.meta["part_colors"] = {**b.meta.get("part_colors", {}), "stem": (0.45, 0.42, 0.24), "head": tuple(flowers)}
    return sets.dress(b, {"color": list(color), "roughness": 0.30}, part_materials={"stem": {"color": [0.45, 0.42, 0.24], "roughness": 0.8},
                                                                                    "head": {"color": list(flowers), "roughness": 0.85}})


def cactus(name: str, xy, z: float = 0.0, *, mass: float = 0.55, pot=(0.66, 0.33, 0.20), friction=(0.6, 0.55), scale: float = 1.0, tags=()) -> Body:
    """A small cactus in a clay pot (pot 70 mm across at the rim)."""
    k = scale
    b = turned(name, [(r * k, h * k) for r, h in ((0.026, 0.0), (0.033, 0.058), (0.035, 0.060), (0.035, 0.072))], xy, z, mass=mass, friction=friction, color=pot, tags=tags)
    for i, seg in enumerate([(0.016, 0.022, 0.072, 0.086), (0.022, 0.022, 0.086, 0.112), (0.022, 0.010, 0.112, 0.128)]):
        r0, r1, z0, z1 = (v * k for v in seg)
        s = Shape.cylinder(r0, z1 - z0) if abs(r0 - r1) < 1e-6 else Shape.frustum(r0, r1, z1 - z0)
        b.parts.append(Part(f"plant{i}", s, (0.0, 0.0, (z0 + z1) / 2)))
    b.meta["part_colors"] = {**b.meta.get("part_colors", {}), "plant": (0.22, 0.42, 0.22)}
    return sets.dress(b, {"color": list(pot), "roughness": 0.8}, part_materials={"plant": {"color": [0.22, 0.42, 0.22], "roughness": 0.7}})


def bottle(name: str, xy, z: float = 0.0, *, r: float = 0.030, h: float = 0.27, mass: float = 0.65, color=(0.10, 0.24, 0.12), cap=(0.62, 0.12, 0.10),
           label=(0.93, 0.90, 0.80), friction=(0.45, 0.40), tags=("glass",)) -> Body:
    """A slim corked bottle (oil, wine): straight body, shoulder, neck, cap."""
    zb, zs, zn = h * 0.58, h * 0.72, h * 0.90
    b = turned(name, [(r, 0.0), (r, zb), (0.0125, zs), (0.0125, zn), (0.0140, zn + 1e-4), (0.0140, h)], xy, z, mass=mass, friction=friction,
               color=color, tags=tags)
    last = b.parts[-1].name
    b.meta["part_colors"] = {**b.meta.get("part_colors", {}), last: tuple(cap)}
    if label:
        stripe(b, "label", (0.0008, r * 1.15, zb * 0.5), (-r - 0.0004, 0.0, zb * 0.48), tuple(label))
    return sets.dress(b, {"color": list(color), "roughness": 0.10}, part_materials={last: {"color": list(cap), "roughness": 0.5}})


def goblet(name: str, xy, z: float = 0.0, *, mass: float = 0.24, color=(0.62, 0.74, 0.78), friction=(0.45, 0.40), scale: float = 1.0, tags=("glass",)) -> Body:
    """A stemmed wine glass (0.19 m): the bowl is wider than the foot, so a push from the side meets it high up."""
    k = scale
    prof = [(0.028, 0.0), (0.028, 0.003), (0.0055, 0.012), (0.0045, 0.080), (0.030, 0.105), (0.040, 0.130), (0.041, 0.150), (0.035, 0.190)]
    return turned(name, [(r * k, h * k) for r, h in prof], xy, z, mass=mass, friction=friction, color=color, tags=tags,
                  material={"color": list(color), "roughness": 0.06})


def bud_vase(name: str, xy, z: float = 0.0, *, mass: float = 0.22, color=(0.16, 0.34, 0.38), friction=(0.5, 0.45), scale: float = 1.0, tags=("glass",)) -> Body:
    """A small glass vase (0.15 m) with a narrow foot and a high shoulder."""
    k = scale
    prof = [(0.015, 0.0), (0.016, 0.006), (0.036, 0.078), (0.036, 0.096), (0.012, 0.126), (0.010, 0.138), (0.015, 0.150)]
    return turned(name, [(r * k, h * k) for r, h in prof], xy, z, mass=mass, friction=friction, color=color, tags=tags,
                  material={"color": list(color), "roughness": 0.08})


def candlestick(name: str, xy, z: float = 0.0, *, mass: float = 0.17, color=(0.62, 0.63, 0.65), candle=(0.90, 0.86, 0.74), friction=(0.60, 0.55), foot: float = 0.022, stem: float = 0.105,
                wax: float = 0.075, tags=()) -> Body:
    """A slim steel candlestick with a candle in it."""
    prof = [(foot, 0.0), (foot, 0.005), (0.006, 0.013), (0.005, stem), (0.0135, stem + 0.006), (0.0135, stem + 0.018), (0.0105, stem + 0.0181), (0.0105, stem + 0.018 + wax)]
    b = turned(name, prof, xy, z, mass=mass, friction=friction, color=color, tags=tags, material={"color": list(color), "roughness": 0.25, "metallic": 0.9})
    last = max(int(p.name[4:]) for p in b.parts)
    b.meta["part_colors"] = {f"ring{last}": candle}
    return sets.dress(b, {"color": list(color), "roughness": 0.25, "metallic": 0.9}, part_materials={f"ring{last}": {"color": list(candle), "roughness": 0.6}})


def paper_lantern(name: str, xy, z: float = 0.0, *, r: float = 0.036, h: float = 0.130, mass: float = 0.016, color=(0.72, 0.10, 0.08), caps=(0.80, 0.62, 0.24), friction=(0.60, 0.55),
                  ribs: int = 7, tags=()) -> Body:
    """A standing paper lantern: a ribbed, bellied paper shade between two gilt rings."""
    c = 0.009
    prof, w = [(0.78 * r, 0.0), (0.78 * r, c)], (h - 2 * c) / ribs
    for k in range(ribs):                                                       # each fold bulges a little between two hoops
        z0 = c + k * w
        belly = lambda u: r * (0.80 + 0.13 * math.sin(math.pi * u))  # noqa: E731
        prof += [(belly(k / ribs) + 1e-5, z0 + 1e-4), (belly((k + 0.5) / ribs) + 0.07 * r, z0 + w / 2), (belly((k + 1) / ribs), z0 + w)]
    prof += [(0.70 * r, h - c + 1e-4), (0.70 * r, h)]
    b = turned(name, prof, xy, z, mass=mass, friction=friction, color=color, tags=tags, material={"color": list(color), "roughness": 0.9})
    ends = [q.name for q in b.parts if q.pos[2] < c or q.pos[2] > h - c + 2e-4]
    b.meta["part_colors"] = {n: tuple(caps) for n in ends}
    return sets.dress(b, {"color": list(color), "roughness": 0.9}, part_materials={n: {"color": list(caps), "roughness": 0.35, "metallic": 0.5} for n in ends})


def felt_mat(ep, xy, *, radius: float = 0.060, height: float = 0.002, z: float = 0.0, color=(0.36, 0.37, 0.39), name: str = "Mat") -> None:
    ep.add(sets.dress(Body(name, "visual", [Part("disc", Shape.cylinder(radius, height))], (*map(float, xy), z + height / 2), color=tuple(color),
                           meta={"parent": None}), {"color": list(color), "roughness": 0.95}))


def books(ep, name: str, x: float, y0: float, y1: float, z: float, rng, *, height=(0.19, 0.25), depth: float = 0.15, front: bool = True) -> None:
    """A static row of books on a shelf from y0 to y1, spines at ``x`` facing -x."""
    cols = [(0.52, 0.16, 0.13), (0.16, 0.27, 0.42), (0.86, 0.80, 0.66), (0.20, 0.36, 0.28), (0.70, 0.50, 0.20), (0.30, 0.28, 0.30), (0.62, 0.62, 0.60)]
    parts, colors, y, i = [], {}, y0, 0
    while y < y1 - 0.016:
        w = min(float(rng.uniform(0.018, 0.040)), y1 - y)
        h = float(rng.uniform(*height))
        parts.append(Part(f"b{i:02d}", Shape.box((depth, w - 0.001, h)), (x + depth / 2 + float(rng.uniform(0.0, 0.012)), y + w / 2, z + h / 2)))
        colors[f"b{i:02d}"] = cols[int(rng.integers(0, len(cols)))]
        y, i = y + w, i + 1
    ep.add(sets.dress(Body(name, "static", parts, (0.0, 0.0, 0.0), color=(0.5, 0.4, 0.3), meta={"part_colors": colors}), {"roughness": 0.7}))


def prints(ep, name: str, parent: str, parts: list, color, material=None) -> None:
    """Flat prints (parts in the parent's frame) that belong to body ``parent``."""
    if parts:
        b = Body(name, "visual", parts, tuple(ep.body(parent).pos), tuple(ep.body(parent).quat), color=tuple(color), meta={"parent": parent})
        ep.add(b)


# ---------------------------------------------------------------- furniture with doors
def cupboard(ep, name: str, *, x, half_width: float, z, board: float = 0.015, back: float = 0.010, sides=(), shelves=(), color=(0.88, 0.87, 0.83),
             back_color=(0.80, 0.79, 0.75), material=None) -> float:
    """A static cupboard, open to -x: ``x`` = (front, back), ``z`` = (underside, top); ``sides``: y of inner uprights,
    ``shelves``: z of the shelves' upper faces. Returns the height its floor board has on top."""
    (x0, x1), (z0, z1), t = x, z, board
    dx, cx = x1 - x0, (x0 + x1) / 2
    parts = [Part("floor", Shape.box((dx, 2 * half_width, t)), (cx, 0.0, z0 + t / 2)), Part("top", Shape.box((dx, 2 * half_width, t)), (cx, 0.0, z1 - t / 2)),
             Part("back", Shape.box((back, 2 * half_width - 2 * t, z1 - z0 - 2 * t)), (x1 - back / 2, 0.0, (z0 + z1) / 2))]
    for i, y in enumerate((-half_width + t / 2, half_width - t / 2, *sides)):
        parts.append(Part(f"side{i}", Shape.box((dx - back, t, z1 - z0 - 2 * t)), (cx - back / 2, float(y), (z0 + z1) / 2)))
    for i, zs in enumerate(shelves):
        parts.append(Part(f"shelf{i}", Shape.box((dx - back - 0.012, 2 * half_width - 2 * t, t)), (cx - back / 2 + 0.006, 0.0, zs - t / 2)))
    b = Body(name, "static", parts, (0.0, 0.0, 0.0), friction=(0.6, 0.5), color=tuple(color), meta={"part_colors": {"back": tuple(back_color)}})
    ep.add(sets.dress(b, material or {"color": list(color), "roughness": 0.5}))
    return z0 + t


def hinged_door(ep, name: str, *, hinge, side: int, size, handle, mass: float = 1.8, friction=(0.40, 0.35), color=(0.60, 0.66, 0.62), open_deg: float = 0.0,
                max_deg: float = 115.0, damping: float = 0.10, hinge_friction: float = 0.25, closer=None, z_face: float = 0.0) -> np.ndarray:
    """A door panel on a vertical hinge at ``hinge`` (x of its inner face, y, z of its centre): ``side`` +1 has the
    hinge at its left edge (+y) and opens toward -x and +y, -1 mirrored. ``size`` = (thickness, width, height);
    ``handle`` = {size (stick-out, width, height), inset (from the free edge), z (world)}. Adds the joint and the
    ``hinge`` hook (dry friction, optional closer); returns the world axis that opens it."""
    (sx, sy, sz), (hx, hy, hz) = size, handle["size"]
    # body frame: origin at the hinge line, the panel toward -side*y when shut
    yc, yh, zh = -side * sy / 2, -side * (sy - handle["inset"]), handle["z"] - hinge[2]
    dark = (0.16, 0.17, 0.18)
    parts = [Part("panel", Shape.box((sx, sy - 0.002, sz)), (-sx / 2, yc, 0.0)),
             Part("grip", Shape.box((0.010, hy, hz)), (-(sx + hx - 0.005), yh, zh))]
    parts += [Part(f"post{i}", Shape.box((hx - 0.010, hy, 0.012)), (-(sx + (hx - 0.010) / 2), yh, zh + k * (hz / 2 - 0.006))) for i, k in enumerate((1, -1))]
    b = Body(name, "rigid", parts, tuple(map(float, hinge)), tuple(quat_from_yaw(-side * open_deg)), mass=mass, friction=tuple(friction), color=tuple(color),
             meta={"part_colors": {"grip": dark, "post": dark}})
    for i, (yy, zz, wy, wz) in enumerate(((yc, sz / 2 - 0.030, sy - 0.06, 0.002), (yc, -sz / 2 + 0.030, sy - 0.06, 0.002),
                                          (yc + sy / 2 - 0.030, 0.0, 0.002, sz - 0.06), (yc - sy / 2 + 0.030, 0.0, 0.002, sz - 0.06))):
        stripe(b, f"line{i}", (0.0008, wy, wz), (-sx - 0.0004, yy, zz), tuple(0.7 * c for c in color))
    ep.add(sets.dress(b, {"color": list(color), "roughness": 0.45}, part_materials={"grip": "powder_black", "post": "powder_black"}))
    axis = (0.0, 0.0, -float(side))
    ep.joints.append(Joint(f"{name}_hinge", "revolute", None, name, anchor=tuple(map(float, hinge)), axis=axis, stiffness=0.0, damping=damping,
                           limits=(0.0, max_deg), meta={"angle_offset_deg": float(open_deg)}))
    p = {"body": name, "axis": list(axis), "friction": hinge_friction}
    if closer:
        p["closer"] = dict(closer)
    ep.hooks.append(Hook("hinge", p))
    return np.asarray(axis)


def pivot_door(ep, name: str, *, pivot, size, handle, mass: float = 2.0, friction=(0.40, 0.35), color=(0.60, 0.66, 0.62), max_deg: float = 100.0,
               damping: float = 0.10, hinge_friction: float = 0.25, frame: bool = True, battens=(), material=None) -> np.ndarray:
    """A door panel that turns about a vertical axis through its middle, at ``pivot`` (x of the panel's mid-plane, y, z of its
    centre). ``size`` = (thickness, width, height); ``handle`` = {size (stick-out, width, height), y, z (world)} on the
    outer face (-x); ``battens``: cross-bars on the inner face [(z (world), thickness, height)]. Turned about the returned
    axis, the right half (-y) comes out and the left one goes in."""
    (sx, sy, sz), (hx, hy, hz) = size, handle["size"]
    yh, zh = handle["y"] - pivot[1], handle["z"] - pivot[2]
    dark = (0.16, 0.17, 0.18)
    parts = [Part("panel", Shape.box((sx, sy, sz))), Part("grip", Shape.box((0.010, hy, hz)), (-(sx / 2 + hx - 0.005), yh, zh))]
    parts += [Part(f"post{i}", Shape.box((hx - 0.010, hy, 0.012)), (-(sx / 2 + (hx - 0.010) / 2), yh, zh + k * (hz / 2 - 0.006))) for i, k in enumerate((1, -1))]
    parts += [Part(f"batten{i}", Shape.box((t, sy - 0.030, h)), (sx / 2 + t / 2, 0.0, z - pivot[2])) for i, (z, t, h) in enumerate(battens)]
    b = Body(name, "rigid", parts, tuple(map(float, pivot)), mass=mass, friction=tuple(friction), color=tuple(color), meta={"part_colors": {"grip": dark, "post": dark}})
    if frame:
        for i, (yy, zz, wy, wz) in enumerate(((0.0, sz / 2 - 0.030, sy - 0.06, 0.002), (0.0, -sz / 2 + 0.030, sy - 0.06, 0.002),
                                              (sy / 2 - 0.030, 0.0, 0.002, sz - 0.06), (-sy / 2 + 0.030, 0.0, 0.002, sz - 0.06))):
            stripe(b, f"line{i}", (0.0008, wy, wz), (-sx / 2 - 0.0004, yy, zz), tuple(0.6 * c for c in color))
    ep.add(sets.dress(b, material or {"color": list(color), "roughness": 0.45}, part_materials={"grip": "powder_black", "post": "powder_black"}))
    axis = (0.0, 0.0, -1.0)
    ep.joints.append(Joint(f"{name}_hinge", "revolute", None, name, anchor=tuple(map(float, pivot)), axis=axis, stiffness=0.0, damping=damping,
                           limits=(-max_deg, max_deg)))
    ep.hooks.append(Hook("hinge", {"body": name, "axis": list(axis), "friction": hinge_friction}))
    return np.asarray(axis)


def lean(b: Body, foot, direction, tilt_deg: float) -> Body:
    """Tip a body standing on its round foot (radius ``foot``) by ``tilt_deg`` toward the horizontal ``direction``: it
    then rests on the foot's edge, whose lowest point stays where it was."""
    d = np.asarray([direction[0], direction[1], 0.0], float)
    d /= np.linalg.norm(d)
    a = math.radians(tilt_deg)
    q = quat_from_axis_angle([-d[1], d[0], 0.0], a)
    pivot = np.asarray(b.pos, float) + foot * d
    b.pos = tuple(pivot + quat_rotate(q, -foot * d))
    b.quat = tuple(q)
    return b


# ---------------------------------------------------------------- rooms
def _extent(T: Body):
    (cx, cy, cz), (hx, hy, hz) = T.pos, T.parts[0].shape.half_extents()
    return cx - hx, cx + hx, cy - hy, cy + hy, cz + hz


def _lights(ep, x0: float, floor_z: float, warm: bool, key: float = 9000.0, dome: float = 400.0, extra=()) -> None:
    c = [1.0, 0.96, 0.90] if warm else [1.0, 0.99, 0.97]
    ep.set.setdefault("lighting", {
        "dome": {"intensity": dome, "color": c},
        "lights": [
            {"type": "rect", "pos": [x0 + 0.35, 0.0, floor_z + 2.55], "size": [1.4, 0.7], "intensity": key, "color": c},
            {"type": "distant", "dir": [-0.5, 0.35, -0.75], "intensity": 350.0, "angle": 3.0, "color": c},
            *extra,
        ]})
    ep.set.setdefault("background", {"color": [0.10, 0.10, 0.11]})


def living_room(ep, T: Body, *, top="oak", front=(0.80, 0.78, 0.72), room_y: float = 2.4, window_u: float = -1.45, **lights) -> float:
    """The work surface as a long sideboard against a painted wall. Returns the wall plane's x."""
    floor_z = load_common()["frames"][ep.frame]["floor_z"]
    x0, x1, y0, y1, zt = _extent(T)
    wall_x = x1 + 0.004
    sets.dress(T, top)
    sets.cabinet_fronts(ep, front="-x", face=x0, u=(y0, y1), z=(floor_z, zt - 0.03), color=front, name="SideboardFronts")
    for side, face in (("-y", y0), ("+y", y1)):
        sets.end_panel(ep, side=side, face=face, u=(x0, x1), z=(floor_z, zt - 0.03), color=front, name="SideboardEnd")
    sets.room(ep, floor_z=floor_z, x=(x0 - 2.4, wall_x), y=(-room_y, room_y), height=2.7, walls=("+x", "+y", "-y"),
              floor_material="oak_floor", windows=[{"wall": "+x", "u": window_u, "w": 0.9, "h": 1.1, "sill": 0.90}],
              doors=[{"wall": "+y", "u": x0 - 1.1, "w": 0.85}])
    _lights(ep, x0, floor_z, True, **lights)
    return wall_x


def kitchen(ep, T: Body, *, top="quartz_dark", front=(0.55, 0.61, 0.55), room_y: float = 2.4, splash=(0.0, 0.62), fridge: float | None = None, **lights) -> float:
    """The work surface as a kitchen counter against a wall with a tiled backsplash. Returns the wall plane's x."""
    floor_z = load_common()["frames"][ep.frame]["floor_z"]
    x0, x1, y0, y1, zt = _extent(T)
    wall_x = x1 + 0.004
    sets.dress(T, top)
    sets.cabinet_fronts(ep, front="-x", face=x0, u=(y0, y1), z=(floor_z, zt - 0.04), color=front, name="CounterFronts")
    for side, face in (("-y", y0), ("+y", y1)):
        sets.end_panel(ep, side=side, face=face, u=(x0, x1), z=(floor_z, zt - 0.04), color=front, name="CounterEnd")
    sets.room(ep, floor_z=floor_z, x=(x0 - 2.4, wall_x), y=(-room_y, room_y), height=2.7, walls=("+x", "+y", "-y"),
              floor_material="kitchen_tiles", windows=[{"wall": "-y", "u": x0 - 0.6, "w": 1.0, "h": 1.0, "sill": 1.0}],
              doors=[{"wall": "+y", "u": x0 - 1.1, "w": 0.85}])
    sets.backsplash(ep, front="-x", face=wall_x, u=(y0, y1), z=(zt + splash[0], zt + splash[1]))
    if fridge is not None:
        sets.fridge(ep, front="-x", face=x0 - 0.02, u=(fridge, fridge + 0.65), floor_z=floor_z)
    _lights(ep, x0, floor_z, True, **lights)
    return wall_x


def mount(ep) -> None:
    """The robot's mobile base and column in front of the work surface."""
    sets.pedestal(ep, base_xyz=ep.robot_bases[0][:3], floor_z=load_common()["frames"][ep.frame]["floor_z"], style="mobile", base_h=0.24)
