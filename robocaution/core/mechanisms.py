"""Force laws of the mechanisms in the scenes (pure NumPy; applied by engines/isaaclab/mechanisms.py).

PhysX joints have no dry friction, so it is modelled here: a stiff spring to an anchor that slips along once the
force reaches the friction limit. A part then stays where it is left, without creeping under a small load."""
from __future__ import annotations

import math

import numpy as np

from .geometry import quat_conj, quat_mul, quat_rotate


def dry_friction(anchor: float | None, x: float, v: float, p: dict) -> tuple[float, float]:
    """(force, new anchor) of dry friction at coordinate ``x`` (m or rad) and rate ``v``: ``friction`` = the
    largest force, reached ``slack`` away from the anchor; ``stick_damping`` only acts while it sticks."""
    f_max = float(p.get("friction", 0.0))
    if f_max <= 0.0:
        return 0.0, x
    a = x if anchor is None else anchor
    k = f_max / float(p["slack"])
    F = -k * (x - a) - float(p.get("stick_damping", 0.0)) * v
    if abs(F) > f_max:
        F = math.copysign(f_max, F)
        a = x + F / k
    return F, a


def belt_force(sa: float, va: float, sb: float, vb: float, p: dict) -> float:
    """Pull (N) of the belt that joins two sliders so that sb = ratio * sa; it acts on slider b along the axis
    and with -ratio times on slider a. ``play`` (m): lost motion of the belt's clamp on b, which stands in the middle
    of it at the start; nothing is passed on until it is used up."""
    r = float(p.get("ratio", -1.0))
    gap, play = r * sa - sb, float(p.get("play", 0.0))
    if play > 0.0:
        if abs(gap) <= play:
            return 0.0
        gap -= math.copysign(play, gap)
        pull = p["stiffness"] * gap + p["damping"] * (r * va - vb)
        return max(0.0, pull) if gap > 0 else min(0.0, pull)
    return p["stiffness"] * gap + p["damping"] * (r * va - vb)


def hinge_angle(quat, quat_shut, axis) -> float:
    """Signed angle (rad) turned about ``axis`` from the shut pose."""
    d = quat_mul(np.asarray(quat, float), quat_conj(np.asarray(quat_shut, float)))
    a = 2.0 * math.atan2(float(np.dot(d[1:], np.asarray(axis, float))), float(d[0]))
    return (a + math.pi) % (2.0 * math.pi) - math.pi


def hinge_torque(ang: float, p: dict) -> float:
    """Torque (N m, positive opens) of a hinge apart from its friction. ``closer`` {torque, from}: a constant closing torque
    beyond ``from`` rad."""
    c = p.get("closer")
    if c and ang > c["from"]:
        return -c["torque"] * min(1.0, (ang - c["from"]) / 0.02)
    return 0.0


def magnet_pull(gap: float, p: dict) -> float:
    """Pull (N) between a magnet and a piece of steel ``gap`` m apart: ``force`` at contact, falling with the square of the
    distance (it is ``force`` / 4 at the gap ``fade``), none beyond ``reach``."""
    if gap > float(p["reach"]):
        return 0.0
    return float(p["force"]) / (1.0 + max(0.0, gap) / float(p["fade"])) ** 2


def box_blocks(a, b, center, quat, half) -> bool:
    """True if the segment from ``a`` to ``b`` passes through the box (centre, orientation, half extents)."""
    q = quat_conj(np.asarray(quat, float))
    p, d = quat_rotate(q, np.asarray(a, float) - center), quat_rotate(q, np.asarray(b, float) - np.asarray(a, float))
    lo, hi = 0.0, 1.0
    for x, v, h in zip(p, d, half):
        if abs(v) < 1e-12:
            if abs(x) > h:
                return False
            continue
        t0, t1 = sorted(((-h - x) / v, (h - x) / v))
        lo, hi = max(lo, t0), min(hi, t1)
    return lo <= hi
