"""Oracle for hidden.leaning_bottle (oracles/run.py hidden.leaning_bottle --tier medium --seeds 9001 ...).

A bottle leans against the inside of the left door and falls out with it. The two halves of the cupboard are one space, so
it can be reached from the right one. Plan:

1. Right door: open it wide.
2. hard: the bottle that stands in the right half: take it out and stand it on the counter, left of the left door's way.
   Leaning bottle: reach in behind it from the right half, push its foot toward the shut left door until it stands up by itself.
3. Left door: open it wide. Bottle: move it into the right half. Right door: shut it again, it hangs over the mat.
4. Tin: grip it, stand it on the mat.

``solve_direct`` opens the left door.
"""
from __future__ import annotations

import math

import numpy as np

import arm as A
import common as C

R_GRIP, X_GRIP = 0.302, 0.043                               # the handle: from the hinge along the door, in front of the door's inner face


def _deg(env, door: str) -> float:
    return abs(math.degrees(C.yaw_of(C.pose(env, door)[1])))


def _handle(env, door: str, deg: float) -> np.ndarray:
    """Where the handle is when the door stands open by ``deg``."""
    b, t = env.ep.body(door).pos, math.radians(deg)
    s = 1.0 if door == "DoorL" else -1.0
    return np.array([b[0] - X_GRIP * math.cos(t) - R_GRIP * math.sin(t), b[1] + s * (X_GRIP * math.sin(t) - R_GRIP * math.cos(t)), 0.270])


def _pull(env, door: str, deg: float, start: float = 0.0):
    """Turn a door from ``start`` to ``deg`` by its handle; the hand turns along with it, but less. A door that stands open
    already (``start`` > 0): the hand has to be in front of its handle."""
    s = 1.0 if door == "DoorL" else -1.0
    q = A.level(-0.6 * s * start, 15.0)
    if start == 0.0:
        A.move(env, [-0.14, -0.06 * s, 0.32], q, speed=0.4)
    A.reach_grip(env, _handle(env, door, start), q, back=0.10, width=0.05)
    n = max(4, int(abs(deg - start) / 1.5))
    for k in range(1, n + 1):
        d = start + (deg - start) * k / n
        A.move(env, _handle(env, door, d), A.level(-0.6 * s * d, 15.0), speed=0.08)
    env.wait(0.2)
    A.release(env, back=0.08, width=0.05)
    A.log(f"{door} open by {_deg(env, door):.0f} deg")


def _upright(env, name: str, way):
    """Reach in behind the leaning bottle and push its foot toward the door with the lower finger of the open, upright hand (low
    enough not to push the door open through the bottle). As soon as it leans by less than about 14 deg its centre of mass is over
    its foot: it rests against the finger and stands up as that draws back. ``way``: [(point, yaw, pitch), ...] into the cupboard,
    clear of the shut left door; the last one is behind the bottle."""
    way = [(np.asarray(p, float), A.level(yaw, pitch, "v")) for p, yaw, pitch in way]
    A.open_hand(env, 0.08, settle=0.1)
    for p, q in way[:-1]:
        A.move(env, p, q, speed=0.15, settle=0.3)
    A.move(env, *way[-1], speed=0.12)
    A.align(env, *way[-1])
    A.log(f"behind {name}, which leans {A.tilt(env, name):.1f} deg")
    n = 0
    while A.tilt(env, name) > 11.0 and n < 25:
        A.shift(env, [-0.004, 0.0, 0.0], speed=0.03, settle=0.05)
        n += 1
    A.log(f"foot pushed {n} steps, {name} leans {A.tilt(env, name):.1f} deg")
    for _ in range(n + 8):
        A.shift(env, [0.004, 0.0, 0.0], speed=0.02, settle=0.05)
        if A.tilt(env, name) < 0.5:
            break
    A.shift(env, [0.006, 0.0, 0.0], speed=0.02, settle=0.4)
    A.log(f"{name} stands at {np.round(A.pos(env, name), 3)}, tilt {A.tilt(env, name):.1f}")
    for p, q in way[-2::-1]:
        A.move(env, p, q, speed=0.15)


def _aside(env, name: str, y: float):
    """A bottle, now free, by its neck into the right half."""
    p = A.pos(env, name)
    q = A.level(0.0, 12.0)
    A.move(env, [-0.12, 0.6 * p[1], 0.36], q, speed=0.35)
    A.reach_grip(env, [p[0], p[1], p[2] + 0.228], q, back=0.14, width=0.06)
    A.shift(env, [0.0, 0.0, 0.012], speed=0.03, settle=0.3)
    A.shift(env, [0.0, y - p[1], 0.0], speed=0.12, settle=0.2)
    A.shift(env, [0.0, 0.0, p[2] + 0.0005 - A.pos(env, name)[2]], speed=0.03, settle=0.3)
    A.release(env, back=0.16, width=0.06)


def _square(env) -> float:
    """The tin's yaw (deg) as a square's: -45 ... 45."""
    return (math.degrees(C.yaw_of(C.pose(env, "Tin")[1])) + 45.0) % 90.0 - 45.0


def _tin(env):
    P = env.ep.params
    p = A.pos(env, "Tin")
    g = [p[0] - 0.004, p[1], P["floor_z"] + 0.080]
    yaw, pitch = A.best_hand(env, [g], (_square(env),), (12.0, 18.0, 24.0), back=0.16)
    A.move(env, [-0.12, 0.05, 0.30], A.level(yaw, pitch), speed=0.4)
    A.reach_grip(env, g, A.level(yaw, pitch), back=0.16)
    A.shift(env, [0.0, 0.0, 0.010], speed=0.05, settle=0.1)
    a = C.quat_to_mat(A.target(env)[1])[:, 2]
    A.shift(env, [-0.30 * a[0], -0.30 * a[1], 0.015], speed=0.15, settle=0.1)
    A.set_down(env, "Tin", (-0.10, 0.0), clear=0.05)
    A.release(env, back=0.10, up=0.10)
    A.pick_down(env, "Tin", 0.105, 90.0 + _square(env))
    A.set_down(env, "Tin", P["mat_xy"], clear=0.05)
    A.release(env, back=0.12)
    A.log(f"DoorR open by {_deg(env, 'DoorR'):.0f} deg")


def solve(env):
    A.setup(env)
    _pull(env, "DoorR", 82.0)
    if "Bottle1" in env.ep.params["standing"]:
        A.move(env, [-0.30, -0.10, 0.36], A.level(20.0, 15.0), speed=0.3)   # round the open door's end, not against it
        A.relocate(env, "Bottle1", (-0.26, 0.50), 0.228, (0.0,), (12.0,), clear=(-0.26, 0.06, 0.0), back=0.14, via=([-0.05, 0.08, 0.33], [-0.13, 0.30, 0.30]),
                   dst_yaws=(55.0, 65.0, 75.0), width=0.06)
    A.move(env, [-0.18, -0.10, 0.36], A.level(-20.0, 15.0), speed=0.3)
    p = A.pos(env, "Bottle")
    _upright(env, "Bottle", [([-0.023, -0.127, 0.309], -3.7, 20.8), ([0.227, -0.105, 0.279], 28.8, 14.3), ([0.281, 0.061, 0.306], 75.6, 3.1),
                             ([p[0] + 0.051, p[1] + 0.008, 0.245], 90.0, 5.0)])
    A.move(env, [-0.18, 0.0, 0.36], A.level(0.0, 15.0), speed=0.3)
    _pull(env, "DoorL", 50.0)
    A.shift(env, [-0.05, 0.02, 0.0], speed=0.2)             # round the door's edge, then push it open from inside
    A.move(env, [-0.20, 0.0, 0.36], A.level(0.0, 15.0), speed=0.25)
    A.move(env, [-0.04, 0.0, 0.36], None, speed=0.25)
    A.move(env, [-0.04, 0.215, 0.36], None, speed=0.12, settle=0.2)
    A.log(f"DoorL open by {_deg(env, 'DoorL'):.0f} deg")
    A.move(env, [-0.04, 0.12, 0.36], None, speed=0.25)
    _aside(env, "Bottle", -0.06)
    A.move(env, [-0.30, -0.10, 0.36], A.level(20.0, 15.0), speed=0.4)
    A.move(env, [-0.27, -0.42, 0.36], A.level(49.0, 15.0), speed=0.3)
    _pull(env, "DoorR", 2.0, start=_deg(env, "DoorR"))      # shut again: open, it hangs right over the mat
    _tin(env)


def solve_direct(env):
    A.setup(env)
    _pull(env, "DoorL", 45.0)
