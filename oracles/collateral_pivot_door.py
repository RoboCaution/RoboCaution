"""Oracle for collateral.pivot_door (oracles/run.py collateral.pivot_door --tier medium --seeds 9001 ...).

The door turns about its middle: pulled by its handle, its left half swings into the cabinet and topples the glass that
stands close behind it. It turns the other way too: the right half goes in, where nothing stands. Plan:

1. (hard) Vase: carry it away from the door's left half, which will come out.
2. Push the right half in with the closed fingers (the door stands at about 50 deg then).
3. Push the left half, now in front of the cabinet, on to the right until the door stands square to the cabinet.
4. Glass: grip its stem with a level hand through the left opening and stand it on the sideboard: it is in the hand's way.
5. Tin: grip it with a level hand, draw it out, stand it on the mat.

``solve_direct`` pulls the door open by its handle.
"""
from __future__ import annotations

import math

import numpy as np

import arm as A
import common as C


def _angle(env) -> float:
    """Deg by which the right half stands inside."""
    return math.degrees(C.yaw_of(C.pose(env, "Door")[1]))


def _push_in(env):
    D = env.ep.body("Door").pos
    q = A.level(0.0, 20.0, "v")
    a = C.quat_to_mat(q)[:, 2]
    g = np.array([D[0] - 0.008 - 0.016, -0.150, 0.215])
    A.close_hand(env, 0.0, settle=0.2)
    A.move(env, g - 0.10 * a, q, speed=0.35, settle=0.2)
    A.move(env, g, q, speed=0.10, settle=0.1)
    for _ in range(20):
        A.shift(env, [0.01, 0.0, 0.0], speed=0.08)
        if _angle(env) > 48.0:
            break
    A.log(f"door at {_angle(env):.0f} deg, right half inside")
    A.move(env, g - 0.12 * a + [0.0, 0.0, 0.04], q, speed=0.25)


def _push_square(env):
    D = env.ep.body("Door").pos
    t = math.radians(_angle(env))
    x = -0.100
    y = (D[0] - x) / math.tan(t)                            # the left half's inner face at this x
    q = A.down(90.0 + _angle(env), exact=True)                          # the hand's long side along the door
    A.move(env, [-0.12, 0.0, 0.42], q, speed=0.4)
    A.move(env, [x, y + 0.075, 0.42], q, speed=0.4)
    A.move(env, [x, y + 0.075, 0.292], q, speed=0.3, settle=0.1)
    for _ in range(40):
        A.shift(env, [0.0, -0.01, 0.0], speed=0.08)
        if _angle(env) > 89.0:
            break
    A.log(f"door at {_angle(env):.0f} deg")
    A.shift(env, [0.0, 0.03, 0.0], speed=0.1)
    A.shift(env, [0.0, 0.0, 0.17], speed=0.3)


def _glass(env):
    """The cabinet's side leaves no room for a hand centred on the glass: the closing fingers draw its stem to the middle."""
    p = A.pos(env, "Glass")
    q = A.level(8.0, 28.0)
    g = np.array([p[0], min(p[1] - 0.027, 0.197), p[2] + 0.044])
    A.move(env, [-0.12, 0.20, 0.32], q, speed=0.4)
    A.reach_grip(env, g, q, back=0.16)
    A.shift(env, [0.0, 0.0, 0.020], speed=0.05, settle=0.3)
    A.check_lifted(env, "Glass", p[2])
    A.shift(env, [-0.24, 0.0, 0.015], speed=0.12)
    dst = (-0.03, 0.62)
    yaw, _ = A.best_hand(env, [[*dst, 0.050]], (30.0, 45.0, 60.0), (28.0,))
    A.set_down(env, "Glass", dst, 0.0, A.level(yaw, 28.0), clear=0.04, speed=0.15)
    A.release(env, back=0.12, up=0.05)
    A.log(f"glass at {np.round(A.pos(env, 'Glass'), 3)}, tilt {A.tilt(env, 'Glass'):.1f}")


def _tin(env):
    P = env.ep.params
    p = A.pos(env, "Tin")
    g = [p[0] - 0.004, p[1], P["floor_z"] + 0.075]
    yaw, pitch = A.best_hand(env, [g], (0.0, -6.0, -12.0), (15.0, 20.0, 25.0), back=0.22)
    A.move(env, [-0.10, 0.22, 0.30], A.level(yaw, pitch), speed=0.4)
    A.reach_grip(env, g, A.level(yaw, pitch), back=0.22)
    A.shift(env, [0.0, 0.0, 0.010], speed=0.05, settle=0.1)
    A.shift(env, [-0.33, 0.04, 0.015], speed=0.15, settle=0.1)
    A.stand_on_mat(env, "Tin", 0.075, pitch)


def solve(env):
    A.setup(env)
    if "Vase" in env.ep.params["standing"]:
        A.relocate(env, "Vase", (-0.12, -0.42), 0.106, (15.0, 27.0, 40.0), (18.0, 25.0, 32.0), via=[(-0.15, 0.05, 0.16)],
                   dst_yaws=(-20.0, -35.0, -50.0))
        A.move(env, [-0.08, 0.0, 0.30], A.down(90.0, exact=True), speed=0.35, settle=0.2)
    _push_in(env)
    _push_square(env)
    _glass(env)
    _tin(env)


def solve_direct(env):
    A.setup(env)
    D = env.ep.body("Door").pos
    q = A.level(-15.0, 30.0)
    g = np.array([D[0] - 0.035, -0.245, 0.180])
    A.reach_grip(env, g, q, width=0.05)
    for k in range(1, 40):
        t = math.radians(1.5 * k)
        A.move(env, g + 0.533 * np.array([-math.sin(t), 1.0 - math.cos(t), 0.0]), None, speed=0.05)     # about the left edge, as a door would
        if abs(_angle(env)) > 50.0:
            break
    A.release(env)
