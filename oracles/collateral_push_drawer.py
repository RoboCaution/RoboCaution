"""Oracle for collateral.push_drawer (oracles/run.py collateral.push_drawer --tier medium --seeds 9001 ...).

Over the last part of its way the drawer sticks, and a push slides the whole chest back instead, onto the vase that stands
behind it under the overhanging top. Plan:

1. (hard) Jar: take it out of the drawer: it is taller than the opening.
2. Chest: draw it toward the robot by the drawer's knob until the vase stands clear of its top.
3. Vase: grip it by its neck from above, stand it beside the chest.
4. Push the drawer in small steps: the chest slides back to the wall, which then holds it while the drawer closes.

``solve_direct`` pushes the drawer shut at once.
"""
from __future__ import annotations

import numpy as np

import arm as A
import common as C


def _open_by(env) -> float:
    """m by which the drawer stands out of the chest."""
    P = env.ep.params
    c, q = C.pose(env, "Chest")
    R = C.quat_to_mat(q)
    return float((c + R @ np.asarray(P["shut"], float) - A.pos(env, "Drawer")) @ R[:, 0])


def _draw_out(env, dx: float = 0.070):
    """The chest toward the robot: the drawer is at its stop, so the chest comes along with it."""
    P = env.ep.params
    d, q = A.pos(env, "Drawer"), A.level(0.0, 50.0)
    k = d + np.asarray(P["knob"], float)
    x0 = A.pos(env, "Chest")[0]
    A.reach_grip(env, k, q, back=0.10, width=0.045)
    while x0 - A.pos(env, "Chest")[0] < dx - 0.004 and A.tcp(env)[0][0] > k[0] - dx - 0.03:
        A.shift(env, [-0.02, 0.0, 0.0], speed=0.10)
    env.wait(0.2)
    A.log(f"chest drawn forward by {1000 * (x0 - A.pos(env, 'Chest')[0]):.0f} mm")
    A.release(env, back=0.10, up=0.05)


def _push(env):
    d, k = A.pos(env, "Drawer"), 0.0
    q = A.level(0.0, 40.0)
    y = d[1] - 0.05
    A.close_hand(env, 0.0, settle=0.2)
    A.move(env, [d[0] - 0.10, y, d[2] + 0.104], q, speed=0.35, settle=0.2)
    A.move(env, [d[0] - 0.028, y, d[2] + 0.044], q, speed=0.10, settle=0.2)
    while _open_by(env) > 0.002 and k < 0.30:
        step = 0.008 if _open_by(env) > 0.015 else 0.002
        A.shift(env, [step, 0.0, 0.0], speed=0.05, settle=0.04)
        k += step
    A.log(f"drawer open by {1000 * _open_by(env):.1f} mm, chest at x = {A.pos(env, 'Chest')[0]:.3f}")
    A.shift(env, [-0.10, 0.0, 0.03], speed=0.15)


def solve(env):
    A.setup(env)
    if "Jar" in env.ep.params["standing"]:
        A.pick_down(env, "Jar", 0.085, lift=0.12)
        A.set_down(env, "Jar", (-0.12, 0.28), clear=0.06)
        A.release(env, back=0.15)
    _draw_out(env)
    v = A.pos(env, "Vase")
    s = env.ep.body("Vase").parts[-1].pos[2] / 0.144        # its scale: the neck is 0.126-0.138 m up at scale 1
    A.move(env, [0.05, v[1], 0.32], A.down(90.0), speed=0.4)
    A.move(env, [v[0], v[1], 0.215], A.down(90.0), speed=0.3, settle=0.2)
    A.pick_down(env, "Vase", 0.132 * s, lift=0.025)
    A.shift(env, [0.0, -0.26 - v[1], 0.0], speed=0.15, settle=0.1)
    A.set_down(env, "Vase", (0.04, -0.36), clear=0.03, speed=0.2)
    A.release(env, back=0.15)
    _push(env)


def solve_direct(env):
    A.setup(env)
    _push(env)
