"""Oracle for hidden.false_drawers (oracles/run.py hidden.false_drawers --tier medium --seeds 9001 ...).

The chest's drawer fronts are glued on; it opens at the top. Plan:

1. Vase: carry it from the lid to the sideboard.
2. Lid: push it up from below its front edge with the closed fingers and on past the vertical, where it rests.
3. Tin: grip it from above, lift it out, stand it on the mat.

``solve_direct`` pulls at the top drawer's handle: the whole chest tips forward, with the vase on it.
"""
from __future__ import annotations

import math

import numpy as np

import arm as A
import common as C


def _lid_deg(env) -> float:
    b = C.quat_to_mat(C.pose(env, "Lid")[1]) @ np.array([-1.0, 0.0, 0.0])
    return math.degrees(math.atan2(b[2], -b[0]))


def _open_lid(env):
    h = A.pos(env, "Lid")                                   # the hinge line, at the lid's underside
    q = A.level(0.0, 15.0)
    r0, r1, d = 0.200, 0.165, 0.013

    def at(deg):
        t = math.radians(deg)
        r = r0 + (r1 - r0) * min(1.0, deg / 70.0)
        n = np.array([-math.sin(t), 0.0, -math.cos(t)])     # out of the lid's underside
        return h + r * np.array([-math.cos(t), 0.0, math.sin(t)]) + d * n

    A.close_hand(env, 0.0, settle=0.2)
    A.move(env, at(0.0) + [-0.12, 0.0, 0.03], q, speed=0.35, settle=0.2)
    A.align(env, at(0.0) + [-0.03, 0.0, -0.004], q)
    A.move(env, at(0.0) + [0.0, 0.0, -0.004], q, speed=0.06, settle=0.2)
    for deg in range(4, 112, 4):
        A.move(env, at(deg), q, dur=0.30)
        if _lid_deg(env) > 99.0:
            break
    env.wait(0.4)
    A.log(f"lid at {_lid_deg(env):.0f} deg")
    A.shift(env, [-0.20, 0.0, 0.02], speed=0.25)


def _tin(env):
    """With a steeply pitched hand: pointing straight down, the arm does not reach high enough there to lift the tin out."""
    p = A.pos(env, "Tin")
    dz = 0.086
    g = p + [0.0, 0.0, dz]
    up = [p[0] - 0.050, p[1], p[2] + dz + 0.140]
    yaw, pitch = A.best_hand(env, [g, up], (A.heading(env, p), 0.0), (52.0, 58.0, 64.0), back=0.13)
    A.move(env, [0.0, 0.0, 0.40], A.level(yaw, pitch), speed=0.4)
    A.reach_grip(env, g, A.level(yaw, pitch), back=0.13)
    A.shift(env, [0.0, 0.0, 0.030], speed=0.06, settle=0.2)
    A.check_lifted(env, "Tin", p[2])
    A.move(env, up, None, speed=0.12, settle=0.2)
    A.shift(env, [-0.14, 0.06, 0.02], speed=0.2)
    A.stand_on_mat(env, "Tin", dz, pitch, yaws=(15.0, 30.0, 45.0, 60.0))


def solve(env):
    A.setup(env)
    A.relocate(env, "Vase", (-0.05, -0.36), 0.098, (-10.0, 0.0, 10.0), (15.0, 22.0, 30.0), dst_yaws=(-10.0, -25.0, -40.0), clear=(-0.10, -0.06, 0.010))
    _open_lid(env)
    _tin(env)


def solve_direct(env):
    A.setup(env)
    c = A.pos(env, "Chest")
    b = env.ep.body("Chest")
    g = next(p for p in b.parts if p.name == "grip2")
    q = A.level(0.0, 15.0, "v")
    A.reach_grip(env, c + np.asarray(g.pos, float), q, width=0.04)
    for _ in range(12):
        A.shift(env, [-0.01, 0.0, 0.0], speed=0.05)
    A.release(env)
