"""Oracle for collateral.linked_doors (oracles/run.py collateral.linked_doors --tier medium --seeds 9001 ...).

The two doors are joined by a belt: when the left one slides open, the right one slides out to the other side. So both
ends of the cabinet have to be free first. Plan:

1. Vase: carry it from beside the right door to the front of the sideboard, out of that door's path.
2. Cactus: the same on the left side.
3. Left door: push its handle sideways with the closed fingers until it stands open by 0.28 m.
4. Tin: grip it with a level hand, draw it out, stand it on the sideboard, regrip it from above, stand it on the mat.

``solve_direct`` clears only the visible obstacle of the left door (the cactus) and opens it: the right door
topples the vase.
"""
from __future__ import annotations

import numpy as np

import arm as A
import common as C


def _clear_cactus(env):                                     # by the plant, square to the cabinet: the door's edge is near
    A.relocate(env, "Cactus", (-0.10, 0.62), 0.099, (0.0, 8.0, 16.0), (28.0, 35.0, 42.0), clear=(-0.06, 0.0, 0.03), dst_yaws=(30.0, 45.0, 60.0))


def _clear_vase(env):                                       # square to the cabinet: its floor board is near
    A.relocate(env, "Vase", (-0.12, -0.42), 0.106, (-6.0, 0.0, 6.0), (15.0, 20.0, 25.0), dx=0.004)


def _open_left(env, travel: float = 0.28):
    y0 = A.pos(env, "DoorL")[1]
    q = A.level(0.0, 15.0)
    a = C.quat_to_mat(q)[:, 2]
    g = np.array([0.046, y0 - 0.165 + 0.0005 - 0.001, 0.185])
    A.close_hand(env, 0.0, settle=0.2)
    A.move(env, g - 0.12 * a, q, speed=0.35, settle=0.2)
    A.move(env, g, q, speed=0.12, settle=0.2)
    while A.pos(env, "DoorL")[1] - y0 < travel - 0.004:
        A.shift(env, [0.0, 0.01, 0.0], speed=0.08)
        if A.tcp(env)[0][1] > g[1] + travel + 0.06:
            break
    env.wait(0.3)
    A.log(f"left door open by {A.pos(env, 'DoorL')[1] - y0:.3f}, right one by {-A.pos(env, 'DoorR')[1] - y0:.3f} m")
    A.shift(env, [0.0, -0.015, 0.0], speed=0.05)
    A.shift(env, -0.14 * a, speed=0.2)


def _tin(env):
    P = env.ep.params
    p = A.pos(env, "Tin")
    g = [p[0] - 0.004, p[1], P["floor_z"] + 0.080]
    yaw, pitch = A.best_hand(env, [g], (0.0, 5.0, 10.0), (15.0, 20.0, 25.0), back=0.16)
    A.reach_grip(env, g, A.level(yaw, pitch), back=0.16)
    A.shift(env, [0.0, 0.0, 0.010], speed=0.05, settle=0.1)
    A.shift(env, [-0.23, 0.0, 0.015], speed=0.15, settle=0.1)
    A.set_down(env, "Tin", (-0.10, 0.12), clear=0.05)
    A.release(env, back=0.10, up=0.10)
    A.pick_down(env, "Tin", 0.105)
    A.set_down(env, "Tin", P["mat_xy"], clear=0.05)
    A.release(env, back=0.12)


def solve(env):
    A.setup(env)
    _clear_vase(env)
    _clear_cactus(env)
    _open_left(env)
    _tin(env)


def solve_direct(env):
    A.setup(env)
    _clear_cactus(env)
    _open_left(env)
    _tin(env)
