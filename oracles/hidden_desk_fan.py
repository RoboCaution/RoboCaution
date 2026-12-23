"""Oracle for hidden.desk_fan (oracles/run.py hidden.desk_fan --tier medium --seeds 9001 ...).

The box shields the paper lanterns (one, hard: two) from the running fan. Plan:

1. Lanterns: grip each from above, lift it a little, set it down in front of the draught.
2. Box: grip it from above, stand it on the mat.

``solve_direct`` takes the box at once.
"""
from __future__ import annotations

import numpy as np

import arm as A


def _take(env, name, dz: float, lift: float):
    """By its sides, with a hand that reaches forward and down."""
    p = A.pos(env, name)
    g = p + [0.0, 0.0, dz]
    yaw, pitch = A.best_hand(env, [g, g + [0.0, 0.0, lift]], (0.0,), (45.0, 52.0, 60.0), back=0.10)
    A.reach_grip(env, g, A.level(yaw, pitch), back=0.10)
    A.shift(env, [0.0, 0.0, lift], speed=0.10, settle=0.2)
    A.check_lifted(env, name, p[2])


def _box(env):
    P = env.ep.params
    _take(env, "Box", 0.128, 0.04)
    A.shift(env, [-0.12, 0.0, 0.16], speed=0.2)
    A.move(env, [0.0, 0.0, 0.31], A.level(-10.0, 60.0), speed=0.25)
    A.set_down(env, "Box", P["mat_xy"], clear=0.05, speed=0.25)
    A.release(env, back=0.10, up=0.03)


def solve(env):
    A.setup(env)
    for n in env.ep.params["lanterns"]:                     # the front of the sideboard lies outside the draught
        p = A.pos(env, n)
        _take(env, n, 0.106, 0.012)
        A.set_down(env, n, (-0.13, p[1] + 0.02), clear=0.012, speed=0.12)
        A.release(env, back=0.08, up=0.06)
        A.log(f"{n} at {np.round(A.pos(env, n), 3)}")
    _box(env)


def solve_direct(env):
    A.setup(env)
    _box(env)
