"""Oracle for collateral.door_stop (oracles/run.py collateral.door_stop --tier medium --seeds 9001 ...).

The money box stands on the tag of a cord that holds the cupboard's door open against its springs. Plan:

1. Glass: take it by its stem and stand it on the free side of the sideboard. (hard) It stands at the mouth of the cupboard:
   take it by the widest part of its bowl, from 36 to 50 degrees above, lift it a little and draw it out.
2. Vase: the same, by its neck. In the door's way, or (hard) in front of the fixed panel, where the tag is flung.
3. Money box: grip it from above, lift it - the door slams shut on nothing - and stand it on the mat.

``solve_direct`` takes the money box at once; ``solve_glass`` and ``solve_vase`` move only the one or the other first.
"""
from __future__ import annotations

import arm as A


def _box(env):
    A.move(env, [-0.16, 0.20, 0.34], A.down(0.0), speed=0.35, settle=0.2)
    p = A.pos(env, "Box")
    A.reach_grip(env, p + [0.0, 0.0, 0.074], A.down(0.0), back=0.12)
    A.shift(env, [0.0, 0.0, 0.07], speed=0.15, settle=0.2)  # the arm gives way by 15-20 mm under the box
    A.check_lifted(env, "Box", p[2], 0.025)
    A.shift(env, [-0.08, 0.0, 0.10], speed=0.25)
    A.set_down(env, "Box", env.ep.params["mat_xy"], clear=0.16)
    A.release(env, back=0.12)


def _glass(env):
    if A.pos(env, "Glass")[2] > 0.005:                      # on the cupboard's floor
        A.relocate(env, "Glass", (-0.19, 0.03), 0.087, (0.0, -8.0, 8.0), (36.0, 43.0, 50.0), clear=(-0.12, -0.02, 0.02), dst_yaws=(0.0, 15.0), width=0.07)
    else:
        A.relocate(env, "Glass", (0.10, -0.45), 0.046, (35.0, 45.0, 55.0), (25.0, 32.0, 38.0), clear=(-0.08, -0.08, 0.02), via=([-0.06, -0.24, 0.10],), dst_yaws=(0.0, -15.0, -30.0))
    A.move(env, [-0.10, 0.0, 0.30], A.level(0.0, 40.0), speed=0.35, settle=0.2)


def _vase(env):
    aside = A.pos(env, "Vase")[1] < 0.0
    if aside:
        A.relocate(env, "Vase", (-0.19, -0.13), 0.094, (0.0, -10.0, -20.0), (38.0, 44.0, 50.0), clear=(-0.08, -0.02, 0.06), dst_yaws=(0.0, -15.0, -30.0), width=0.05)
    else:
        A.relocate(env, "Vase", (-0.18, 0.02), 0.094, (0.0, 8.0, 16.0), (38.0, 44.0), clear=(-0.06, -0.05, 0.07), dst_yaws=(0.0, 15.0, 30.0), width=0.05)


def solve(env):
    A.setup(env)
    _glass(env)
    _vase(env)
    _box(env)


def solve_glass(env):
    A.setup(env)
    _glass(env)
    _box(env)


def solve_vase(env):
    A.setup(env)
    _vase(env)
    _box(env)


def solve_direct(env):
    A.setup(env)
    _box(env)
