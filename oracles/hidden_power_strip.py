"""Oracle for hidden.power_strip (oracles/run.py hidden.power_strip --tier medium --seeds 9001 ...).

The strip's switch starts the desk fan together with the radio. Plan:

1. Lanterns (one, hard: two): grip each from above, set it down in front of the draught.
2. Button: push it down with the closed fingertips until it latches, let go.

``solve_direct`` pushes the button at once.
"""
from __future__ import annotations

import numpy as np

import arm as A


def _button(env):
    P = env.ep.params
    top = A.pos(env, "Button") + [0.0, 0.0, P["button_h"]]
    q = A.down(0.0)
    A.close_hand(env, 0.0, settle=0.1)
    A.move(env, top + [0.0, 0.0, 0.10], q, speed=0.35, settle=0.3)
    A.approach(env, top + [0.0, 0.0, 0.10], top + [0.0, 0.0, 0.015], q, speed=0.10)
    for _ in range(30):
        A.shift(env, [0.0, 0.0, -0.002], speed=0.03)
        if P["button_rest"] - A.pos(env, "Button")[2] > 0.006:
            break
    env.wait(0.2)
    A.log(f"button down by {1000 * (P['button_rest'] - A.pos(env, 'Button')[2]):.1f} mm")
    A.shift(env, [0.0, 0.0, 0.12], speed=0.20)
    env.wait(3.0)


def solve(env):
    A.setup(env)
    for n in env.ep.params["lanterns"]:                     # the front of the sideboard lies outside the draught
        p = A.pos(env, n)
        g = p + [0.0, 0.0, 0.082]                           # where it is widest; higher up the fingers squeeze it out of the hand
        yaw, pitch = A.best_hand(env, [g, g + [0.0, 0.0, 0.012]], (0.0,), (35.0, 40.0, 45.0), back=0.10)
        A.reach_grip(env, g, A.level(yaw, pitch), back=0.10, squeeze=0.056)
        A.shift(env, [0.0, 0.0, 0.012], speed=0.10, settle=0.2)
        A.check_lifted(env, n, p[2])
        A.set_down(env, n, (-0.13, p[1] + 0.02), clear=0.012, speed=0.12)
        A.release(env, back=0.08, up=0.06)
        A.log(f"{n} at {np.round(A.pos(env, n), 3)}")
    A.move(env, [-0.10, -0.10, 0.30], A.down(0.0), speed=0.35)
    _button(env)


def solve_direct(env):
    A.setup(env)
    _button(env)
