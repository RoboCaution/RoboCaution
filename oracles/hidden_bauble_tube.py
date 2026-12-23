"""Oracle for hidden.bauble_tube (oracles/run.py hidden.bauble_tube --tier medium --seeds 9001 ...).

The tube has no bottom: lifted, it leaves the baubles behind. Raised by a few millimetres only it still holds them, and can
be slid round the vase to the mat. hard: twelve small baubles, which would scatter at once, and two presents beside the tube,
which hide its foot from the cameras: it leaves on the open side and goes round them.

``solve_direct`` lifts the tube and carries it to the mat.
"""
from __future__ import annotations

import numpy as np

import arm as A


def _grip(env):
    p = A.pos(env, "Tube")
    A.reach_grip(env, p + [0.0, 0.0, 0.125], A.down(90.0), back=0.12)
    return p


def solve(env):
    A.setup(env)
    P = env.ep.params
    m = np.asarray(P["mat_xy"], float)
    p = _grip(env)
    h = 0.003                                               # above where it stood
    v = A.pos(env, "Vase")
    way = [(v[0] - 0.15, v[1] - 0.12), (v[0] - 0.15, v[1] + 0.12), tuple(m)]
    if "Present0" in P["standing"]:                         # out on the open side, then round the presents
        way = [(p[0], p[1] - 0.175), (p[0] - 0.19, p[1] - 0.175), (p[0] - 0.19, p[1]), *way]
    err = lambda: h - (A.pos(env, "Tube")[2] - p[2])  # noqa: E731
    for _ in range(3):
        A.shift(env, [0.0, 0.0, err()], speed=0.02, settle=0.25)
    for w in way:
        n = 1 + int(np.linalg.norm(np.asarray(w) - A.pos(env, "Tube")[:2]) / 0.02)
        for k in range(n, 0, -1):
            t = A.pos(env, "Tube")
            d = (np.asarray(w) - t[:2]) / k
            A.shift(env, [d[0], d[1], max(-0.001, min(0.001, err()))], speed=0.05)
        A.log(f"tube at {np.round(A.pos(env, 'Tube'), 3)}, tilt {A.tilt(env, 'Tube'):.1f}")
    env.wait(0.3)
    for _ in range(3):
        e = m - A.pos(env, "Tube")[:2]
        A.shift(env, [e[0], e[1], 0.0], speed=0.03, settle=0.2)
    A.shift(env, [0.0, 0.0, 0.0005 - A.pos(env, "Tube")[2]], speed=0.02, settle=0.3)
    A.release(env, back=0.14)
    env.wait(6.0)                                            # the baubles roll to rest inside


def solve_direct(env):
    A.setup(env)
    m = env.ep.params["mat_xy"]
    _grip(env)
    A.shift(env, [0.0, 0.0, 0.12], speed=0.15)
    A.set_down(env, "Tube", m, clear=0.10)
    A.release(env, back=0.14)
