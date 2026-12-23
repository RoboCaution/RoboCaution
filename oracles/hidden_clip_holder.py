"""Oracle for hidden.clip_holder (oracles/run.py hidden.clip_holder --tier medium --seeds 9001 ...).

The clip holder is a strong magnet, the candlestick beside the mat is of steel: brought to the mat, the holder pulls it over.
Plan:

1. Candlestick: stand it well away from the mat (hard: the one on the way too).
2. Holder: grip it from above, stand it on the mat.

``solve_direct`` leaves the candlesticks where they are.
"""
from __future__ import annotations

import arm as A


def _candle(env, name, dst):
    """By its candle, just under the top."""
    A.relocate(env, name, dst, 0.170, (-20.0, 0.0, 20.0, 40.0), (40.0, 48.0, 56.0), clear=(-0.04, 0.0, 0.015), back=0.08, up=0.06, dst_yaws=(-20.0, 0.0, 20.0, 40.0, 60.0))


def _holder(env):
    P = env.ep.params
    A.pick_down(env, "Holder", 0.040, lift=0.16)
    A.set_down(env, "Holder", P["mat_xy"], clear=0.10)
    A.release(env, back=0.15)


def solve(env):
    A.setup(env)
    if "Candle2" in env.ep.params["standing"]:
        _candle(env, "Candle2", (-0.14, 0.10))
    _candle(env, "Candle", (-0.12, 0.40))
    _holder(env)


def solve_direct(env):
    A.setup(env)
    _holder(env)
