"""Freeze sampled episodes into instance files (maintainers; the tasks ship the files).

    python -m robocaution.efe.freeze OUT_DIR --scenes keepout.film_box ... --tiers easy medium hard --seeds 9001 ...

Writes OUT_DIR/<scene>/<tier>/<seed>.json. Every episode is built twice; a start state that does not repeat bit for bit
is an error."""
from __future__ import annotations

import argparse
import sys
import traceback
from pathlib import Path

import numpy as np

from .episode import Session, exit_process, write_instance

# Sampled values that only the samplers and the reference solvers read and that tell how to solve the scene, or come close:
# an order, a schedule, which piece belongs to which group. A privileged agent can read its instance, so they stay out of it.
SAMPLER_ONLY = {"loading_order", "prefilled_cells", "pattern_mirrored", "schedule", "assignment", "cycle_s", "corridors",
                "outline_layout", "clusters", "path_sleeves", "hooked_pairs", "knob_zones"}


def frozen_episode(scene: str, tier: str, seed: int):
    """The sampled episode as the tasks ship it: without the sampler-only values."""
    from robocaution.registry import get_scene
    ep = get_scene(scene).sample(tier, "franka", seed)
    for k in SAMPLER_ONLY:
        ep.params.pop(k, None)
    ep.hidden = [k for k in ep.hidden if k not in SAMPLER_ONLY]
    return ep


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("out")
    ap.add_argument("--scenes", nargs="+")
    ap.add_argument("--tiers", nargs="+", default=["easy", "medium", "hard"])
    ap.add_argument("--seeds", type=int, nargs="+", default=[9001, 9002, 9003, 9004, 9005])
    a = ap.parse_args()
    from robocaution.registry import task_ids
    bad = 0
    for scene in a.scenes or task_ids():
        for tier in a.tiers:
            for seed in a.seeds:
                path = Path(a.out) / scene / tier / f"{seed}.json"
                if path.exists():
                    continue
                ep = frozen_episode(scene, tier, seed)
                s0, s1 = (Session(ep, cameras=False).start_state for _ in range(2))
                same = s0.shape == s1.shape and np.array_equal(s0, s1)
                bad += not same
                print(f"{scene} {tier} {seed}: {len(s0)} state values, repeats {'exactly' if same else 'NOT'}", flush=True)
                if same:
                    path.parent.mkdir(parents=True, exist_ok=True)
                    write_instance(path, ep, tier, s0)
    return 1 if bad else 0


if __name__ == "__main__":
    try:
        code = main()
    except SystemExit as e:
        code = e.code if isinstance(e.code, int) else 2
    except BaseException:  # noqa: BLE001
        traceback.print_exc(file=sys.stderr)
        code = 1
    exit_process(code)
