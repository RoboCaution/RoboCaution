"""Record reference trajectories: run the scenes' scripted solvers on the frozen instances, keep the action rows of the
episodes that pass, and confirm each file with the verifier's own replay in a fresh process.

    python oracles/record.py --instances DIR --out DIR [--scenes ...] [--tiers ...] [--seeds ...] [--results FILE]

Writes OUT/<scene>/<tier>/<seed>.npz (only files whose replay passes) and one JSON line per episode to --results."""
from __future__ import annotations

import argparse
import importlib.util
import json
import subprocess
import sys
import time
import traceback
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent)]

from robocaution.efe.episode import Session, exit_process, launch  # noqa: E402
from robocaution.efe.robot_env import _env_class, save_trajectory  # noqa: E402
from robocaution.registry import get_scene  # noqa: E402


def solver(scene: str):
    f = HERE / (scene.replace(".", "_") + ".py")
    spec = importlib.util.spec_from_file_location(f.stem, f)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod.solve


def record(instance: Path, scene: str, out: Path, cameras: bool) -> dict:
    from robocaution.engines.isaaclab.env import TimeLimitReached
    s = Session(instance, cameras=cameras, env_cls=_env_class())
    s.env.session = s
    r = {**s.start_check(), "error": None}
    s.ep.params.update(get_scene(scene).sample(s.ep.difficulty, "franka", s.ep.seed).params)     # what the frozen layout leaves out
    try:
        solver(scene)(s.env)
    except TimeLimitReached:
        pass
    except Exception:  # noqa: BLE001 -- the solver gave up: grade what happened
        r["error"] = traceback.format_exc()[-600:]
    s.settle()
    v = s.verdict()
    rows = s.env.rows
    r.update(recorded=v["success"], rows=len(rows), failed=[k for k, ok in v["end_conditions"].items() if not ok], exceeded=v["limits_exceeded"])
    if v["success"]:
        tmp = out.with_suffix(".tmp.npz")
        save_trajectory(tmp, rows, s.env.control_dt)
        p = subprocess.run([sys.executable, "-m", "robocaution.efe.replay", str(tmp), "--instance", str(instance)], capture_output=True, text=True)
        line = next((x for x in reversed(p.stdout.splitlines()) if x.startswith("{")), "{}")
        rep = json.loads(line)
        r.update(replayed=bool(rep.get("success")), same_end_state=rep.get("final_sha") == v["final_sha"])
        tmp.replace(out) if r["replayed"] else tmp.unlink()
    return r


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--instances", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--scenes", nargs="+")
    ap.add_argument("--tiers", nargs="+", default=["easy", "medium", "hard"])
    ap.add_argument("--seeds", type=int, nargs="+", default=[9001, 9002, 9003, 9004, 9005])
    ap.add_argument("--results", type=Path)
    ap.add_argument("--first", action="store_true", help="stop at a tier's first seed that has a trajectory")
    ap.add_argument("--cameras", action="store_true", help="render the task cameras (precision.live_panel: its solver looks at them)")
    a = ap.parse_args()
    launch()
    for scene in a.scenes or sorted(p.name for p in a.instances.iterdir()):
        for tier in a.tiers:
            for seed in a.seeds:
                if a.first and any(p.stem.isdigit() for p in (a.out / scene / tier).glob("*.npz")):
                    break
                inst, out = a.instances / scene / tier / f"{seed}.json", a.out / scene / tier / f"{seed}.npz"
                if out.exists() or not inst.exists():
                    continue
                t0 = time.time()
                r = {"scene": scene, "tier": tier, "seed": seed, **record(inst, scene, out, a.cameras), "wall_s": round(time.time() - t0)}
                print("RECORD " + json.dumps(r), flush=True)
                if a.results:
                    with a.results.open("a") as f:
                        f.write(json.dumps(r) + "\n")
    return 0


if __name__ == "__main__":
    try:
        code = main()
    except SystemExit as e:
        code = e.code if isinstance(e.code, int) else 2
    except BaseException:  # noqa: BLE001
        traceback.print_exc()
        code = 1
    exit_process(code)
