"""Replay every recorded reference trajectory on its frozen instance, as the verifier does, in one simulator process.

    python oracles/verify.py --instances DIR --solutions DIR [--scenes ...] [--results FILE] [--prune]

--prune renames files that no longer pass to *.failed.npz. The exit code is the number of files that do not pass."""
from __future__ import annotations

import argparse
import json
import sys
import traceback
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from robocaution.efe.episode import Session, exit_process  # noqa: E402
from robocaution.efe.replay import read_trajectory, replay  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--instances", type=Path, required=True)
    ap.add_argument("--solutions", type=Path, required=True)
    ap.add_argument("--scenes", nargs="+")
    ap.add_argument("--results", type=Path)
    ap.add_argument("--prune", action="store_true")
    a = ap.parse_args()
    bad = 0
    for f in sorted(p for p in a.solutions.glob("*/*/*.npz") if p.stem.isdigit()):
        scene, tier = f.parts[-3:-1]
        if a.scenes and scene not in a.scenes:
            continue
        s = Session(a.instances / scene / tier / f"{f.stem}.json", cameras=False)
        v = {"scene": scene, "tier": tier, "seed": int(f.stem), **s.start_check(), **replay(s, read_trajectory(f))}
        ok = v["success"] and not v["instance_mismatch"]
        bad += not ok
        print("VERIFY", "ok  " if ok else "FAIL", scene, tier, f.stem, v["final_sha"], v["instance_exact"], v["limits_exceeded"],
              [k for k, x in v["end_conditions"].items() if not x], flush=True)
        if a.results:
            with a.results.open("a") as out:
                out.write(json.dumps(v) + "\n")
        if not ok and a.prune:
            f.rename(f.with_suffix(".failed.npz"))
    return min(bad, 100)


if __name__ == "__main__":
    try:
        code = main()
    except SystemExit as e:
        code = e.code if isinstance(e.code, int) else 2
    except BaseException:  # noqa: BLE001
        traceback.print_exc()
        code = 101
    exit_process(code)
