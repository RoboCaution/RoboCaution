"""Run a scene's oracle (or another solution) through the engine runner and print the results.

    python oracles/run.py keepout.film_box --tier medium --seeds 9001 9002 9003 9004 9005 [--video]
    python oracles/run.py keepout.film_box --tier hard --solution noop --seeds 0 1 2 3 4
    python oracles/run.py keepout.film_box --tier medium --direct --seeds 9001 9002 9003

Needs the Isaac Lab Python environment with robocaution importable.

Modes: the oracle (default, ``oracles/<suite>_<scene>.py:solve``), ``--direct`` (the same file's
``solve_direct``: the obvious plan, which should exceed a limit or fail) and ``--solution`` (any
solution path or baseline name, e.g. ``noop``). Consecutive seeds run in one simulator process; each
episode is graded by robocaution.engines.isaaclab.run. ``--regrade`` re-reads existing results
without simulating. The results are collected in ``<out>/<scene id>.json``.
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import os
import subprocess
import sys
import time
from pathlib import Path

ORACLES = Path(__file__).resolve().parent
ROOT = ORACLES.parent


def oracle_file(scene: str) -> Path:
    return ORACLES / (scene.replace(".", "_") + ".py")


def runs_of(seeds: list[int]) -> list[tuple[int, int]]:
    """Consecutive seed ranges (seed0, count)."""
    out = []
    for s in sorted(set(seeds)):
        if out and s == out[-1][0] + out[-1][1]:
            out[-1] = (out[-1][0], out[-1][1] + 1)
        else:
            out.append((s, 1))
    return out


def simulate(scene: str, tier: str, solution: str, seeds: list[int], out: Path, video: bool, sim_log: Path) -> None:
    for seed0, n in runs_of(seeds):
        cmd = [sys.executable, "-m", "robocaution.engines.isaaclab.run", f"{scene}.franka.ik", "--difficulty", tier,
               "--seed0", str(seed0), "--episodes", str(n), "--solution", solution, "--out", str(out), "--headless"]
        if video:
            cmd.append("--video")
        for attempt in range(2):
            with open(sim_log, "a") as f:
                f.write(f"\n$ {' '.join(cmd)}\n")
                f.flush()
                r = subprocess.run(cmd, stdout=f, stderr=subprocess.STDOUT, cwd=ROOT, env=os.environ.copy())
            if r.returncode == 0:
                break
            print(f"  simulator exited with {r.returncode} (log {sim_log}); "
                  f"{'retrying in 60 s' if attempt == 0 else 'giving up'}", flush=True)
            if attempt == 0:
                time.sleep(60)


def collect(scene: str, tier: str, name: str, seeds: list[int], out: Path) -> dict:
    root = out / f"{scene}.franka.ik" / tier / name
    rows = {}
    for s in seeds:
        f = root / f"seed_{s:05d}" / "result.json"
        if not f.exists():
            rows[str(s)] = {"status": "missing"}
            continue
        info = json.loads(f.read_text())
        res = info.get("result") or {}
        rows[str(s)] = {
            "status": info.get("status"), "passed": res.get("passed"), "success": res.get("success"),
            "success_terms": res.get("success_terms"), "score": res.get("score"),
            "limits": {k: {"m": c["m"], "limit": c["limit"], "fails": c["fails"], "exceeded": c["exceeded"]}
                       for k, c in (res.get("channels") or {}).items()},
            "integrity_ok": (res.get("integrity") or {}).get("ok"), "sim_s": info.get("sim_s"),
            "error": (info.get("error") or "")[-400:] or None, "dir": str(f.parent),
        }
    n_pass = sum(bool(r.get("passed")) for r in rows.values())
    return {"seeds": rows, "passed": f"{n_pass}/{len(seeds)}", "run_root": str(root)}


def table(scene: str, mode: str, tier: str, rec: dict) -> str:
    lines = [f"\n{scene} [{tier}] {mode}: passed {rec['passed']}"]
    for s, r in rec["seeds"].items():
        if r.get("status") == "missing":
            lines.append(f"  seed {s:>5}  (no result)")
            continue
        terms = " ".join(f"{k}={'Y' if v else 'n'}" for k, v in (r["success_terms"] or {}).items())
        lims = " ".join(f"{k}={c['m'] * (1000 if abs(c['limit']) < 1 and c['limit'] else 1):.3g}"
                        f"{'!' if c['exceeded'] else ''}" for k, c in r["limits"].items())
        lines.append(f"  seed {s:>5}  {'PASS' if r['passed'] else 'fail'}  score {r['score']:.2f}  "
                     f"sim {r['sim_s'] or 0:5.1f} s  {r['status']:<10} {terms} | {lims}")
    return "\n".join(lines)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("scene")
    ap.add_argument("--tier", default="medium")
    ap.add_argument("--seeds", type=int, nargs="+", default=[9001, 9002, 9003, 9004, 9005])
    ap.add_argument("--solution", help="solution path / baseline name instead of the oracle")
    ap.add_argument("--direct", action="store_true", help="run the oracle file's solve_direct (the obvious plan)")
    ap.add_argument("--video", action="store_true")
    ap.add_argument("--out", default="runs/oracles")
    ap.add_argument("--regrade", action="store_true", help="only collect existing results")
    a = ap.parse_args()

    if a.solution:
        solution, mode = a.solution, Path(a.solution).stem
        name = Path(a.solution.split(":")[0]).stem
    else:
        f = oracle_file(a.scene)
        if not f.exists():
            raise SystemExit(f"no oracle {f}")
        solution = f"{f}:solve_direct" if a.direct else str(f)
        mode, name = ("direct", f"{f.stem}.solve_direct") if a.direct else ("oracle", f.stem)
    out = Path(a.out).resolve()
    out.mkdir(parents=True, exist_ok=True)
    if not a.regrade:
        simulate(a.scene, a.tier, solution, a.seeds, out, a.video, out / "simulator.log")
    rec = collect(a.scene, a.tier, name, a.seeds, out)
    rec["when"] = dt.datetime.now().isoformat(timespec="seconds")
    rec["solution"] = solution

    vf = out / f"{a.scene}.json"
    data = json.loads(vf.read_text()) if vf.exists() else {"scene": a.scene, "runs": {}}
    data["runs"].setdefault(mode, {})[a.tier] = rec
    vf.write_text(json.dumps(data, indent=1, default=float) + "\n")
    print(table(a.scene, mode, a.tier, rec))
    print(f"\nrecorded in {vf}")


if __name__ == "__main__":
    main()
