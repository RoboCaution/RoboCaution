"""The verifier of the privileged tasks: replay the submitted trajectory on the frozen episode in a fresh process, take the
verdict, then film a second replay.

    python -m robocaution.efe.grade --instance /tests/instance.json --trajectory /app/output/trajectory.npz

Writes /logs/verifier/reward.txt (1 / 0) and reward.json (numbers only). The trajectory is data (action rows); nothing the
agent wrote is executed."""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

LOG = Path(os.environ.get("RCB_VERIFIER_LOG_DIR", "/logs/verifier"))


def run(a, out: Path, timeout: float, *extra) -> dict:
    cmd = [sys.executable, "-m", "robocaution.efe.replay", a.trajectory, "--instance", a.instance, "--out", str(out), *extra]
    with open(LOG / "replay.log", "a") as log:
        try:
            rc = subprocess.run(cmd, stdout=log, stderr=log, timeout=timeout).returncode
        except subprocess.TimeoutExpired:
            return {"infra_error": 1, "error": f"the replay did not finish in {timeout:.0f} s"}
    try:
        return json.loads(out.read_text())
    except (OSError, ValueError):
        return {"infra_error": 1, "error": f"the replay process left no verdict (exit code {rc})"}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--instance", required=True)
    ap.add_argument("--trajectory", required=True)
    ap.add_argument("--video", type=Path, help="film a second replay into this .mp4, after the verdict is written")
    ap.add_argument("--timeout", type=float, default=1200.0, help="seconds one replay may take")
    a = ap.parse_args()
    LOG.mkdir(parents=True, exist_ok=True)
    d = run(a, LOG / "verdict.json", a.timeout)
    if d.get("infra_error") and not d.get("instance_mismatch"):        # a process that died says nothing about the trajectory
        d = run(a, LOG / "verdict.json", a.timeout)
    infra, invalid = bool(d.get("infra_error")), "invalid_trajectory" in d
    ok = bool(d.get("success")) and not infra and not invalid
    reward = {"success": int(ok), "progress": 0.0 if infra or invalid else round(float(d.get("progress") or 0.0), 6),
              "replays": int(not invalid), "replays_succeeded": int(ok), "n_actions": int(d.get("n_actions") or 0),
              "sim_steps": int(d.get("n_actions") or 0), "limits_exceeded": len(d.get("limits_exceeded") or []),
              "invalid_trajectory": int(invalid), "instance_mismatch": int(bool(d.get("instance_mismatch"))),
              "instance_exact": int(bool(d.get("instance_exact"))), "sim_error": 0, "grader_error": 0, "infra_error": int(infra)}

    def write() -> None:
        (LOG / "reward.json").write_text(json.dumps(reward) + "\n")
        (LOG / "reward.txt").write_text(f"{int(ok)}\n")

    write()
    print(json.dumps(reward), flush=True)
    if a.video and d.get("n_actions") and os.environ.get("RCB_VIDEO", "1") != "0":
        v = run(a, LOG / "video.json", a.timeout, "--video", str(a.video))
        reward.update(video_rendered=int(a.video.is_file()),
                      deterministic=int(bool(v.get("final_sha")) and v.get("final_sha") == d.get("final_sha")))
        write()
    return 0


if __name__ == "__main__":
    sys.exit(main())
