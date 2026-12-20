"""The collect hook of the standard tasks, run in the `sim` sidecar once the agent's container has been stopped:

1. end the live episode (rcb_limited.end_episode: a signal to the service, which grades the episode it ran, writes
   trajectory.npz and episode.json and exits);
2. final.json: the live record plus `graded_by = live`, written whole, before anything else;
3. the video: a fresh process replays the trajectory and films it into replay.mp4. It decides nothing.

    python -m robocaution.efe.finalize [--budget 1500]"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time

DATA = os.environ.get("RCB_DATA", "/data")
SRV = os.environ.get("RCB_SRV", "/srv")


def read(name: str) -> dict:
    try:
        with open(os.path.join(DATA, name)) as f:
            d = json.load(f)
        return d if isinstance(d, dict) else {}
    except (OSError, ValueError):
        return {}


def write(d: dict) -> None:
    p = os.path.join(DATA, "final.json")
    with open(p + ".tmp", "w") as f:
        json.dump(d, f)
        f.flush()
        os.fsync(f.fileno())
    os.replace(p + ".tmp", p)


def current(ep: dict) -> bool:
    """episode.json is the newest service process's (an older one is from before a crash and a resume)."""
    try:
        with open(os.path.join(DATA, "startups.jsonl")) as f:
            n = sum(1 for line in f if line.strip())
    except OSError:
        return True
    return int(ep.get("sim_startups") or 0) == n


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--budget", type=float, default=1500.0, help="seconds this hook may take (the collect hook's timeout_sec)")
    a = ap.parse_args()
    t0 = time.time()
    rc = subprocess.run([sys.executable, os.path.join(SRV, "rcb_limited.py"), "end", DATA, "--timeout", str(a.budget * 0.6)]).returncode
    live = {"graded_by": "live", "replays": 0, "video": False, "video_source": "replay"}
    if rc == 2:                                  # the service gave up and already wrote its verdict
        out = {**live, **read("final.json")}
    else:
        ep = read("episode.json")
        if ep and current(ep):
            out = {**live, **ep, "finalized": True}
        else:
            out = {**read("final.json"), **live, "finalized": True, "success": False, "infra_error": 1,
                   "error": "the robot service did not end and record the episode"}
    out["live_success"] = bool(out.get("success"))
    write(out)
    print(json.dumps(out), flush=True)

    left = t0 + a.budget - 30 - time.time()
    if os.environ.get("RCB_VIDEO", "1") == "0" or not out.get("n_actions") or left < 60:
        return 0
    verdict = os.path.join(DATA, "replay.json")
    with open(os.path.join(DATA, "video.log"), "w") as log:
        try:
            subprocess.run([sys.executable, "-m", "robocaution.efe.replay", os.path.join(DATA, "trajectory.npz"), "--instance",
                            os.environ.get("RCB_INSTANCE", os.path.join(SRV, "instance.json")), "--out", verdict, "--video",
                            os.path.join(DATA, "replay.mp4")], stdout=log, stderr=log, timeout=left)
        except subprocess.TimeoutExpired:
            print("the video did not finish in time", file=log)
    rep, mp4 = read("replay.json"), os.path.join(DATA, "replay.mp4")
    out.update(video=os.path.isfile(mp4) and os.path.getsize(mp4) > 0,
               video_replay_match=bool(rep.get("final_sha")) and rep.get("final_sha") == out.get("live_sha"))
    write(out)
    print(json.dumps({k: out[k] for k in ("success", "video", "video_replay_match")}), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
