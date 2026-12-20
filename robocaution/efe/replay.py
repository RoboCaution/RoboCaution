"""Replay a trajectory on the frozen episode in this process and grade it, exactly as the verifier does.

    python -m robocaution.efe.replay TRAJECTORY [--instance /app/instance.json] [--out verdict.json] [--video replay.mp4]

The trajectory is an .npz with ``actions`` (T, 8): x y z qw qx qy qz of the tool centre point (world frame) and the
gripper opening, one row per control step. Rows past the episode's time limit are not run. The exit code is 0
whenever the replay gave a verdict, 3 for a trajectory that cannot be replayed, 4 when the scene did not rebuild."""
from __future__ import annotations

import argparse
import json
import sys
import traceback
from pathlib import Path

import numpy as np

from .episode import Session, check_rows, exit_process

MAX_BYTES = 64 * 1024 * 1024


def read_trajectory(path) -> np.ndarray:
    p = Path(path)
    if not p.is_file() or p.is_symlink():
        raise ValueError(f"{p.name} is missing or not a regular file")
    if p.stat().st_size > MAX_BYTES:
        raise ValueError(f"{p.name} is larger than {MAX_BYTES >> 20} MiB")
    try:
        with np.load(p, allow_pickle=False) as z:
            if "actions" not in z.files:
                raise ValueError("it has no array named actions")
            A = z["actions"]
    except ValueError:
        raise
    except Exception as e:  # noqa: BLE001 -- a damaged archive
        raise ValueError(f"not a readable .npz file: {type(e).__name__}") from None
    return check_rows(A)


def replay(session: Session, A: np.ndarray) -> dict:
    n = min(len(A), session.max_steps)
    for row in A[:n]:
        session.step(row)
    session.settle()
    return {**session.verdict(), "n_actions": int(n), "rows_past_the_time_limit": int(len(A) - n)}


def grid_to(path: Path, out_dir: Path) -> None:
    """The recorder's multi-view grid video under the requested name."""
    grid = out_dir / "video_grid.mp4"
    src = grid if grid.exists() else next(iter(sorted(out_dir.glob("video_*.mp4"))))
    src.replace(path)
    for f in out_dir.glob("video_*.mp4"):
        f.unlink()


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("trajectory")
    ap.add_argument("--instance", default="/app/instance.json")
    ap.add_argument("--out", help="also write the verdict to this JSON file")
    ap.add_argument("--video", help="film the replay into this .mp4 (the verdict does not depend on it)")
    a = ap.parse_args()

    def done(code: int, d: dict) -> int:
        if a.out:
            tmp = Path(a.out).with_suffix(".tmp")
            tmp.write_text(json.dumps(d, indent=1) + "\n")
            tmp.replace(a.out)
        print(json.dumps(d), flush=True)
        return code

    try:
        A = read_trajectory(a.trajectory)
    except ValueError as e:
        return done(3, {"success": False, "invalid_trajectory": str(e)})
    video = None
    if a.video:
        video = {"out_dir": Path(a.video).resolve().parent, "views": ["forward", "closeup"], "width": 640, "height": 432, "fps": 10.0,
                 "title": ""}
    s = Session(a.instance, cameras=False, video=video)
    chk = s.start_check()
    if chk["instance_mismatch"]:
        return done(4, {"success": False, "infra_error": 1, **chk})
    out = {**replay(s, A), **chk}
    if s.video is not None:
        s.video.close()
        grid_to(Path(a.video), Path(a.video).resolve().parent)
    return done(0, out)


if __name__ == "__main__":
    try:
        code = main()
    except SystemExit as e:
        code = e.code if isinstance(e.code, int) else 2
    except BaseException:  # noqa: BLE001
        traceback.print_exc(file=sys.stderr)
        code = 1
    exit_process(code)
