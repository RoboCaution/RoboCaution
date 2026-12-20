"""Compile the renderer's shaders in a throwaway process, once per container.

In a new container the first process that renders compiles every shader for several minutes, on every core it may use. The
renderer is less stable while it does: processes have aborted inside it then, and not once the shaders were there. So the
first rendering process is one nobody depends on. The robot service calls ``ensure()`` before it starts, and the
privileged tasks run this module before the agent's clock starts:

    python -m robocaution.efe.warmup [--instance /app/instance.json]"""
from __future__ import annotations

import argparse
import subprocess
import sys
import time
from pathlib import Path

MARK = Path("/cache/shaders.ready")


def ensure(instance: str, tries: int = 3, timeout: float = 900.0) -> bool:
    """Run the throwaway process until one has finished; True when the shaders are there."""
    for _ in range(tries):
        if MARK.exists():
            return True
        t0 = time.time()
        try:
            rc = subprocess.run([sys.executable, "-m", "robocaution.efe.warmup", "--child", "--instance", instance],
                                stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=timeout).returncode
        except subprocess.TimeoutExpired:
            rc = None
        print(f"[warmup] exit {rc} after {time.time() - t0:.0f} s", flush=True)
        if rc == 0:
            MARK.parent.mkdir(parents=True, exist_ok=True)
            MARK.touch()
    return MARK.exists()


def child(instance: str) -> None:
    from .episode import Session, exit_process
    s = Session(instance, cameras=True)
    for _ in range(25):                              # moving and still views, colour and depth
        s.step(s.target())
        s.env.cameras.get_many(s.env.cameras.names, time_s=s.env.time, depth=True)
    exit_process(0)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--instance", default="/app/instance.json")
    ap.add_argument("--child", action="store_true", help=argparse.SUPPRESS)
    a = ap.parse_args()
    if a.child:
        child(a.instance)
    sys.exit(0 if ensure(a.instance) else 1)
