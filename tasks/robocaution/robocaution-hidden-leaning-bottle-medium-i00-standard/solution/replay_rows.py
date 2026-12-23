"""Send the recorded rows through the robot's client, then finish the episode."""
import os

import numpy as np

import rcb1
from rcb_client import EpisodeOver, Robot

rows = np.load(os.path.join(os.path.dirname(os.path.abspath(__file__)), "trajectory.npz"))["actions"].astype(np.float64)
r = Robot()
spec = r.spec()
n = int(round(spec["max_chunk_s"] * spec["control_hz"]))
over = False
for i in range(0, len(rows), n):
    # as float64, exactly as recorded (the client's submit() would round them to float32)
    meta = {"type": "ee_pose", "interpolate": "hold", "dt": 1.0 / spec["control_hz"], "video": "none", "cameras": ["wrist"]}
    try:
        m = r._post("/submit", meta, [rcb1.array_part("actions", np.ascontiguousarray(rows[i:i + n]))], timeout=1800).meta
    except EpisodeOver as e:
        print("episode over:", e, flush=True)
        over = True
        break
    print(f"rows {i}..: {m['control_steps']} steps, done={m['done']} reason={m['reason']}", flush=True)
    if m["done"]:
        over = True
        break
if not over:
    print(r.finish(), flush=True)
