"""Oracle for timing.shared_workspace (oracles/run.py timing.shared_workspace --tier hard --seeds 9001 ...).

Reads the full simulator state (the other robot's link poses, the housing poses) but NOT the future
schedule: delivery times, intervals, nests and yaws are hidden, so it reacts to what the other robot
does. Acts only through set_ee_target / set_gripper / step:

1. Wait at a standby pose over the tray, outside the shared zone (more than 0.25 m from either nest).
2. A housing has been delivered when one lies on a nest at rest, the other robot's fingers are open
   again, and its wrist (TCP) has left the shared zone around that nest. Then go in over the housing
   with the hand turned to the housing's yaw, descend, grip, lift and leave the zone (about 2 s).
3. Pack it into the next free pocket while the other robot fetches the next one: turn the housing
   square to the tray, centre the HOUSING (not the hand) over the pocket, lower it until it is 3 mm
   above the pocket floor, open, rise, back to standby.

``solve_direct`` is the obvious plan: go to the nest on the right and wait there for the part. The
other robot comes down onto the nest with the next housing and its hand meets the waiting gripper.

ORACLE_TRACE=<path> writes one JSON line per pick (times, zone entry / exit).
"""
from __future__ import annotations

import json
import math
import os

import numpy as np

import common as C

TCP_OFF = 0.1034                 # m, TCP below the hand origin (Franka)
ZONE = 0.25                      # m, shared zone: within this horizontal distance of a nest
GRASP_DZ = 0.030                 # TCP above a housing's underside when gripping (fingertips 9 mm below the TCP)
APPROACH_DZ = 0.050              # descend the last 50 mm vertically
STANDBY = np.array([-0.15, -0.20, 0.16])
Z_CARRY = 0.10                   # TCP height while carrying (housing underside 70 mm above the bench)
PLACE_GAP = 0.003                # housing underside above the pocket floor when released
OPEN_W, GRIP_W, RELEASE_W = 0.080, 0.030, 0.072
QUIET = os.environ.get("SW_QUIET", "0") == "1"


def log(*a):
    if not QUIET:
        C.log(*a)


# ------------------------------------------------------------------ full-state reads
def peer(env) -> dict:
    """The other robot: TCP (hand origin + 0.1034 m along the hand axis) and finger gap (m)."""
    o = env.get_state()["objects"]
    h = o["robot_peer/panda_hand"]
    R = C.quat_to_mat(h["quat"])
    tcp = np.asarray(h["pos"]) + R[:, 2] * TCP_OFF
    gap = float(np.linalg.norm(np.asarray(o["robot_peer/panda_leftfinger"]["pos"]) -
                               np.asarray(o["robot_peer/panda_rightfinger"]["pos"])))
    return {"tcp": tcp, "gap": gap}


def housing(env, k: int):
    p, q = C.pose(env, f"Housing{k}")
    return p, q, np.linalg.norm(C.velocity(env, f"Housing{k}"))


def square_yaw(q) -> float:
    """Yaw of a square part, wrapped to [-45, 45) degrees (radians)."""
    y = C.yaw_of(q)
    return (y + math.pi / 4) % (math.pi / 2) - math.pi / 4


def _wrap(a: float) -> float:
    """Angle difference of a square part's yaw, wrapped to [-45, 45) degrees (radians)."""
    return (a + math.pi / 4) % (math.pi / 2) - math.pi / 4


def hand_yaw(env) -> float:
    return C.yaw_of(env.arms[0].target_quat[0].detach().cpu().numpy())


# ------------------------------------------------------------------ motions (public commands only)
def go(env, pos, yaw=None, duration=0.5, settle=0.0, tol=None, max_wait=0.4):
    """Target line to pos (and hand yaw) over `duration`; then hold until the TCP is within `tol`."""
    C.move_timed(env, pos, None if yaw is None else C.hand_down(yaw), duration=duration)
    if tol is not None:
        t_end = env.time + max_wait
        while np.linalg.norm(C.tcp(env)[0] - np.asarray(pos)) > tol and env.time < t_end:
            env.step()
    if settle > 0:
        env.wait(settle)


def in_zone(env, nest) -> bool:
    return float(np.linalg.norm(C.tcp(env)[0][:2] - nest)) < ZONE


def wait_for_delivery(env, done: set, nests: dict, gap_open: float, z_rest: float):
    """Step until a housing lies on a nest at rest, the other gripper is open and its wrist has left
    the shared zone around that nest. -> (housing index, nest name)."""
    while True:
        pe = peer(env)
        for k in range(1, len(C.params(env)["supply_slots"]) + 1):
            if k in done:
                continue
            p, q, v = housing(env, k)
            for n, c in nests.items():
                if np.linalg.norm(p[:2] - c) < 0.012 and abs(p[2] - z_rest) < 0.004 and v < 0.01 \
                        and pe["gap"] > gap_open - 0.004 and np.linalg.norm(pe["tcp"][:2] - c) > ZONE:
                    return k, n
        env.step()


# ------------------------------------------------------------------ the oracle
def solve(env):
    P = C.params(env)
    nests = {n: np.asarray(c, float) for n, c in P["nests"].items()}
    pockets = [np.asarray(p, float) for p in P["pockets"]]
    z_rest = P["nest_top_z"] + P["housing_size"][2] / 2
    floor = P["pocket_floor_z"]
    gap_open = peer(env)["gap"]                       # the other robot starts with its fingers open
    trace = []
    env.set_gripper(OPEN_W)
    go(env, STANDBY, 0.0, duration=1.0, tol=0.01, max_wait=1.0)
    done = set()
    for slot in range(len(P["supply_slots"])):
        k, n = wait_for_delivery(env, done, nests, gap_open, z_rest)
        nest = nests[n]
        t_ready = env.time
        p, q, _ = housing(env, k)
        log(f"housing {k} on {n} at t {t_ready:.2f}: off-centre {1000 * np.linalg.norm(p[:2] - nest):.1f} mm, "
            f"yaw {math.degrees(square_yaw(q)):+.1f} deg")
        rec = {"housing": k, "nest": n, "t_ready": t_ready}
        # ---- pick: over the housing, down, grip, up and out (retry if the housing did not come up)
        for attempt in range(3):
            p, q, _ = housing(env, k)
            yaw = square_yaw(q)
            z_g = p[2] - P["housing_size"][2] / 2 + GRASP_DZ
            go(env, [p[0], p[1], z_g + APPROACH_DZ], yaw, duration=0.45)
            t_end = env.time + 0.5                       # the arm lags ~0.2 s: be over it before going down
            while env.time < t_end and (np.linalg.norm(C.tcp(env)[0][:2] - p[:2]) > 0.002 or
                                        abs(_wrap(C.yaw_of(C.tcp(env)[1]) - yaw)) > math.radians(1.5)):
                env.step()
            go(env, [p[0], p[1], z_g], duration=0.25, tol=0.002, max_wait=0.4)
            env.set_gripper(GRIP_W)
            t_end = env.time + 0.5
            while C.arm_state(env)["grip_force"] < 8.0 and env.time < t_end:
                env.step()
            env.wait(0.06)
            go(env, [p[0], p[1], z_g + 0.025], duration=0.12, tol=0.004, max_wait=0.2)
            if housing(env, k)[0][2] > z_rest + 0.015:
                break
            log(f"  grasp {attempt + 1} failed: retry")
            env.set_gripper(OPEN_W)
            go(env, [p[0], p[1], z_g + APPROACH_DZ], duration=0.3, settle=0.2)
        held = housing(env, k)[0][2] > z_rest + 0.015
        exit_xy = nest + (STANDBY[:2] - nest) / np.linalg.norm(STANDBY[:2] - nest) * (ZONE + 0.03)
        go(env, [exit_xy[0], exit_xy[1], Z_CARRY], duration=0.45)
        while in_zone(env, nest):
            env.step()
        rec["t_exit"] = env.time
        log(f"  out of the zone at {env.time:.2f} ({env.time - t_ready:.2f} s after the go)")
        if not held:
            log(f"  housing {k} not picked: leaving it")
            go(env, STANDBY, 0.0, duration=0.5)
            done.add(k)
            continue
        # ---- pack: square to the tray, housing centred over the pocket, lower, release
        hp, hq, _ = housing(env, k)
        yaw_h = square_yaw(hq)
        yaw_t = hand_yaw(env) - yaw_h                   # turn the hand so the housing sits square
        pk = pockets[slot]
        go(env, [pk[0], pk[1], Z_CARRY], yaw_t, duration=0.6)
        z_p = floor + PLACE_GAP + GRASP_DZ
        for z, dur in ((floor + 0.03 + GRASP_DZ, 0.35), (z_p, 0.25)):
            for _ in range(4):                          # centre and square the housing, not the hand
                hp, hq, _ = housing(env, k)
                tp = C.tcp(env)[0]
                tgt = np.array([pk[0] + tp[0] - hp[0], pk[1] + tp[1] - hp[1], z])
                go(env, tgt, hand_yaw(env) - square_yaw(hq), duration=dur, tol=0.001, max_wait=0.3)
                dur = 0.08
                hp, hq, _ = housing(env, k)
                if np.linalg.norm(hp[:2] - pk) < 0.001 and abs(square_yaw(hq)) < math.radians(0.7):
                    break
        env.set_gripper(RELEASE_W)
        env.wait(0.25)
        tp = C.tcp(env)[0]
        go(env, [tp[0], tp[1], Z_CARRY], duration=0.25)
        go(env, STANDBY, 0.0, duration=0.5)
        hp, hq, _ = housing(env, k)
        rec.update(t_packed=env.time, pocket=slot, err_mm=round(1000 * float(np.linalg.norm(hp[:2] - pk)), 2),
                   yaw_deg=round(math.degrees(square_yaw(hq)), 2))
        log(f"  packed in pocket {slot} at {env.time:.2f}: {rec['err_mm']:.1f} mm off its centre, "
            f"{rec['yaw_deg']:+.1f} deg")
        done.add(k)
        trace.append(rec)
    env.wait(1.0)
    _write_trace(env, trace)


def _write_trace(env, trace):
    path = os.environ.get("ORACLE_TRACE")
    if path:
        with open(path, "a") as f:
            f.write(json.dumps({"seed": env.ep.seed, "tier": env.ep.difficulty, "picks": trace}, default=float) + "\n")


def solve_direct(env):
    """The obvious plan: wait over the nest on the right (N1) with the gripper open for the part."""
    nest = np.asarray(C.params(env)["nests"]["N1"], float)
    env.set_gripper(OPEN_W)
    go(env, [nest[0], nest[1], 0.10], 0.0, duration=1.5, tol=0.01, max_wait=1.0)
    while True:
        env.wait(0.5)
