"""The robot service of the standard tasks: eai-standard/3.0 over one live, frozen episode.

It runs in the `sim` sidecar, on the shared service layer of the Embodied First Exam (rcb_limited.py, rcb_agent_end.py,
from the files image `standard-files`, at /srv). The layer owns HTTP, the RCB1 frames, crash recovery, the step limit and
`/finish`; this adapter owns the scene, the action rows, the cameras, the robot's sensing and the verdict.

Actions: `ee_pose` rows, the tool centre point's target pose and the gripper opening, one per control step (50 Hz, or 47.8 Hz). The robot's own
differential inverse kinematics follows them (robocaution/engines/isaaclab/env.py), as in every other use of the episode.

The episode ends at `/finish`, at the simulated time limit (RCB_STEP_LIMIT), when a limit of the task is exceeded (the
task's failure rule), when the agent's session ends, or on a simulator error. After the first, second and fourth the last
command is held for the final window, then the whole episode's log is graded: that is the verdict."""
from __future__ import annotations

import json
import math
import os
import sys
import threading
import time
import traceback

import numpy as np

sys.path.insert(0, os.environ.get("RCB_SRV", "/srv"))
import rcb_agent_end as AE  # noqa: E402
import rcb_limited as L  # noqa: E402

from robocaution.efe import episode as RE  # noqa: E402
from robocaution.efe import warmup  # noqa: E402
from robocaution.efe.kinematics import JOINTS, FrankaKinematics, mat_to_quat, pose_of, quat_to_mat, slerp, transform  # noqa: E402
from robocaution.efe.text import FRAMES, statement  # noqa: E402

DATA = os.environ.get("RCB_DATA", "/data")
os.makedirs(os.path.join(DATA, "calls"), exist_ok=True)
INSTANCE = os.environ.get("RCB_INSTANCE", "/srv/instance.json")
PID_FILE = os.path.join(DATA, "server.pid")
MAX_CHUNK_S = 10.0
MAX_FRAMES = 600                # images of one call (320 x 320): the largest answer stays under the layer's 256 MiB
DIM = len(RE.ROW)
GL = np.diag([1.0, -1.0, -1.0, 1.0])
LOCK = threading.RLock()
E = {"ready": False, "step": 0, "calls": 0, "done": False, "reason": None, "success": False, "t0": time.time(), "error": None,
     "tgt": None, "verdict": None, "exceeded": None, "end_sha": None}
warmup.ensure(INSTANCE)         # a throwaway process compiles the shaders first (robocaution/efe/warmup.py)
EP = L.Episode(DATA, dim=DIM, resume="exact", persist=AE.persist(("tgt", "verdict", "exceeded")))
EP.startup()

# ---------------------------------------------------------------- the scene
S = RE.Session(INSTANCE, cameras=True)
START = S.start_check()
if START["instance_mismatch"]:
    EP.log({"ev": "instance_mismatch", **START})
    EP.give_up("instance_mismatch: the rebuilt scene is not the frozen instance", infra=True)      # never returns
ENV = S.env
ARM = ENV.arms[0]
HZ = S.hz
STEP_S = round(1.0 / HZ, 5)
if AE.STEP_LIMIT is not None and AE.STEP_LIMIT != S.max_steps:
    raise RuntimeError(f"RCB_STEP_LIMIT = {AE.STEP_LIMIT}, but the episode's time limit is {S.max_steps} control steps")
WATCH = RE.LimitWatch(S)
TRAJ: list[np.ndarray] = []


def steps() -> int:
    return len(TRAJ)


# ---------------------------------------------------------------- cameras
CAMS = ENV.cameras
NAMES = list(CAMS.names)
_LAST = {"step": -1, "rgb": {}, "depth": {}}


def grab(cams, want_depth: bool):
    """The frames of the current state; a camera already drawn at this control step is not drawn again."""
    if _LAST["step"] != steps():
        _LAST.update(step=steps(), rgb={}, depth={})
    todo = [c for c in cams if c not in _LAST["rgb"] or (want_depth and c not in _LAST["depth"])]
    if todo:
        for c, f in CAMS.get_many(todo, time_s=ENV.time, depth=want_depth).items():
            _LAST["rgb"][c] = f["rgb"]
            if want_depth:
                _LAST["depth"][c] = np.where(np.isfinite(f["depth"]), f["depth"], 0.0).astype(np.float32)
    return {c: _LAST["rgb"][c] for c in cams}, ({c: _LAST["depth"][c] for c in cams} if want_depth else {})


def world_T_cam(c: str) -> np.ndarray:
    return transform(*(CAMS.mount_world_pose(c) if c in CAMS.mounted else CAMS.poses[c]))


def extrinsics(cams) -> dict:
    return {c: np.linalg.inv(world_T_cam(c))[:3] for c in cams}


INFO = {c: CAMS.info(c) for c in NAMES}


def camera_meta(cams) -> dict:
    out = {}
    for c in cams:
        T = world_T_cam(c)
        out[c] = {"intrinsic_cv": INFO[c]["K"].tolist(), "extrinsic_cv": np.linalg.inv(T)[:3].tolist(), "cam2world_gl": (T @ GL).tolist(),
                  "image_size": [INFO[c]["width"], INFO[c]["height"]]}
    return out


def camera_spec(c: str) -> dict:
    i = INFO[c]
    if i["kind"] == "mounted":
        what, mount = "on the robot's hand; moves with it", {"type": "link", "parent_link": i["mount"].split("/", 1)[1],
                                                           "link_T_cam_cv": i["T_link_cam"].tolist()}
    else:
        T = i["T_world_cam"]
        what = "static" + (f": {i['note']}" if i.get("note") else "")
        mount = {"type": "static", "extrinsic_cv": np.linalg.inv(T)[:3].tolist(), "cam2world_gl": (T @ GL).tolist()}
    return {"rgb": True, "depth": True, "mounted": what, "resolution": [i["width"], i["height"]], "calibration_in_obs": True,
            "intrinsic_cv": i["K"].tolist(), "mount": mount, "depth_range_m": [0.01, 20.0]}


# ---------------------------------------------------------------- the robot
D = ARM.robot.data
BASE_P, BASE_Q = (x[0].detach().cpu().numpy().astype(float) for x in ENV._root(ARM))
TCP = ARM.tcp.reshape(-1).tolist()
KIN = FrankaKinematics(BASE_P, BASE_Q, TCP)
HOME = D.default_joint_pos[0, ARM.arm_ids].tolist()
FINGERS = [ARM.robot.joint_names[i] for i in ARM.finger_ids]
IDS = ARM.arm_ids + ARM.finger_ids
GROUPS, LAYOUT = {}, []


def _group(name: str, cols, what: str) -> None:
    GROUPS[name] = [len(LAYOUT), len(cols), what]
    LAYOUT.extend(cols)


POSE = ("x", "y", "z", "qw", "qx", "qy", "qz")
_group("joint_pos", [*JOINTS, *FINGERS], "measured joint positions: the 7 arm joints (rad), the two fingers (m)")
_group("tcp_pose", [f"tcp_{k}" for k in POSE], "measured pose of the tool centre point (between the fingertips), world frame, wxyz")
_group("gripper_opening", ["gripper_opening_m"], "measured distance between the two finger pads (m), 0.08 fully open")
_group("joint_vel", [f"{n}_vel" for n in (*JOINTS, *FINGERS)], "measured joint velocities (rad/s, m/s)")
_group("joint_effort", [f"{n}_effort" for n in JOINTS], "estimated drive torque of the arm joints (N m)")
_group("wrist_force", ["wrist_fx", "wrist_fy", "wrist_fz"],
       "the robot's wrist sensor: external force on the gripper and whatever it holds, world frame, N, 20 ms average; (0, 0, 0) with the "
       "hand free and still, (0, 0, -m g) holding a weight at rest, +z when pressing down on a surface; includes the hand's own inertia "
       "while it accelerates")
_group("wrist_torque", ["wrist_tx", "wrist_ty", "wrist_tz"], "the same load's torque about the tool centre point, world frame, N m, 20 ms average")
_group("grip_force", ["grip_force"], "squeeze of each finger, N (mean of the two), 20 ms average")
_group("target", [f"target_{k}" for k in RE.ROW], "the action row in force")


def proprio() -> np.ndarray:
    d = ARM.robot.data
    a = ENV.get_state()["arms"][0]

    def col(x, ids):
        return x[0, ids].detach().cpu().numpy()
    return np.concatenate([col(d.joint_pos, IDS), a["tcp_pos"], a["tcp_quat"], [a["gripper_width"]], col(d.joint_vel, IDS),
                           col(d.applied_torque, ARM.arm_ids), np.ravel(a["wrist_force"]), np.ravel(a["wrist_torque"]),
                           np.ravel(a["grip_force"]), E["tgt"]]).astype(np.float32)


def robot_spec() -> dict:
    d = ARM.robot.data
    lim, vel, eff, kp, kd = (x[0].detach().cpu().numpy() for x in (d.soft_joint_pos_limits, d.joint_vel_limits, d.joint_effort_limits,
                                                                  d.joint_stiffness, d.joint_damping))
    pos = lambda v: float(v) if np.isfinite(v) and v > 0 else None  # noqa: E731
    joints, gains = [], {}
    for i in IDS:
        n, finger = ARM.robot.joint_names[i], i in ARM.finger_ids
        joints.append({"name": n, "type": "prismatic" if finger else "revolute", "unit": "m" if finger else "rad",
                       "position_limits": [round(float(v), 5) for v in lim[i]], "velocity_limit": pos(vel[i]), "effort_limit": pos(eff[i]),
                       "group": "fingers" if finger else "arm"})
        gains[n] = {"stiffness": float(kp[i]), "damping": float(kd[i])}
    shape = {k: np.round(v, 4).tolist() for k, v in ENV.robot_geometry(max_points=128).items()}
    return {"name": "franka-panda", "description": "Franka Emika Panda, a 7-joint arm with a parallel gripper, on a fixed base",
            "base": {"type": "fixed", "pose": pose_of(transform(BASE_P, BASE_Q))}, "joints": joints,
            "grippers": {"hand": {"joints": FINGERS, "opening_m": [0.0, 0.08], "tcp_frame": "tcp",
                                  "command": "the last value of each row: the opening between the finger pads (m); the fingers are position-driven, so an "
                                             "opening smaller than what is between them squeezes it, harder the smaller it is"}},
            "controller": {"type": "differential inverse kinematics to joint position targets, with a weak pull of the redundant joint towards the home "
                                   "posture; the arm is gravity compensated", "control_hz": HZ, "gains": gains,
                           "note": "the arm follows the target it is given at once: stream a path for a controlled motion"},
            "tcp": {"tcp": {"parent_link": "panda_hand", "link_T_frame": KIN.tcp.tolist(),
                            "definition": "the point between the fingertips; +z is the approach direction, the fingers open along y"}},
            "surface_points": {"frame": "each link's own frame, m", "links": shape}}


KIN_SPEC = {"endpoint": "/kinematics", "joint_names": list(JOINTS), "frame": "world", "quaternion_order": "wxyz", "links": KIN.links,
            "tcp_frames": ["tcp"], "ee_frames": ["tcp", "panda_hand"], "ik_targets": ["tcp", "panda_hand"],
            "ik": {"solver": "damped least squares within the joint limits", "tol_pos_m": 1e-4, "tol_rot_rad": 1e-3, "max_iters": 300},
            "stateless": True, "note": "the arm alone: no collisions"}


def kin_check() -> float:
    """The largest distance between the kinematic model's links and the robot's own (m), at the start."""
    d = ARM.robot.data
    Ts = KIN.fk(d.joint_pos[0, ARM.arm_ids].tolist())
    names = list(ARM.robot.body_names)
    return max(float(np.linalg.norm(Ts[n][:3, 3] - d.body_link_pos_w[0, names.index(n)].detach().cpu().numpy()))
               for n in KIN.links if n in names)


# ---------------------------------------------------------------- /spec
DEFAULT_FPS = 2                 # frames per second of robot time of a call that names no video_fps
KIN_DEV = kin_check()
if KIN_DEV > 0.002:
    raise RuntimeError(f"kinematic model: a link is {KIN_DEV * 1000:.2f} mm from the robot's own")
SPEC = {
    "protocol": L.PROTOCOL, "simulator": "robocaution", "robot": "franka-panda", "task_text": statement(S.ep.instruction, "standard"),
    "control_hz": HZ, "max_chunk_s": MAX_CHUNK_S, "max_frames_per_call": MAX_FRAMES, "max_video_fps": int(HZ),
    "cameras": {c: camera_spec(c) for c in NAMES}, "default_cameras": NAMES,
    "action_types": {
        "ee_pose": {"dim": DIM, "layout": list(RE.ROW), "frame": "world", "quaternion": "wxyz",
                    "description": "8 values: the target pose of the tool centre point (position in m, quaternion wxyz) and the gripper opening "
                                   "(m, 0 closed, 0.08 open)",
                    "semantics": f"targets streamed at {HZ:g} Hz: rows dt apart (a whole multiple of {STEP_S:g} s), linear between rows (quaternions "
                                 "slerped, the first row from the target in force) or hold; the last row stays in force after the call",
                    "limits": {"gripper_opening": [0.0, 0.08]}},
        "not_yet": ["joint_position", "joint_delta", "joint_velocity", "ee_delta", "joint_torque"]},
    "proprio_layout": LAYOUT, "proprio_groups": GROUPS, "static": {},
    "world": {"frame": FRAMES[S.ep.frame], "up": "+z", "units": {"length": "m", "angle": "rad", "time": "s", "force": "N"},
              "quaternion_order": "wxyz", "camera_axes": "intrinsic_cv / extrinsic_cv: OpenCV camera axes (x right, y down, z forward); "
                                                       "cam2world_gl: OpenGL axes (x right, y up, z back)"},
    "budget": {"reset": 0, "steps": S.max_steps, "wall_clock_s": float(os.environ.get("RCB_WALL_CLOCK_S", "1800")),
               "default_video_fps": DEFAULT_FPS},
    "max_control_steps": S.max_steps,
    "episode": "one episode, no reset; it ends at your POST /finish, at the simulated time limit, when one of the task's limits is exceeded (it has "
               "then failed), when your session ends or on a service error. The robot then holds its last command for 1 s and the end conditions "
               "are checked",
    "robot_spec": robot_spec(), "kinematics": KIN_SPEC,
    "depth": {"modes": list(L.DEPTH_MODES), "default": "none", "kind": "z-depth", "unit": "m", "invalid": 0, "max_m": L.DEPTH_MAX_M,
              "frames_encoding": "uint16 mm, zlib", "noise": L.DEPTH_NOISE},
}
L.check_spec(SPEC)
EP.scene_built()


# ---------------------------------------------------------------- the end of the episode
def write_final() -> None:
    if not L.final_verdict(DATA):
        L._write_json(os.path.join(DATA, "final.json"), {**record(), "finalized": False})


def record() -> dict:
    n = steps()
    return {"success": bool(E["success"]), "steps": E["step"], "calls": E["calls"], "control_steps": n, "n_actions": n,
            "sim_time_s": round(n / HZ, 4), "elapsed_s": round((E.get("t_end") or time.time()) - E["t0"], 1), "reason": E["reason"],
            "done": E["done"], "protocol": L.PROTOCOL, **{k: START[k] for k in ("instance_exact", "instance_max_abs_diff", "instance_mismatch")},
            **EP.final_fields(), **AE.final_fields(E, n)}


def finish(reason: str) -> None:
    if E["done"]:
        return
    E["done"], E["reason"], E["t_end"] = True, reason, time.time()
    if reason != "error":
        E["end_sha"] = S.state_sha()    # the state the journal leads to: the final window below is not journaled
        if reason in AE.END_STATE_REASONS:
            S.settle()                  # the last command held over the final window; not part of the journal
        v = S.verdict()
        E["verdict"] = v
        E["success"] = bool(v["success"]) and reason in AE.END_STATE_REASONS
    EP.log({"ev": "end", "reason": reason, "step": E["step"], "control_steps": steps(), "success": E["success"], "exceeded": E["exceeded"],
            "verdict": E["verdict"]})
    write_final()


def dump() -> None:
    """The graded episode's record for the collect hook."""
    np.savez_compressed(os.path.join(DATA, "trajectory.npz"), actions=np.asarray(TRAJ, dtype=np.float64).reshape(-1, DIM),
                        control_dt=ENV.control_dt)
    v = E["verdict"] or {}
    L._write_json(os.path.join(DATA, "episode.json"),
                  {**record(), "progress": v.get("progress", 0.0), "live_sha": v.get("final_sha"), "end_conditions": v.get("end_conditions"),
                   "limits": v.get("limits"), "limits_exceeded": v.get("limits_exceeded") or sorted(E["exceeded"] or {}),
                   "integrity_ok": v.get("integrity_ok")})


def end_from_signal() -> None:
    """The collect hook's signal: the agent is gone. End and grade the episode, write its record, release the simulator."""
    try:
        with LOCK:
            E["exiting"] = True
            if not E["done"]:
                finish("timeout")
            dump()
            EP.log({"ev": "exit"})
            if not os.path.exists(PID_FILE):
                with open(PID_FILE, "w") as f:
                    f.write(str(os.getpid()))
    except Exception:  # noqa: BLE001 -- no record: the hook reports an infrastructure failure
        traceback.print_exc()
        RE.exit_process(0)
    RE.exit_process(0)


# ---------------------------------------------------------------- requests
def number(meta: dict, key: str, default: float) -> float:
    v = meta.get(key)
    if v is None:
        return float(default)
    if isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v):
        raise ValueError(f"{key} must be a finite number")
    return float(v)


def choice(meta: dict, key: str, default: str, allowed: tuple) -> str:
    v = meta.get(key, default)
    v = default if v is None else v
    if v not in allowed:
        raise ValueError(f"{key} must be {'|'.join(allowed)}")
    return v


def view(meta: dict, video_default: str) -> dict:
    """The observation fields of a request: cameras, frame stride, video and depth mode."""
    cams = meta.get("cameras")
    cams = NAMES if cams is None else [cams] if isinstance(cams, str) else cams
    if not isinstance(cams, (list, tuple)) or not cams or any(c not in NAMES for c in cams):
        raise ValueError(f"cameras must be a non-empty list of names from {NAMES}")
    fps = number(meta, "video_fps", DEFAULT_FPS)
    if not 1 <= fps <= int(HZ):
        raise ValueError(f"video_fps must be in [1, {int(HZ)}]")
    video = choice(meta, "video", video_default, ("mp4", "frames", "both", "none"))
    return {"cams": list(dict.fromkeys(cams)), "fps": fps, "video": video, "depth": L.depth_mode(meta),
            "every": (1 << 62) if video == "none" else max(1, round(HZ / fps))}


def recorder(v: dict, n_steps: int) -> L.Recorder:
    """The call's recorder, once the images it will take are within the budget."""
    n = L.frames_per_call(n_steps, v["every"]) if n_steps else 1
    L.check_frames(len(v["cams"]), n, v["depth"] in ("frames", "legacy"), MAX_FRAMES)
    return L.Recorder(v["cams"], v["every"], grab, proprio, extrinsics, steps, depth=v["depth"], clock_hz=HZ, max_images=MAX_FRAMES)


def apply(row) -> None:
    TRAJ.append(np.asarray(row, dtype=np.float64).copy())
    E["tgt"] = [float(x) for x in row]
    S.step(row)


def control_step(row, rec: L.Recorder) -> bool:
    """One control step, journaled. True when the call must stop here."""
    apply(row)
    stop = EP.journal(row)
    rec.tick()
    over = WATCH.exceeded()
    if over:
        E["exceeded"] = over
        finish("limit_exceeded")
    return E["done"] or stop


def interpolate(a, b, t: float) -> np.ndarray:
    a, b = np.asarray(a, float), np.asarray(b, float)
    return np.concatenate([a[:3] + t * (b[:3] - a[:3]), slerp(a[3:7], b[3:7], t), [a[7] + t * (b[7] - a[7])]])


def meta_common(cams) -> dict:
    n, t = steps(), L.agent_time(E)
    return {"step": E["step"], "calls": E["calls"], "control_steps": n, "sim_time_s": round(n / HZ, 4), "time_s": round(t, 2),
            "time_left_s": max(0.0, round(SPEC["budget"]["wall_clock_s"] - t, 1)), **AE.steps_left(n),
            "proprio": {"layout": LAYOUT, "now": proprio().tolist()}, "done": E["done"], "reason": E["reason"], "cameras": camera_meta(cams)}


def save_call(meta: dict) -> None:
    d = os.path.join(DATA, "calls", f"{E['calls']:06d}")
    os.makedirs(d, exist_ok=True)
    L._write_json(os.path.join(d, "meta.json"), L._jsonable({k: v for k, v in meta.items() if k != "cameras"}))


def executing(fn, *args):
    """Once a call runs, a ValueError is a simulator error (500), not a bad request (400)."""
    try:
        return fn(*args)
    except ValueError as e:
        raise RuntimeError(f"during execution: {e}") from e


def do_submit(meta: dict, A):
    if meta.get("type") != "ee_pose":
        raise ValueError("type must be ee_pose")
    A = RE.check_rows(A)
    dt, interp = number(meta, "dt", 1.0 / HZ), choice(meta, "interpolate", "linear", ("linear", "hold"))
    k = dt * HZ
    if k < 0.99 or abs(k - round(k)) > 2e-3:             # 2e-3: a period written with four decimals is the period
        raise ValueError(f"dt must be a positive whole multiple of the control period, {STEP_S:g} s")
    k = round(k)
    if len(A) * k > MAX_CHUNK_S * HZ + 1e-9:
        raise ValueError(f"chunk longer than max_chunk_s = {MAX_CHUNK_S:g}: {len(A)} rows x {dt:g} s")
    v = view(meta, "mp4")
    return executing(run_submit, A, dt, k, interp, v, recorder(v, len(A) * k), str(meta.get("note") or "")[:500])


def run_submit(A, dt, k, interp, v, rec, note):
    before, row0, stop, clipped = steps(), E["step"], False, []
    E["calls"] += 1
    rec.tick(force=True)
    prev = np.asarray(E["tgt"], dtype=np.float64)
    for i, row in enumerate(A):
        g = min(max(row[7], 0.0), 0.08)
        if g != row[7]:
            clipped.append({"row": i, "index": 7, "reason": "gripper_opening outside [0, 0.08]"})
            row = np.array([*row[:7], g])
        E["step"] += 1
        for j in range(1, k + 1):
            stop = control_step(row if interp == "hold" or j == k else interpolate(prev, row, j / k), rec)
            if stop:
                break
        prev = row
        if stop:
            break
    rec.tick(force=True, last=True)
    out = {**meta_common(v["cams"]), "chunk_id": E["calls"], "type": "ee_pose", "executed_rows": E["step"] - row0,
           "control_steps_chunk": steps() - before, "planned_duration_s": round(len(A) * k / HZ, 4), "clipped": clipped[:200],
           "n_clipped": len(clipped), "plan": [], "ok": True}
    EP.log({"ev": "submit", "call": E["calls"], "type": "ee_pose", "rows": E["step"] - row0, "dt": dt, "interpolate": interp,
            "cameras": v["cams"], "note": note, "depth": v["depth"], "control_steps": steps() - before, "n_clipped": len(clipped)})
    save_call(out)
    return out, rec.parts(v["video"], v["fps"])


def do_observe(meta: dict):
    """The current frame; the layer also runs its hold chunks here (``seconds`` > 0)."""
    n = round(number(meta, "seconds", 0.0) * HZ)
    if not 0 <= n <= MAX_CHUNK_S * HZ:
        raise ValueError(f"seconds must be in [0, {MAX_CHUNK_S:g}]")
    v = view(meta, "frames")
    return executing(run_observe, n, v, recorder(v, n))


def run_observe(n, v, rec):
    before = steps()
    E["calls"] += 1
    rec.tick(force=True, last=not n)
    if n and not E["done"]:
        hold = np.asarray(E["tgt"], dtype=np.float64)
        for _ in range(n):
            if control_step(hold, rec):
                break
        rec.tick(force=True, last=True)
    out = {**meta_common(v["cams"]), "obs_id": E["calls"], "seconds": n / HZ, "control_steps_watch": steps() - before, "ok": True}
    EP.log({"ev": "observe", "call": E["calls"], "seconds": n / HZ, "cameras": v["cams"], "depth": v["depth"]})
    return out, rec.parts(v["video"] if n or v["video"] != "mp4" else "frames", v["fps"])


def state_sha() -> str:
    return E["end_sha"] or S.state_sha()


def status() -> dict:
    return {"step": E["step"], "calls": E["calls"], "control_steps": steps(), "done": E["done"], "reason": E["reason"],
            "elapsed_s": round(time.time() - E["t0"], 1), **AE.steps_left(steps())}


# ---------------------------------------------------------------- serve
E["tgt"] = S.target().tolist()
EP.begin(state=E, step=apply, state_sha=state_sha, proprio=proprio, spec=SPEC, on_end=end_from_signal,
         start_event={"scene": S.ep.task_id, "tier": S.ep.difficulty, "seed": S.ep.seed, "kinematics_dev_m": round(KIN_DEV, 6), **START})
E["ready"] = True
write_final()
with open(PID_FILE, "w") as _f:
    _f.write(str(os.getpid()))
print(f"{L.PROTOCOL} robot service ready (startup {EP.n_startups}, resumes {EP.resumes}); {json.dumps(START)}", flush=True)
AE.serve(AE.Service(spec=SPEC, lock=LOCK, state=E, submit=do_submit, observe=do_observe, kinematics=lambda r: KIN.answer(r, HOME),
                    status=status, on_submit_error=lambda exc: finish("error"), log=EP.log, episode=EP, state_sha=state_sha,
                    proprio=proprio, finish=lambda: finish("finished"), end_step_limit=lambda: finish("step_limit"),
                    record_frames=os.environ.get("RCB_RECORD_FRAMES", "0") == "1"),
         port=int(os.environ.get("RCB_PORT", "8000")))
