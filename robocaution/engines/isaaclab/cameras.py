"""Observation cameras (Episode.cameras, built by core/cameras.py), read through
``env.get_camera(name)`` / ``env.get_observation()``.

    cams = TaskCameras(sim, ep)          # BEFORE sim.reset(): Isaac Lab cameras initialise on play
    sim.reset(); ...
    cams.start()                         # aim + warm up the renderer
    env.cameras = cams                   # RDEnv binds its link poses for the mounted cameras

Two kinds of entries:

- ``fixed``: {name, eye, target, width, height, focal_length, horizontal_aperture}; never moves.
- ``mounted``: {name, mount: "<prefix>/<link>", offset_pos, offset_quat_ros, ...}; rigidly attached to a
  robot link (franka ``wrist`` on panda_hand). Before every frame the camera is placed at the link's
  current pose composed with the offset (the camera's ROS axes in the link frame), so the image and
  the returned pose always match the robot state at the time of the frame.

Rendering happens only when a frame is requested and never steps physics (``SimulationContext.render``
pauses the simulation around the app update), so it costs wall-clock time but no simulated time.
Depth (``distance_to_image_plane``) is rendered with RGB but returned only when asked for.

Every frame carries its calibration and time: ``t`` (simulated s), ``K``, ``width``/``height``,
``pos`` / ``quat_ros`` (camera pose in the world, ROS axes +x right, +y down, +z forward) and the
4x4 ``T_world_cam`` (camera-to-world).
"""
from __future__ import annotations

import numpy as np
import torch

import isaaclab.sim as sim_utils
from isaaclab.sensors import Camera, CameraCfg

from ...core.cameras import quat_from_matrix as _quat_from_R
from ...core.geometry import quat_rotate
from ...core.layout import Episode

MOUNT_WARMUP = 3        # renders after moving a mounted camera (RTX temporal accumulation)
PRIME_READS = 6         # render + read cycles after a mounted camera's first placement (see _prime)


def _R(q) -> np.ndarray:
    w, x, y, z = (float(v) for v in q)
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
                     [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
                     [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)]])


class TaskCameras:
    def __init__(self, sim, ep: Episode):
        self.sim = sim
        self.specs = {c["name"]: {"kind": "fixed", **c} for c in (ep.cameras or [])}
        self.mounted = {n for n, c in self.specs.items() if c["kind"] == "mounted"}
        self.body_pose = None                         # callable("<prefix>/<link>") -> (pos, quat wxyz); env binds it
        # A scripted robot moves between frames: temporal anti-aliasing needs a few renders to catch up.
        self._motion_warmup = 4 if any(h.type == "partner_transfer" for h in ep.hooks) else 0
        self._last_render_s = 0.0
        self.cams = {}
        for name, c in self.specs.items():
            self.cams[name] = Camera(CameraCfg(
                prim_path=f"/World/TaskCam_{name}", update_period=0, height=int(c.get("height", 320)),
                width=int(c.get("width", 320)), data_types=["rgb", "distance_to_image_plane"],
                spawn=sim_utils.PinholeCameraCfg(focal_length=float(c.get("focal_length", 14.0)),
                                                horizontal_aperture=float(c.get("horizontal_aperture", 20.955)),
                                                clipping_range=(0.01, 20.0))))
        self.poses: dict = {}
        self._mount_pose: dict = {}                    # last world pose a mounted camera was placed at

    def start(self, warmup: int = 12) -> None:
        dev = self.sim.device
        for name, cam in self.cams.items():
            if name in self.mounted:
                continue
            c = self.specs[name]
            cam.set_world_poses_from_view(torch.tensor(c["eye"], dtype=torch.float32, device=dev)[None],
                                          torch.tensor(c["target"], dtype=torch.float32, device=dev)[None])
        for _ in range(warmup):                       # RTX textures / accumulation
            self.sim.render()
        from .video import wait_ready
        if not wait_ready(self.sim, self.cams):
            raise RuntimeError("task cameras never became ready")
        # Pose from the camera prim itself (what the renderer uses). Isaac Lab's cam.data.pos_w /
        # quat_w_ros stay zero / NaN with CPU physics.
        self.poses = {name: self._prim_pose(f"/World/TaskCam_{name}") for name in self.cams}
        if self.body_pose is not None:
            self._prime()

    def bind(self, body_pose) -> None:
        """RDEnv: link poses for the mounted cameras."""
        self.body_pose = body_pose
        if self.poses:
            self._prime()

    def _prime(self) -> None:
        """First placement of the mounted cameras. Until then they sit at the world origin, often inside
        a counter; the first two RGB reads after they leave it are black (depth is right), however many
        renders come before the read. Read them here so that no caller gets those frames."""
        self._place_mounted(force=True)
        for _ in range(PRIME_READS if self.mounted else 0):
            self._render_update([self.cams[n] for n in self.mounted])

    @staticmethod
    def _prim_pose(path: str):
        import omni.usd
        from pxr import UsdGeom
        prim = omni.usd.get_context().get_stage().GetPrimAtPath(path)
        m = np.array(UsdGeom.Xformable(prim).ComputeLocalToWorldTransform(0.0), dtype=np.float64)   # row-vector convention
        R_gl, pos = m[:3, :3].T.copy(), m[3, :3].copy()            # columns = camera axes in world (OpenGL: x right, y up, -z forward)
        R_gl /= np.linalg.norm(R_gl, axis=0, keepdims=True)
        R_ros = R_gl @ np.diag([1.0, -1.0, -1.0])                  # ROS: x right, y down, z forward
        return pos, _quat_from_R(R_ros)

    @property
    def names(self) -> list[str]:
        return list(self.cams)

    # ------------------------------------------------------------------ mounted cameras
    def mount_world_pose(self, name: str):
        """World pose (pos, quat_ros wxyz) of a mounted camera for the link's current pose."""
        c = self.specs[name]
        if self.body_pose is None:
            raise RuntimeError(f"camera {name!r} is mounted on {c['mount']} but no robot is bound")
        p_b, q_b = self.body_pose(c["mount"])
        pos = np.asarray(p_b, float) + quat_rotate(np.asarray(q_b, float), np.asarray(c["offset_pos"], float))
        R = _R(q_b) @ _R(c["offset_quat_ros"])
        return pos, _quat_from_R(R)

    def _place(self, name: str, pos, quat_ros) -> None:
        dev = self.sim.device
        self.cams[name].set_world_poses(torch.tensor(np.asarray(pos), dtype=torch.float32, device=dev)[None],
                                        torch.tensor(np.asarray(quat_ros), dtype=torch.float32, device=dev)[None],
                                        convention="ros")
        self._mount_pose[name] = (np.asarray(pos, float), np.asarray(quat_ros, float))
        self.poses[name] = self._prim_pose(f"/World/TaskCam_{name}")

    def _place_mounted(self, force: bool = False) -> bool:
        """Put every mounted camera at its link's current pose; True if any of them moved."""
        moved = False
        for name in self.mounted:
            pos, q = self.mount_world_pose(name)
            old = self._mount_pose.get(name)
            if (force or old is None or np.linalg.norm(old[0] - pos) > 1e-5
                    or abs(abs(float(np.dot(old[1], q))) - 1.0) > 1e-9):
                self._place(name, pos, q)
                moved = True
        return moved

    def checkpoint_state(self) -> dict:
        return {}                                     # the cameras follow the scene: nothing to save

    def restore_state(self, state: dict) -> None:
        """env.load_checkpoint(): the scene may have jumped, so the next frame gets the motion warm-up;
        mounted cameras follow the restored robot on the next frame."""
        self._last_render_s = float("-inf")

    # ------------------------------------------------------------------ frames
    def info(self, name: str) -> dict:
        """Static calibration of one camera: intrinsics + (fixed) world pose or (mounted) link offset."""
        c, cam = self.specs[name], self.cams[name]
        d = {"name": name, "kind": c["kind"], "width": int(c.get("width", 320)), "height": int(c.get("height", 320)),
             "K": cam.data.intrinsic_matrices[0].detach().cpu().numpy().astype(np.float64)}
        if name in self.mounted:
            R = _R(c["offset_quat_ros"])
            T = np.eye(4)
            T[:3, :3], T[:3, 3] = R, c["offset_pos"]
            d.update(mount=c["mount"], offset_pos=np.asarray(c["offset_pos"], float),
                     offset_quat_ros=np.asarray(c["offset_quat_ros"], float), T_link_cam=T)
        else:
            pos, q = self.poses[name]
            d.update(eye=list(c["eye"]), target=list(c["target"]), pos=pos.copy(), quat_ros=q.copy(),
                     T_world_cam=_T(pos, q))
            if c.get("note"):
                d["note"] = c["note"]                                  # extra scene view: what it shows
        return d

    def get(self, name: str, *, time_s: float = 0.0, depth: bool = False) -> dict:
        """One camera's frame (see get_many)."""
        return self.get_many([name], time_s=time_s, depth=depth)[name]

    def get_many(self, names, *, time_s: float = 0.0, depth=False) -> dict[str, dict]:
        """{name: frame} of several cameras at the same moment. Every render draws all cameras, so the
        warm-ups and the render are done once for the whole set. ``depth``: True (all of ``names``),
        False, or a collection of camera names."""
        names = list(names)
        for n in names:
            if n not in self.cams:
                raise KeyError(f"no camera {n!r}; this scene has {self.names}")
        want = set(names) if depth is True else set(depth or ())
        moved = self._place_mounted() if self.mounted else False
        # After a long gap between observations, RTX can blend a moving robot's previous pose into
        # the first RGB frame.
        if time_s - self._last_render_s >= 0.1:
            for _ in range(self._motion_warmup):
                self.sim.render()
        if moved:
            for _ in range(MOUNT_WARMUP):
                self.sim.render()
        self._last_render_s = time_s
        self._render_update([self.cams[n] for n in names])
        return {n: self._frame(n, time_s, n in want) for n in names}

    def _frame(self, name: str, time_s: float, depth: bool) -> dict:
        cam = self.cams[name]
        out = cam.data.output
        pos, q = self.poses[name]
        res = {
            "camera": name,
            "t": float(time_s),
            "rgb": out["rgb"][0, ..., :3].detach().cpu().numpy().astype(np.uint8),
            "K": cam.data.intrinsic_matrices[0].detach().cpu().numpy().astype(np.float64),
            "width": int(self.specs[name].get("width", 320)),
            "height": int(self.specs[name].get("height", 320)),
            "pos": pos.copy(),
            "quat_ros": q.copy(),
            "T_world_cam": _T(pos, q),
        }
        if depth:
            d = out["distance_to_image_plane"][0, ..., 0].detach().cpu().numpy().astype(np.float32)
            d[~np.isfinite(d)] = np.inf
            res["depth"] = d
        return res

    def _render_update(self, cams) -> None:
        """One render, then read every camera of ``cams``."""
        for attempt in range(20):                     # transient replicator errors: render again
            self.sim.render()
            try:
                for cam in cams:
                    cam.update(dt=0.0, force_recompute=True)
                return
            except Exception:                         # noqa: BLE001
                if attempt == 19:
                    raise


def _T(pos, quat_ros) -> np.ndarray:
    T = np.eye(4)
    T[:3, :3], T[:3, 3] = _R(quat_ros), pos
    return T
