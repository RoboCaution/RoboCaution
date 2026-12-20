"""Multi-view episode videos (needs ``--enable_cameras``).

    cams = VideoRecorder(sim, ep, out_dir)       # BEFORE sim.reset(): cameras initialise on play
    sim.reset(); ...
    cams.start()                                 # aim cameras, warm up RTX, first frame
    env.hooks.append(cams)                       # one frame every 1/fps s of sim time
    ...
    cams.close()                                 # -> <out>/video_<view>.mp4 + video_grid.mp4

Rendering never steps physics (``SimulationContext.render`` disables playSimulations around the
app update), so a recorded episode evolves exactly like an unrecorded one.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import torch

import isaaclab.sim as sim_utils
from isaaclab.sensors import Camera, CameraCfg

from ...core.geometry import quat_rotate
from ...core.layout import Episode

# name -> (direction from target to eye, framing: "all" = task objects + robot, "obj" = objects only)
VIEWS = {
    "iso":     ((1.0, -0.8, 0.8), "all"),
    "iso_l":   ((1.0, 0.8, 0.8), "all"),
    "front":   ((1.0, 0.0, 0.35), "all"),
    "side":    ((0.0, -1.0, 0.35), "all"),
    "top":     ((0.02, 0.0, 1.0), "all"),
    "closeup": ((1.0, -0.6, 1.0), "obj"),
    "robot":   (None, "obj"),               # over the robot's shoulder
}
DEFAULT_VIEWS = ("iso", "front", "top", "closeup")
LABELS = {"iso": "iso (front-right)", "iso_l": "iso (front-left)", "front": "front", "side": "right side",
          "top": "top", "closeup": "objects close-up", "robot": "robot POV"}


def _robot_bases(ep: Episode):
    out = []
    for b in ep.robot_bases:
        out.append((np.asarray(b[:3], dtype=float), np.radians(float(b[3]))))
    return out


def _framing(ep: Episode, with_robot: bool):
    pts = []
    for b in ep.bodies:
        if b.name.lower() in ("table", "floor", "ground") or (b.kind == "visual" and b.opacity < 0.05):
            continue
        c, h = b.local_aabb()
        if not np.all(np.isfinite(h)) or np.max(h) > 1.0:              # tables, walls, pedestals
            continue
        corners = c + h * np.array([[sx, sy, sz] for sx in (-1, 1) for sy in (-1, 1) for sz in (-1, 1)])
        pts.append(np.asarray(b.pos) + quat_rotate(np.asarray(b.quat), corners))
    for ch in ep.chains:
        pts.append(np.asarray(ch.nodes, dtype=float))
    if with_robot or not pts:
        for xyz, _ in _robot_bases(ep):
            pts.append(np.array([xyz, xyz + [0, 0, 0.8]], dtype=float))
    P = np.concatenate([np.atleast_2d(p) for p in pts])
    lo, hi = P.min(0), P.max(0)
    return (lo + hi) / 2, float(np.max(hi - lo))


def eye_target(ep: Episode, view: str):
    d, frame = VIEWS[view]
    center, size = _framing(ep, with_robot=(frame == "all"))
    if view == "robot":
        xyz, yaw = _robot_bases(ep)[0]
        fwd = np.array([np.cos(yaw), np.sin(yaw), 0.0])
        side = np.array([-np.sin(yaw), np.cos(yaw), 0.0])
        return xyz - 0.25 * fwd - 0.40 * side + [0, 0, 1.45], center
    dist = (1.5 * size + 0.6) if frame == "all" else (1.3 * size + 0.3)
    return center + dist * np.asarray(d) / np.linalg.norm(d), center


def wait_ready(sim, cams: dict, tries: int = 120) -> bool:
    """Render until every camera returns data. Right after start-up (especially with several Isaac
    processes rendering on one GPU) the replicator annotators may not be attached yet and
    cam.update() raises; rendering does not step physics, so waiting here costs no sim time."""
    for _ in range(tries):
        try:
            for cam in cams.values():
                cam.update(dt=0.0, force_recompute=True)
                _ = cam.data.output["rgb"]
            return True
        except Exception:                                            # noqa: BLE001
            sim.render()
    return False


class VideoRecorder:
    """Records every camera view into its own mp4 plus a labelled grid mp4."""

    def __init__(self, sim, ep: Episode, out_dir, views=DEFAULT_VIEWS, width: int = 960, height: int = 640,
                 fps: float = 25.0, title: str = ""):
        self.sim, self.ep, self.out = sim, ep, Path(out_dir)
        # built-in views, or the episode's own fixed cameras by name (forward / left / right: scenes
        # whose set encloses the work area, where the built-in views land outside the room)
        self.fixed = {c["name"]: c for c in (ep.cameras or []) if c.get("kind") == "fixed"}
        self.views = [v for v in views if v in VIEWS or v in self.fixed]
        self.W, self.H, self.fps = width, height, fps
        self.title = title or f"{ep.task_id}  {ep.difficulty}  {ep.robot}  seed {ep.seed}"
        self.cams = {v: Camera(CameraCfg(
            prim_path=f"/World/VideoCam_{v}", update_period=0, height=height, width=width, data_types=["rgb"],
            spawn=sim_utils.PinholeCameraCfg(focal_length=18.0, horizontal_aperture=20.955,
                                            clipping_range=(0.01, 50.0)))) for v in self.views}
        self.writers, self.next_t, self.frames = {}, 0.0, 0
        self.failed, self.fail_streak, self.disabled = 0, 0, False
        self.loads = 0                          # env.load_checkpoint() calls so far (dev runs)

    # ------------------------------------------------------------------ hook interface
    def pre_physics(self, t: float) -> None:
        pass

    def post_physics(self, t: float) -> None:
        if t + 1e-9 >= self.next_t:
            self._capture(t)

    def finish(self) -> None:
        pass

    def restore_state(self, _state, t: float) -> None:
        """env.load_checkpoint(): keep recording from the restored time. The video shows every branch in
        the order it was simulated; the overlay clock jumps back and counts the loads."""
        import math
        self.loads += 1
        self.frames = int(math.floor(t * self.fps + 1e-9))
        self.next_t = self.frames / self.fps                       # <= t: the next physics step records

    # ------------------------------------------------------------------
    def start(self, warmup: int = 24) -> None:
        import imageio.v2 as imageio
        dev = self.sim.device
        for v, cam in self.cams.items():
            eye, target = (self.fixed[v]["eye"], self.fixed[v]["target"]) if v not in VIEWS else eye_target(self.ep, v)
            cam.set_world_poses_from_view(torch.tensor(eye, dtype=torch.float32, device=dev)[None],
                                          torch.tensor(target, dtype=torch.float32, device=dev)[None])
        for _ in range(warmup):                                     # RTX textures / accumulation / denoiser
            self.sim.render()
        if not wait_ready(self.sim, self.cams):
            print("[video] cameras never became ready; recording disabled for this episode", flush=True)
            self.disabled = True
            return
        self.out.mkdir(parents=True, exist_ok=True)
        kw = dict(fps=self.fps, codec="libx264", quality=7, macro_block_size=16, pixelformat="yuv420p")
        for v in self.views:
            self.writers[v] = imageio.get_writer(self.out / f"video_{v}.mp4", **kw)
        self.writers["_grid"] = imageio.get_writer(self.out / "video_grid.mp4", **kw)
        self._capture(0.0)

    def _capture(self, t: float) -> None:
        """One frame of every view. A rendering failure never ends the episode: the frame is
        skipped, and after 50 failures in a row recording stops (the episode and its log go on)."""
        if self.disabled:
            return
        self.frames += 1
        self.next_t = self.frames / self.fps
        try:
            self.sim.render()
            imgs = {}
            for v, cam in self.cams.items():
                cam.update(dt=0.0, force_recompute=True)
                imgs[v] = cam.data.output["rgb"][0, ..., :3].cpu().numpy().astype(np.uint8)
        except Exception as e:                                       # noqa: BLE001  (replicator / annotator)
            self.failed += 1
            self.fail_streak += 1
            if self.fail_streak == 1:
                print(f"[video] frame at t={t:.2f}s failed ({type(e).__name__}: {e}); skipping", flush=True)
            if self.fail_streak >= 50:
                print("[video] 50 frames failed in a row; recording stopped for this episode", flush=True)
                self.disabled = True
            return
        self.fail_streak = 0
        for v, img in imgs.items():
            self.writers[v].append_data(img)
        self.writers["_grid"].append_data(self._grid(imgs, t))

    def _grid(self, imgs: dict, t: float) -> np.ndarray:
        from PIL import Image, ImageDraw, ImageFont
        cols = 2 if len(imgs) > 1 else 1
        rows = (len(imgs) + cols - 1) // cols
        G = Image.new("RGB", (cols * self.W, rows * self.H), "black")
        font = ImageFont.load_default(size=max(14, self.H // 24))
        for i, (v, im) in enumerate(imgs.items()):
            tile = Image.fromarray(im)
            d = ImageDraw.Draw(tile)
            d.text((10, 8), LABELS.get(v, v), fill="white", stroke_width=3, stroke_fill="black", font=font)
            if i == 0:
                label = f"{self.title}   t = {t:6.2f} s"
                if self.loads:
                    label += f"   (checkpoint loads: {self.loads})"
                d.text((10, self.H - 8 - self.H // 24), label, fill="white",
                       stroke_width=3, stroke_fill="black", font=font)
            G.paste(tile, ((i % cols) * self.W, (i // cols) * self.H))
        return np.asarray(G)

    def close(self) -> None:
        for w in self.writers.values():
            w.close()
        self.writers = {}
