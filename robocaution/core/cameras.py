"""Observation cameras of an episode, without Isaac Sim.

Every episode has four 320x320 cameras (``_common.yaml`` ``cameras:``), more in scenes that add
their own extra views:

- three fixed views that each scene designs in its spec ``cameras:`` list, named ``forward``
  (behind and above the robot, looking +x over it at the work area), ``left`` (on the robot's +y
  side) and ``right`` (on its -y side), each with a world ``eye`` and ``target``;
- optional extra fixed views of a scene, listed after those three in the same ``cameras:`` list with
  any other name and a ``note`` that says what they show (e.g. ``low``: at table height, looking
  into an opening the other views cannot see into);
- one embodiment camera that the robot entry in ``_common.yaml`` declares (franka: ``wrist``, on
  ``panda_hand``), which moves with its link. Its mount is given in the link frame (``pos``, looking
  at ``target`` with ``up`` towards the top of the image) and converted here to ``offset_pos`` +
  ``offset_quat_ros``: the camera's ROS axes (+x right, +y down, +z forward) in the link frame.

Episode.cameras entries: {name, kind: "fixed", eye, target, width, height, focal_length,
horizontal_aperture[, note]} or {name, kind: "mounted", mount: "<prefix>/<link>", offset_pos, offset_quat_ros,
width, height, focal_length, horizontal_aperture}.
"""
from __future__ import annotations

import numpy as np

from .spec import SpecError, load_common

FIXED_VIEWS = ("forward", "left", "right")


def look_rotation(eye, target, up) -> np.ndarray:
    """Columns = camera ROS axes (+x right, +y down, +z forward) for an eye looking at target with
    ``up`` towards the top of the image, in the frame eye/target/up are given in."""
    z = np.asarray(target, float) - np.asarray(eye, float)
    z /= np.linalg.norm(z)
    x = np.cross(z, np.asarray(up, float))          # right = forward x up
    if np.linalg.norm(x) < 1e-6:
        raise SpecError(f"camera up {up} is parallel to its viewing direction")
    x /= np.linalg.norm(x)
    y = np.cross(z, x)                               # down
    return np.stack([x, y, z], axis=1)


def quat_from_matrix(R: np.ndarray) -> np.ndarray:
    """wxyz quaternion (w >= 0) of a rotation matrix."""
    t = np.trace(R)
    if t > 0:
        s = 2.0 * np.sqrt(t + 1.0)
        q = [0.25 * s, (R[2, 1] - R[1, 2]) / s, (R[0, 2] - R[2, 0]) / s, (R[1, 0] - R[0, 1]) / s]
    else:
        i = int(np.argmax(np.diag(R)))
        j, k = (i + 1) % 3, (i + 2) % 3
        s = 2.0 * np.sqrt(1.0 + R[i, i] - R[j, j] - R[k, k])
        q = [0.0, 0.0, 0.0, 0.0]
        q[0] = (R[k, j] - R[j, k]) / s
        q[1 + i] = 0.25 * s
        q[1 + j] = (R[j, i] + R[i, j]) / s
        q[1 + k] = (R[k, i] + R[i, k]) / s
    q = np.asarray(q, dtype=np.float64)
    return q / np.linalg.norm(q) * (1.0 if q[0] >= 0 else -1.0)


def intrinsics(c: dict) -> np.ndarray:
    """Pinhole K of a camera entry (square pixels, principal point at the image centre)."""
    w, h = int(c["width"]), int(c["height"])
    f = float(c["focal_length"]) / float(c["horizontal_aperture"]) * w
    return np.array([[f, 0.0, w / 2.0], [0.0, f, h / 2.0], [0.0, 0.0, 1.0]])


def episode_cameras(spec_raw: dict, robot: str, prefixes) -> list[dict]:
    """The observation cameras of an episode: the scene's fixed views (three + any extras) + the robot's own."""
    common = load_common()
    cfg = common["cameras"]
    d = dict(cfg["defaults"])
    views = {c["name"]: c for c in (spec_raw.get("cameras") or [])}
    want = list(cfg.get("fixed_views", FIXED_VIEWS))
    if not set(want) <= set(views):
        raise SpecError(f"{spec_raw.get('id')}: cameras must include {want} (got {sorted(views)})")
    names = want + [n for n in views if n not in want]          # extra scene views after the three
    own = {rc["name"] for r in common["robots"].values() for rc in r.get("cameras") or []}
    if own & set(names):
        raise SpecError(f"{spec_raw.get('id')}: camera names {sorted(own & set(names))} belong to robots")
    out = []
    for name in names:
        c = {**d, **views[name]}
        out.append({"name": name, "kind": "fixed", "eye": [float(v) for v in c["eye"]],
                    "target": [float(v) for v in c["target"]], "width": int(c["width"]),
                    "height": int(c["height"]), "focal_length": float(c["focal_length"]),
                    "horizontal_aperture": float(c["horizontal_aperture"])})
        if c.get("note"):
            out[-1]["note"] = str(c["note"])
    for rc in common["robots"][robot].get("cameras") or []:
        c = {**d, **rc}
        R = look_rotation(c["pos"], c["target"], c["up"])
        for pre in prefixes:
            out.append({"name": c["name"], "kind": "mounted",
                        "mount": f"{pre}/{c['link']}", "offset_pos": [float(v) for v in c["pos"]],
                        "offset_quat_ros": quat_from_matrix(R).round(9).tolist(), "width": int(c["width"]),
                        "height": int(c["height"]), "focal_length": float(c["focal_length"]),
                        "horizontal_aperture": float(c["horizontal_aperture"])})
    return out
