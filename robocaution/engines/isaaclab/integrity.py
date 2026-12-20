"""Runtime integrity lock for graded episodes.

While the solution's ``solve(env)`` runs in a graded episode, the solution may act on the world only
through the RDEnv API. Direct state writes (teleporting objects or the robot), external forces
on objects, PhysX-view setters and stepping / resetting the simulation outside ``env.step`` raise
``IntegrityError`` — unless the call comes through the engine itself (RDEnv methods, hooks driven
by the physics step, run.py).

Rule: walk the call stack outward from the protected call, skipping library frames (Isaac Lab /
Isaac Sim / torch / stdlib) and RoboCaution helper frames. If a trusted engine frame (env.py or
run.py) is reached first, the call is allowed; if any other code (the solution) is reached first,
it is blocked. So an engine helper called directly from the solution (e.g. hooks._teleport) is
blocked as well.

This is a deterrent, not a sandbox: Python code can always reach around it (e.g. by editing USD
prims directly). The offline grader additionally checks the log for teleports
(core/integrity.py).
"""
from __future__ import annotations

import contextlib
import os
import sys
from pathlib import Path

PKG = str(Path(__file__).resolve().parents[2])                   # .../robocaution
TRUSTED = {str(Path(__file__).resolve().parent / f) for f in ("env.py", "run.py")}
LIB_MARKERS = (os.sep + "site-packages" + os.sep, os.sep + "IsaacLab" + os.sep, os.sep + "isaacsim" + os.sep,
               os.sep + "omni" + os.sep, "<frozen", os.sep + "lib" + os.sep + "python3")

ASSET_METHODS = (
    # rigid objects / articulations (Isaac Lab 2.3)
    "write_root_state_to_sim", "write_root_link_state_to_sim", "write_root_com_state_to_sim",
    "write_root_pose_to_sim", "write_root_link_pose_to_sim", "write_root_com_pose_to_sim",
    "write_root_velocity_to_sim", "write_root_link_velocity_to_sim", "write_root_com_velocity_to_sim",
    "write_joint_state_to_sim", "write_joint_position_to_sim", "write_joint_velocity_to_sim",
    # rigid object collections (cables)
    "write_object_state_to_sim", "write_object_link_state_to_sim", "write_object_com_state_to_sim",
    "write_object_pose_to_sim", "write_object_link_pose_to_sim", "write_object_com_pose_to_sim",
    "write_object_velocity_to_sim", "write_object_link_velocity_to_sim", "write_object_com_velocity_to_sim",
    # forces applied to bodies, and resets
    "set_external_force_and_torque", "reset",
)
VIEW_METHODS = ("set_transforms", "set_velocities", "set_root_transforms", "set_root_velocities",
                "set_dof_positions", "set_dof_velocities", "set_dof_states", "set_kinematic_targets",
                "apply_forces", "apply_forces_and_torques_at_position")
SIM_METHODS = ("step", "reset")


class IntegrityError(RuntimeError):
    """The solution changed the simulation state outside the RDEnv API during a graded episode."""


def _engine_call(depth: int = 2) -> bool:
    f = sys._getframe(depth)
    while f is not None:
        fn = f.f_code.co_filename
        if fn in TRUSTED:
            return True
        if fn.startswith(PKG) or any(m in fn for m in LIB_MARKERS):
            f = f.f_back
            continue
        return False                       # solution code reached before any trusted engine frame
    return True


def _wrap(obj, name: str, label: str, patched: list, failed: list) -> None:
    fn = getattr(obj, name, None)
    if fn is None or not callable(fn):
        return

    def guarded(*a, **k):
        if not _engine_call():
            raise IntegrityError(f"{label}.{name}() is not allowed during a graded episode: act on the "
                                 "world only through the env API (move_ee, grip, step, ...).")
        return fn(*a, **k)

    try:
        setattr(obj, name, guarded)
        patched.append((obj, name, fn))
    except (AttributeError, TypeError):
        failed.append(f"{label}.{name}")


@contextlib.contextmanager
def locked(env):
    """Activate the lock around solve(env); restore everything afterwards."""
    patched, failed = [], []
    sc = env.b.scene
    assets = {f"robot[{k}]": sc[k] for k in env.b.robots.values()}
    assets.update({f"obj[{n}]": sc[k] for n, k in env.b.objects.items()})
    assets.update({f"chain[{n}]": sc[k] for n, k in env.b.chains.items()})
    for label, a in assets.items():
        for m in ASSET_METHODS:
            _wrap(a, m, label, patched, failed)
        view = getattr(a, "root_physx_view", None)
        if view is not None:
            for m in VIEW_METHODS:
                _wrap(view, m, label + ".root_physx_view", patched, failed)
    for m in SIM_METHODS:
        _wrap(env.sim, m, "sim", patched, failed)
    env.integrity_unlocked = failed           # methods that could not be wrapped (reported, not fatal)
    try:
        yield
    finally:
        for obj, name, fn in reversed(patched):
            try:
                delattr(obj, name)            # drop the instance attribute -> the class method again
            except (AttributeError, TypeError):
                setattr(obj, name, fn)
