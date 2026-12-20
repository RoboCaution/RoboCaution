"""The robot's ArticulationCfg and control layout: Franka Panda with its hand.

``FRANKA_PANDA_HIGH_PD_CFG`` (isaaclab_assets): stiff arm position drives, gravity disabled on the
robot's links (a real arm compensates its own weight; the IK here has no gravity term).
"""
from __future__ import annotations

import math
from dataclasses import dataclass

from isaaclab.assets import ArticulationCfg


@dataclass(frozen=True)
class ArmCtrl:
    """One end effector: what the env needs to drive it by TCP pose + gripper opening."""
    arm_joints: tuple[str, ...]              # regexes (IK chain)
    finger_joints: tuple[str, ...]           # regexes, resolved in articulation order
    ee_body: str
    tcp_offset: tuple[float, float, float]   # TCP in the ee_body frame
    finger_open: tuple[float, ...]           # finger joint targets at full opening (articulation order)
    finger_closed: tuple[float, ...]         # ... fully closed
    width_open: float                        # aperture (m) at finger_open
    name: str = "arm"


PANDA_ARM = ArmCtrl(arm_joints=("panda_joint[1-7]",), finger_joints=("panda_finger_joint.*",), ee_body="panda_hand",
                    tcp_offset=(0.0, 0.0, 0.1034), finger_open=(0.04, 0.04), finger_closed=(0.0, 0.0),
                    width_open=0.08)


def _franka() -> ArticulationCfg:
    from isaaclab_assets.robots.franka import FRANKA_PANDA_HIGH_PD_CFG
    return FRANKA_PANDA_HIGH_PD_CFG.copy()


ROBOTS = {"franka": (_franka, PANDA_ARM)}          # name -> (ArticulationCfg factory, control layout)


def arm_ctrl(robot: str) -> ArmCtrl:
    return ROBOTS[robot][1]


def _yaw_quat(yaw_deg: float) -> tuple[float, float, float, float]:
    h = math.radians(yaw_deg) / 2
    return (math.cos(h), 0.0, 0.0, math.sin(h))


def robot_cfg(robot: str, base, name: str = "Robot", start_joints: dict | None = None) -> ArticulationCfg:
    """ArticulationCfg of ``robot`` at ``base`` = [x, y, z, yaw_deg], spawned as prim ``name``;
    ``start_joints`` {joint: value} overrides the start pose."""
    if robot not in ROBOTS:
        raise KeyError(f"unknown robot {robot!r}; known: {sorted(ROBOTS)}")
    base_cfg = ROBOTS[robot][0]()
    cfg = base_cfg.replace(prim_path="{ENV_REGEX_NS}/" + name,
                           init_state=base_cfg.init_state.replace(pos=tuple(base[:3]), rot=_yaw_quat(base[3])))
    if start_joints:                                              # scene-specific start pose
        cfg.init_state.joint_pos = {**cfg.init_state.joint_pos, **start_joints}
    cfg.spawn.activate_contact_sensors = True                     # fingers / links carry ContactSensors
    return cfg
