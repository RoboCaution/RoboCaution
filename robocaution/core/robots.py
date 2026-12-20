"""Robot table, read from specs/_common.yaml."""
from __future__ import annotations

from dataclasses import dataclass

from .spec import SpecError, load_common


@dataclass(frozen=True)
class EEDims:
    D_ee: float     # circumscribed diameter of end effector + last wrist link, normal to approach
    W_ee: float     # palm width along the gripper opening direction
    T_ee: float     # palm thickness
    t_f: float      # single fingertip thickness
    g_max: float    # max opening


@dataclass(frozen=True)
class RobotInfo:
    name: str
    kind: str
    reach: float
    ee: EEDims
    hand_links: tuple[str, ...]
    finger_links: tuple[str, ...]

    @property
    def prefixes(self) -> tuple[str, ...]:
        """Body-name prefixes used in logs and contact-sensor partner lists."""
        return ("robot",)

    def link_refs(self, which: str) -> list[str]:
        """Fully qualified link names, e.g. ``robot/panda_leftfinger``."""
        links = {"hand": self.hand_links, "fingers": self.finger_links,
                 "gripper": self.hand_links + self.finger_links}[which]
        return [f"{p}/{ln}" for p in self.prefixes for ln in links]


def get_robot(name: str) -> RobotInfo:
    table = load_common()["robots"]
    if name not in table:
        raise SpecError(f"unknown robot {name!r}; known: {sorted(table)}")
    r = table[name]
    ee = r["ee"]
    return RobotInfo(
        name=name, kind=r["kind"], reach=float(r["reach"]),
        ee=EEDims(D_ee=ee["D_ee"], W_ee=ee["W_ee"], T_ee=ee["T_ee"], t_f=ee["t_f"], g_max=ee["g_max"]),
        hand_links=tuple(r["links"]["hand"]), finger_links=tuple(r["links"]["fingers"]),
    )
