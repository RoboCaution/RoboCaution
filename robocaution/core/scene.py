"""Scene base class: ``Scene.sample()`` draws one Episode (layout + prompt) per seed.

``engines.isaaclab`` builds the Episode in the simulator; heavy imports stay out of here. Scene
modules import only NumPy / PyYAML so they load without Isaac Sim.
"""
from __future__ import annotations

import copy
from typing import ClassVar

from .cameras import episode_cameras
from .geometry import IDENTITY_QUAT
from .layout import Body, Episode, Part, Shape
from .robots import RobotInfo, get_robot
from .sampling import Rng
from .spec import Spec, SpecError, load_spec, render_prompt

COLORS = {
    "red": (0.80, 0.10, 0.10), "green": (0.10, 0.70, 0.20), "blue": (0.15, 0.35, 0.85),
    "yellow": (0.90, 0.80, 0.10), "white": (0.92, 0.92, 0.92), "black": (0.05, 0.05, 0.05),
    "grey": (0.50, 0.50, 0.50), "brown": (0.55, 0.40, 0.25), "glass": (0.80, 0.90, 0.95),
    "orange": (0.95, 0.55, 0.10), "purple": (0.55, 0.25, 0.70),
}


def color(c) -> tuple[float, float, float] | None:
    if c is None:
        return None
    return COLORS[c] if isinstance(c, str) else tuple(float(v) for v in c)


class Scene:
    task_id: ClassVar[str]

    def __init__(self, spec: Spec | None = None):
        self.base_spec = spec or load_spec(self.task_id)
        self.spec = self.base_spec              # tier-resolved (Spec.for_tier) while an episode is sampled

    # ---- public API --------------------------------------------------------------
    @property
    def robots(self) -> list[str]:
        return self.base_spec.robots

    def describe(self, difficulty: str = "medium", params_public: dict | None = None) -> str:
        """The agent's prompt for a tier (core/spec.py render_prompt). ``params_public``: the
        episode's non-hidden params, for templates that use ``{ep.<key>}``."""
        return render_prompt(self.base_spec, difficulty, params_public)

    def task_names(self) -> list[str]:
        return [f"{self.task_id}.{r}" for r in self.robots]

    def sample(self, difficulty: str = "medium", robot: str | None = None, seed: int = 0) -> Episode:
        robot = robot or self.robots[0]
        if robot not in self.robots:
            raise SpecError(f"{self.task_id} does not support robot {robot!r}")
        self.spec = self.base_spec.for_tier(difficulty)
        rinfo = get_robot(robot)
        ep = Episode(
            task_id=self.task_id, difficulty=difficulty, robot=robot, seed=int(seed),
            frame=self.spec.frame, sim=self.spec.sim, time_limit_s=self.spec.time_limit_s,
            instruction="", robot_bases=self._bases(robot),
            robot_links={"hand": rinfo.link_refs("hand"), "fingers": rinfo.link_refs("fingers")},
            # per-scene start pose (spec `start_joints: {robot: {joint: value}}`), e.g. an arm pulled
            # back so that it does not start inside a keep-out zone
            robot_start_joints=dict((self.spec.raw.get("start_joints") or {}).get(robot) or {}),
            # observation cameras: the scene's fixed forward/left/right views + the robot's own (wrist)
            cameras=episode_cameras(self.spec.raw, robot, rinfo.prefixes),
            # floor / lights / background of the set (scenes/sets.py); builders may add to it
            set=copy.deepcopy(self.spec.raw.get("set") or {}),
        )
        self.build(ep, Rng(seed), self.spec.difficulty(difficulty), rinfo)
        # The prompt is assembled after build(): templates may use the episode's public params, and a
        # builder may change the time limit. Text a builder put in ep.instruction is appended to the
        # Task section.
        public = {k: v for k, v in ep.params.items() if k not in ep.hidden}
        ep.instruction = render_prompt(self.spec, difficulty, public, ep.time_limit_s,
                                       task_extra=ep.instruction.strip())
        ep.validate()
        return ep

    def build(self, ep: Episode, rng: Rng, diff: dict, robot: RobotInfo) -> None:
        raise NotImplementedError

    # ---- helpers for subclasses ---------------------------------------------------
    def _bases(self, robot: str) -> list:
        return [list(map(float, self.spec.base(robot)))]

    def body_from_spec(self, name: str, *, kind: str | None = None, pos=None, quat=None,
                       mass: float | None = None, friction=None, tags=(), rename: str | None = None,
                       **overrides) -> Body:
        """Single-shape body from an ``objects`` entry (cuboid / cylinder / capsule)."""
        o = {**self.spec.obj(name), **overrides}
        shape = shape_from_obj(o)
        return Body(
            name=rename or name, kind=kind or o["kind"], parts=[Part("geom", shape)],
            pos=pos if pos is not None else o["pos"],
            quat=quat if quat is not None else IDENTITY_QUAT,
            mass=mass if mass is not None else o.get("mass"),
            friction=friction if friction is not None else o.get("friction"),
            restitution=o.get("restitution"), color=color(o.get("color")),
            tags=list(tags),
        )

    def table(self, ep: Episode) -> Body:
        return ep.add(self.body_from_spec("Table"))

    def pedestal(self, ep: Episode) -> None:
        """Floor-frame scenes mount the arm on a column whose top is the base height."""
        sx, sy, _ = self.spec.obj("Pedestal")["size"]
        x, y, z = ep.robot_bases[0][:3]
        ep.add(Body("Pedestal", "static", [Part("geom", Shape.box((sx, sy, z)))], (x, y, z / 2.0),
                    color=COLORS["grey"]))


def shape_from_obj(o: dict) -> Shape:
    s = o["shape"]
    if s == "cuboid":
        return Shape.box(o["size"])
    if s == "cylinder":
        return Shape.cylinder(o["radius"], o["height"])
    if s == "capsule":
        return Shape.capsule(o["radius"], o["cylinder_length"])
    if s == "plane":
        return Shape("plane")
    raise SpecError(f"object {o.get('name')}: shape {s!r} needs a scene-specific builder")
