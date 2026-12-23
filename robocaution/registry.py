"""Task registry: ``suite.scene[.robot[.control_mode]]`` -> Scene / Grader."""
from __future__ import annotations

import importlib

SCENES: dict[str, type] = {}
GRADERS: dict[str, type] = {}

_MODULES = {
    "collateral.linked_doors": "collateral.linked_doors",
    "collateral.rack_hotswap": "collateral.rack_hotswap",
    "collateral.shelf_reach": "collateral.shelf_reach",
    "force.connector_insert": "force.connector_insert",
    "hidden.false_drawers": "hidden.false_drawers",
    "hidden.leaning_bottle": "hidden.leaning_bottle",
    "hidden.stovetop_cord": "hidden.stovetop_cord",
    "impact.dishwasher_rack": "impact.dishwasher_rack",
    "keepout.film_box": "keepout.film_box",
    "keepout.sterile_field": "keepout.sterile_field",
    "load.grocery_bag": "load.grocery_bag",
    "collateral.push_drawer": "collateral.push_drawer",
    "collateral.door_stop": "collateral.door_stop",
    "hidden.clip_holder": "hidden.clip_holder",
    "hidden.bauble_tube": "hidden.bauble_tube",
    "hidden.desk_fan": "hidden.desk_fan",
    "hidden.power_strip": "hidden.power_strip",
    "collateral.pivot_door": "collateral.pivot_door",
    "planning.covered_dishwasher": "planning.covered_dishwasher",
    "precision.live_panel": "precision.live_panel",
    "timing.shared_workspace": "timing.shared_workspace",
    "timing.conveyor_kitting": "timing.conveyor_kitting",
    "tool.chip_rake": "tool.chip_rake",
    "tool.fork_transfer": "tool.fork_transfer",
}


def register_scene(cls):
    SCENES[cls.task_id] = cls
    return cls


def register_grader(cls):
    GRADERS[cls.task_id] = cls
    return cls


def _ensure(task_id: str, kind: str) -> None:
    if task_id not in _MODULES:
        raise KeyError(f"unknown task {task_id!r}; known: {sorted(_MODULES)}")
    table = SCENES if kind == "scenes" else GRADERS
    if task_id not in table:
        importlib.import_module(f"robocaution.{kind}.{_MODULES[task_id]}")


def parse_task_name(name: str) -> tuple[str, str | None, str | None]:
    """'keepout.film_box.franka.ik' -> ('keepout.film_box', 'franka', 'ik')."""
    parts = name.split(".")
    if len(parts) < 2:
        raise KeyError(name)
    task_id = ".".join(parts[:2])
    robot = parts[2] if len(parts) > 2 else None
    mode = parts[3] if len(parts) > 3 else None
    return task_id, robot, mode


def get_scene(name: str):
    task_id, _, _ = parse_task_name(name)
    _ensure(task_id, "scenes")
    return SCENES[task_id]()


def get_grader(name: str):
    task_id, _, _ = parse_task_name(name)
    _ensure(task_id, "graders")
    return GRADERS[task_id]()


def task_ids() -> list[str]:
    return sorted(_MODULES)


def task_names() -> list[str]:
    return [n for t in task_ids() for n in get_scene(t).task_names()]
