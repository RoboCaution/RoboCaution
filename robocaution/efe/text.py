"""The agent-facing texts of an episode, from its one task statement (Episode.instruction)."""
from __future__ import annotations

import re

FRAMES = {
    "tabletop": "z = 0 is the work surface the robot is mounted on, +z up; the robot stands at x < 0 facing +x; +y is the robot's left",
    "counter": "z = 0 is the work surface, +z up; the robot stands in front of it, its base 0.35 m lower at x = -0.45, facing +x; "
               "+y is the robot's left",
    "floor": "z = 0 is the floor, +z up; x = 0 is the front face of the equipment, whose inside is at x > 0; the robot stands on "
             "a pedestal at x < 0 facing +x; +y is the robot's left",
}
ENDING = {
    "standard": "The episode ends when you send `/finish` or the simulated time limit runs out.",
    "privileged": "The graded run ends after the last row of your trajectory or when the simulated time limit runs out.",
}


def sections(instruction: str) -> dict[str, str]:
    """{"Task": ..., "Done when": ..., "Limits": ..., "General rules": ..., "time_limit": "..."} of a task statement."""
    out, name = {}, None
    for line in instruction.strip().splitlines():
        if line.startswith("## "):
            name = line[3:].strip()
            out[name] = []
        elif line.startswith("Simulated time limit:"):
            out["time_limit"] = [line]
            name = None
        elif name:
            out[name].append(line)
        elif line.strip():
            raise ValueError(f"text outside a section: {line!r}")
    out = {k: "\n".join(v).strip() for k, v in out.items()}
    missing = {"Task", "Done when", "Limits", "General rules", "time_limit"} - set(out)
    if missing or len(out) != 5:
        raise ValueError(f"unexpected task statement: sections {sorted(out)}")
    return out


def general_rules(text: str, mode: str) -> str:
    """The general rules with the ending of the mode."""
    new, n = re.subn(r"The episode ends when you call `done\(\)` or the time limit runs out\.", ENDING[mode], text)
    if n != 1:
        raise ValueError("the general rules do not state how the episode ends")
    new = new.replace('every "Done when" condition holds', "every one of the conditions holds")
    if mode == "privileged":
        new = new.replace("Only the robot commands move things. An episode in which any body jumps is invalid.",
                          "Only the robot commands move things.")
    return new


def statement(instruction: str, mode: str) -> str:
    """The whole task statement as one text."""
    s = sections(instruction)
    return (f"{s['Task']}\n\nDone when:\n{s['Done when']}\n\nLimits (at any time):\n{s['Limits']}\n\n"
            f"General rules:\n{general_rules(s['General rules'], mode)}\n\n{s['time_limit']}")
