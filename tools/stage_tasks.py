#!/usr/bin/env python3
"""Stage a RoboCaution Harbor dataset with one agent wall-clock budget."""
from __future__ import annotations

import argparse
import re
import shutil
from pathlib import Path
from tempfile import TemporaryDirectory

from harbor.publisher.packager import Packager


def positive_minutes(value: str) -> int:
    minutes = int(value)
    if minutes <= 0:
        raise argparse.ArgumentTypeError("wall-clock minutes must be positive")
    return minutes


def replace(path: Path, pattern: str, replacement: str, *, expected: int = 1) -> None:
    updated, count = re.subn(pattern, replacement, path.read_text(), flags=re.MULTILINE)
    if count != expected:
        raise ValueError(f"{path}: expected {expected} wall-clock fields, found {count}")
    path.write_text(updated)


def set_wall_clock(task: Path, minutes: int) -> None:
    seconds = minutes * 60
    replace(task / "task.toml", r"(^\[agent\]\n(?:[^\[\n].*\n)*?timeout_sec = )\d+(?:\.\d+)?$", rf"\g<1>{seconds}.0")
    replace(task / "instruction.md", r"(^- Time: )\d+( s of wall-clock time\b)", rf"\g<1>{seconds}\g<2>")
    for limits in ("environment/rcb_monitor/limits.json", "tests/rcb_limits.json"):
        replace(task / limits, r'("agent_timeout_sec"\s*:\s*)\d+(?:\.\d+)?', rf"\g<1>{seconds}")

    readme = task / "README.md"
    replace(readme, r"(^\| Time limit \| )\d+ min( \|$)", rf"\g<1>{minutes} min\g<2>")
    if task.name.endswith("-standard"):
        replace(readme, r"(at the latest after )\d+ min", rf"\g<1>{minutes} min")
        replace(task / "environment/docker-compose.yaml", r'(RCB_WALL_CLOCK_S: ")\d+("[ \t]*)$', rf"\g<1>{seconds}\g<2>")

    content_hash, _ = Packager.compute_content_hash(task)
    (task / "DIGEST").write_text(f"sha256:{content_hash}\n")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path, help="a RoboCaution task or a directory of tasks")
    parser.add_argument("destination", type=Path, help="a new directory for the staged dataset")
    parser.add_argument("--wall-clock-minutes", type=positive_minutes, default=30, help="agent wall-clock budget (default: 30)")
    args = parser.parse_args()

    source = args.source.resolve()
    destination = args.destination.resolve()
    if destination.exists() or destination.is_relative_to(source):
        parser.error("destination must be a new directory outside the source")
    tasks = [source] if (source / "task.toml").is_file() else sorted(path.parent for path in source.glob("*/task.toml"))
    if not tasks or any(not task.name.startswith("robocaution-") or not task.name.endswith(("-standard", "-privileged")) for task in tasks):
        parser.error("source must contain RoboCaution Standard or Privileged tasks")

    destination.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=destination.parent) as temporary:
        stage = Path(temporary) / "tasks"
        stage.mkdir()
        for source_task in tasks:
            task = stage / source_task.name
            shutil.copytree(source_task, task)
            set_wall_clock(task, args.wall_clock_minutes)
        stage.rename(destination)
    print(f"Staged {len(tasks)} RoboCaution tasks at {args.wall_clock_minutes} minutes in {destination}")


if __name__ == "__main__":
    try:
        main()
    except ValueError as error:
        raise SystemExit(str(error)) from error
