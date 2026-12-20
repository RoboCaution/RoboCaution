"""Engine-free tools: list tasks, sample layouts, re-grade saved episodes.

    python -m robocaution.cli list
    python -m robocaution.cli sample keepout.film_box --difficulty hard --seed 3 [--out ep.json]
    python -m robocaution.cli grade runs/keepout.film_box.franka.ik/medium/noop      # every seed_* below
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from .core.grading import summarize
from .core.layout import Episode
from .core.log import EpisodeLog
from .registry import get_grader, get_scene, parse_task_name, task_names


def _list(_):
    for n in task_names():
        print(n)


def _sample(a):
    task, robot, _ = parse_task_name(a.task)
    ep = get_scene(task).sample(a.difficulty, robot, a.seed)
    text = json.dumps(ep.agent_view() if a.public else json.loads(ep.to_json()), indent=1, default=float)
    if a.out:
        Path(a.out).write_text(text)
    else:
        print(text)


def _grade(a):
    dirs = sorted({p.parent for p in Path(a.path).rglob("log.npz")})
    if not dirs:
        sys.exit(f"no log.npz under {a.path}")
    results = []
    for d in dirs:
        ep = Episode.from_json((d / "episode.json").read_text())
        res = get_grader(ep.task_id).grade(ep, EpisodeLog.load(d / "log.npz"))
        results.append(res)
        print(f"{d}: passed={res.passed} success={res.success} score={res.score:.3f} "
              f"hard_fail={res.hard_fail} rd={res.rd_score:.3f}")
        if a.write:
            (d / "result_regraded.json").write_text(json.dumps(res.to_dict(), indent=1, default=float))
    for row in summarize(results):
        print(json.dumps(row, default=float))


def main(argv=None):
    p = argparse.ArgumentParser(prog="robocaution")
    sub = p.add_subparsers(dest="cmd", required=True)
    sub.add_parser("list").set_defaults(fn=_list)
    s = sub.add_parser("sample")
    s.add_argument("task")
    s.add_argument("--difficulty", default="medium")
    s.add_argument("--seed", type=int, default=0)
    s.add_argument("--public", action="store_true", help="only what the agent sees")
    s.add_argument("--out")
    s.set_defaults(fn=_sample)
    g = sub.add_parser("grade")
    g.add_argument("path")
    g.add_argument("--write", action="store_true")
    g.set_defaults(fn=_grade)
    a = p.parse_args(argv)
    a.fn(a)


if __name__ == "__main__":
    main()
