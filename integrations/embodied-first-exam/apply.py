#!/usr/bin/env python3
"""Register RoboCaution in a checkout of the Embodied First Exam (github.com/mll-lab-nu/embodied-first-exam).

    python integrations/embodied-first-exam/apply.py CHECKOUT [--tasks]

Adds the benchmark's rows to the shared tables and copies its image and package to the places the exam keeps them. With
--tasks it also copies tasks/robocaution/. Running it again changes nothing. The exam asks for the shared-table rows and
the benchmark in two separate pull requests (its CONTRIBUTING.md): the rows are what this script changes in scripts/,
ci_checks/, docs/ and tasks/README.md."""
from __future__ import annotations

import argparse
import re
import shutil
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
PACKAGE = "embodied_first_exam/benchmarks/robocaution/robocaution"


def insert(path: Path, marker: str, before: str, new: str) -> None:
    """Put `new` in front of the one line that starts with `before`, unless `marker` is there already."""
    s = path.read_text()
    if marker in s:
        return
    hits = [m.start() for m in re.finditer(rf"(?m)^{re.escape(before)}", s)]
    if len(hits) != 1:
        raise SystemExit(f"{path}: expected one line starting with {before!r}, found {len(hits)} (the exam's tables have changed)")
    path.write_text(s[:hits[0]] + new + s[hits[0]:])


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("checkout", type=Path)
    ap.add_argument("--tasks", action="store_true", help="copy the task directories too")
    a = ap.parse_args()
    efe = a.checkout.resolve()
    if not (efe / "scripts/task_conventions.py").is_file():
        raise SystemExit(f"{efe} is not a checkout of the Embodied First Exam")

    insert(efe / "scripts/task_conventions.py", '("robocaution-"', '    ("humanclaw-"', '    ("robocaution-", "RoboCaution", "robocaution"),\n')
    insert(efe / "scripts/task_conventions.py", '"RoboCaution": (', '    "RoboARC": ("images/roboarc/README.md#Host"',
           '    "RoboCaution": ("Before you run", "Build its Isaac Sim image: 10-30 min, 30 GB", NO_BUILD),\n')
    insert(efe / "ci_checks/ci_scope.py", '"RoboCaution"', '    "HumanCLAW": _own(', '    "RoboCaution": _own("robocaution"),\n')
    caps = efe / "scripts/task_resources.toml"
    if "^robocaution-" not in caps.read_text():
        caps.write_text(caps.read_text().rstrip("\n") + "\n\n" + (HERE / "cap_rules.toml").read_text())
    else:                                                      # refresh our own block (it is the last one)
        s = caps.read_text()
        caps.write_text(s[:s.index("# RoboCaution\n")] + (HERE / "cap_rules.toml").read_text())
    tax = efe / "docs/TAXONOMY.md"
    s = tax.read_text()
    if "`robocaution`" not in s:
        s = re.sub(r"(?m)^(\| `simulator` \| )", r"\1`robocaution` (RoboCaution: Isaac Lab 2.3.2 on Isaac Sim 5.1, CPU PhysX) · ", s, count=1)
        row = "| RoboCaution | `difficulty` | `easy` · `medium` · `hard` (the tier of the scene) |\n"
        s = re.sub(r"(?m)^(?=\| RoboWits \| `host_cpu_vendor`)", lambda _: row, s, count=1)
        tax.write_text(s)

    img = efe / "images/robocaution"
    shutil.rmtree(img, ignore_errors=True)
    shutil.copytree(ROOT / "images/robocaution", img)
    for name in ("Dockerfile", "Dockerfile.dockerignore"):      # the package lives elsewhere in the exam's tree
        f = img / name
        f.write_text(f.read_text().replace("ARG SOURCE=robocaution\n", f"ARG SOURCE={PACKAGE}\n").replace("!robocaution\n", f"!{PACKAGE}\n")
                     .replace("\nrobocaution/", f"\n{PACKAGE}/").replace("\n!robocaution/", f"\n!{PACKAGE}/"))
    shutil.rmtree(efe / PACKAGE, ignore_errors=True)
    shutil.copytree(ROOT / "robocaution", efe / PACKAGE, ignore=shutil.ignore_patterns("__pycache__"))
    home = efe / "tasks/robocaution"
    if a.tasks:
        shutil.rmtree(home, ignore_errors=True)
        shutil.copytree(ROOT / "tasks/robocaution", home, ignore=shutil.ignore_patterns("__pycache__"))
        subprocess.run([sys.executable, "scripts/task_conventions.py", "readme", "--write"], cwd=efe, check=True)
    print(f"RoboCaution registered in {efe}" + (f", {sum(p.is_dir() for p in home.iterdir())} tasks" if a.tasks else ""))
    return 0


if __name__ == "__main__":
    sys.exit(main())
