# RoboCaution

Can a coding agent operate a robot **without breaking things**? RoboCaution is a set of manipulation tasks for a Franka
Panda in which finishing the job is only half of it: the film must not tear, the cord must not pull its plug, the eggs
must survive the groceries. An attempt passes when every end condition holds and no damage limit was exceeded at any
moment. Every condition and every limit is stated in the prompt, with the number the grader uses.

The tasks are [Harbor](https://github.com/harbor-framework/harbor) task directories in the format of the
[Embodied First Exam](https://github.com/mll-lab-nu/embodied-first-exam) (EFE): they run with `harbor run` on their own,
and as a benchmark inside an EFE checkout.

| | |
|---|---|
| Scenes | 24, each in three tiers: `easy`, `medium`, `hard` |
| Modes | `standard`: the robot is a live service (cameras, depth, its own sensing; one episode, no reset). `privileged`: the simulator is in the agent's container; it hands in one trajectory |
| Task directories | 144 in [tasks/robocaution/](tasks/robocaution/README.md), five frozen instances (seeds) each |
| Time | 30 minutes of wall clock per attempt |
| Simulator | Isaac Lab 2.3.2 on Isaac Sim 5.1, physics on the CPU (bit-exact replays), cameras on the GPU |

The scenes, what goes wrong in each, the interface and the grading are described in
[tasks/robocaution/README.md](tasks/robocaution/README.md); [docs/scenes/](docs/scenes/) has one design document per scene.

## Run a task

Needs Linux x86_64, Docker with Compose v2 and buildx, an RTX-class NVIDIA GPU (with ray-tracing cores), the
[NVIDIA Container Toolkit](https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/latest/install-guide.html)
and [uv](https://docs.astral.sh/uv/). Isaac Sim 5.1 does not run on NVIDIA drivers of the 590 series and newer.

```bash
# once per machine: the simulator image (10-30 min, 15 GB; about 30 GB free while it builds)
docker build -t ghcr.io/mll-lab-nu/efe-private:robocaution-$(cat images/robocaution/VERSION) -f images/robocaution/Dockerfile .

uv tool install harbor==0.23.0

# check the setup with a reference solution (no API key), then run an agent
harbor run -p tasks/robocaution/robocaution-load-grocery-bag-easy-i00-standard -a oracle
harbor run -p tasks/robocaution/robocaution-load-grocery-bag-hard-i00-standard -a claude-code -m anthropic/claude-opus-5-5
```

The agent gets 30 minutes by default. For a different budget, stage the task with `--wall-clock-minutes` using the
Python environment where Harbor is installed, then point `harbor run -p` at the staged directory. The staged copy
uses the same budget in the Harbor timeout, agent instructions, resource monitor, and Standard-mode simulator.

```bash
python tools/stage_tasks.py tasks/robocaution/robocaution-load-grocery-bag-easy-i00-standard /tmp/robocaution-90m --wall-clock-minutes 90
harbor run -p /tmp/robocaution-90m -a claude-code -m anthropic/claude-opus-5-5
```

The image contains NVIDIA Isaac Sim, which may be used but not redistributed, so it is built locally and never
published; building it accepts NVIDIA's licence ([BUILD_ONLY](images/robocaution/BUILD_ONLY)). Its name is the one EFE
gives such images; nothing is pulled from or pushed to that registry under it. The small public images the tasks also use
(the robot client, the service layer, the resource monitor) are EFE's, pinned by digest.

## Use it in the Embodied First Exam

```bash
git clone https://github.com/mll-lab-nu/embodied-first-exam.git
python integrations/embodied-first-exam/apply.py embodied-first-exam --tasks
cd embodied-first-exam
bash ci_checks/run_invariants.sh tasks/robocaution/*/
harbor run -d embodied-first-exam@all -p tasks/robocaution -a claude-code -m anthropic/claude-opus-5-5
```

`apply.py` adds RoboCaution's rows to EFE's shared tables (benchmarks, resource caps, taxonomy, CI scope) and copies the
image, the package and the tasks to their places. It needs Python 3.11 or newer. The task directories are the same bytes
in both repositories, so a result carries the same `DIGEST`.

## Repository

| Path | What |
|---|---|
| [robocaution/](robocaution/) | the Python package: `specs/` (every number of a scene), `scenes/` (sampling), `graders/`, `engines/isaaclab/`, and `efe/`, the Harbor side: the frozen episode, the robot service, the privileged environment, replay and grading |
| [tasks/robocaution/](tasks/robocaution/) | the generated task directories |
| [images/robocaution/](images/robocaution/) | the simulator image: Dockerfile, locked packages with hashes |
| [oracles/](oracles/) | the scripted solvers behind the reference solutions; they never enter an image |
| [integrations/embodied-first-exam/](integrations/embodied-first-exam/) | registration in EFE |
| [tools/build_tasks.py](tools/build_tasks.py) | writes the task directories |
| [tests/](tests/) | tests that need no simulator |

## Develop

```bash
uv venv -p 3.12 && uv pip install -e ".[dev]" && .venv/bin/python -m pytest -q -n 8
```

The task directories are generated; change the scene or the generator, never a task. With the image built, inside a
container of it (repository and an output folder mounted, one GPU):

```bash
python -m robocaution.efe.freeze OUT/instances                       # freeze the episodes (seeds 9001-9005)
python oracles/record.py --instances OUT/instances --out OUT/solutions   # record and verify the reference trajectories
                                                                     # (precision.live_panel needs --cameras)
```

and then on the host, with an EFE checkout registered by `apply.py`:

```bash
python tools/build_tasks.py --instances OUT/instances --solutions OUT/solutions --efe path/to/embodied-first-exam
```

A change to the package means a new `images/robocaution/VERSION`.

## License

[MIT](LICENSE). The simulator image contains software and a robot model under NVIDIA's own terms, and Isaac Lab
(BSD-3-Clause).
