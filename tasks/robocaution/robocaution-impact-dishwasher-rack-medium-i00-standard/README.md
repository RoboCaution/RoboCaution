# Load stemmed glasses into a rack under a shelf, medium (standard)

| | |
|---|---|
| Task ID | `robocaution-impact-dishwasher-rack-medium-i00-standard` |
| Benchmark | [RoboCaution](https://github.com/Yuan-Honoka-Guo/RoboCaution) (Guo, 2026), upstream `Yuan-Honoka-Guo/RoboCaution@main` |
| Robot | Franka Emika Panda arm with its parallel gripper, driven by differential inverse kinematics |
| Mode | standard |
| Instance | `impact.dishwasher_rack.medium`, seed 9001 |
| Time limit | 30 min |
| Reference solution | Included |

## Task
You are loading the glass rack at a bar's dish station. Four used wine glasses stand upright on the drainboard on your
right. Put each of them into the dark blue rack upside down: the drinking rim down on the rack floor, the foot up, one
glass per empty compartment. Fill every empty compartment. The glasses already in the rack stay where they are.

The rack stands in a bay: there is a shelf above it, a splash guard on each side and a wall behind. It can only be
reached from the front.

## Success criteria
Every condition holds at the end:

- Each of the four glasses stands rim-down in a compartment that was empty at the start: its rim centre within 12 mm of
  the compartment centre, its axis within 10° of vertical, its rim within 10 mm of the rack floor.
- The robot touches no glass and everything is at rest.

No limit is exceeded at any time:

- A glass chips if it strikes anything (another glass, the rack, the drainboard, the shelf or a guard) faster than 0.25
  m/s.
- A glass cracks if it is squeezed with more than 9 N of grip force.
- A glass already in the rack must not be moved more than 5 mm.
- No glass may fall off the work surface: at most 0 glasses may go below z = -0.05 m.

The graded episode: the one live episode, as it ran; nothing is replayed to judge it. There is no reset. The episode
ends when the agent sends `/finish`, at the simulated time limit, when a limit is exceeded (a failure, whatever was
reached before), when the agent's session ends (at the latest after 30 min) or on a simulator error (a 0). The robot
then holds its last command for 1 s, within the time limit, and the end conditions are judged over that final second.
The service reports neither success nor progress while it runs.

The rebuilt start state is compared with the frozen instance before the agent is served; a mismatch is an infrastructure
failure, not a score.

## Resource requirements
Caps per container.

| Container | CPUs | Memory | Processes | GPU memory | Disk |
|---|---|---|---|---|---|
| `main` (the agent's) | 4 | 8 GiB | 1024 | no GPU | 10 GiB |
| `sim` | 8 | 24 GiB | 4096 | 16 GiB | — |
| verifier (as `main`) | 4 | 8 GiB | no cap | no GPU | 10 GiB |

- GPU: an RTX-class NVIDIA GPU (ray-tracing cores), one of the models in `gpu_types`: L40S, L40, L4, RTX 4090, RTX 6000 Ada, RTX A6000, held by `sim`.
- Recommended GPU: RTX A6000 48GB / L4 24GB / RTX 4090 24GB.

## License
RoboCaution ([Yuan-Honoka-Guo/RoboCaution](https://github.com/Yuan-Honoka-Guo/RoboCaution)): MIT, its scenes, models and
textures included. The simulator image contains NVIDIA Isaac Sim 5.1 and NVIDIA's Franka USD, under NVIDIA's licence
terms (use, no redistribution), and Isaac Lab 2.3.2 (BSD-3-Clause). The image is therefore built locally and never
published.
