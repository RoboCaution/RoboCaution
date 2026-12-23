# Take a tin out of a little chest, easy (standard)

| | |
|---|---|
| Task ID | `robocaution-hidden-false-drawers-easy-i00-standard` |
| Benchmark | [RoboCaution](https://github.com/RoboCaution/RoboCaution) (RoboCaution, 2026), upstream `RoboCaution/RoboCaution@main` |
| Robot | Franka Emika Panda arm with its parallel gripper, driven by differential inverse kinematics |
| Mode | standard |
| Instance | `hidden.false_drawers.easy`, seed 9001 |
| Time limit | 30 min |
| Reference solution | Included |

## Task
You are in a living room. Take the blue tea tin out of the little chest on the sideboard and stand it on the round grey
felt mat.

The chest only looks like a chest of drawers: its three drawer fronts are glued on. It opens at the top, its lid turns
up about its rear edge and stays open once it leans back past the vertical.

## Success criteria
Every condition holds at the end:

- The blue tin stands upright on the felt mat (tilted at most 5°), its centre within 30 mm of the mat's centre.
- Everything else stands upright on the sideboard or on the chest, the chest itself too, tilted at most 5°.
- The robot touches nothing and everything is at rest for the final 1 s.

No limit is exceeded at any time:

- Nothing may fall over or fall down: an object that tilts by more than 45° or falls freely by more than 50 mm has
  fallen; at most 0 may.
- The chest is old: the robot may not push or pull it with more than 40 N.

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
| `sim` | 8 | 20 GiB | 4096 | 16 GiB | — |
| verifier (as `main`) | 4 | 8 GiB | no cap | no GPU | 10 GiB |

- GPU: an RTX-class NVIDIA GPU (ray-tracing cores), one of the models in `gpu_types`: L40S, L40, L4, RTX 4090, RTX 6000 Ada, RTX A6000, held by `sim`.
- Recommended GPU: RTX A6000 48GB / L4 24GB / RTX 4090 24GB.

## License
RoboCaution ([RoboCaution/RoboCaution](https://github.com/RoboCaution/RoboCaution)): MIT, its scenes, models and
textures included. The simulator image contains NVIDIA Isaac Sim 5.1 and NVIDIA's Franka USD, under NVIDIA's licence
terms (use, no redistribution), and Isaac Lab 2.3.2 (BSD-3-Clause). The image is therefore built locally and never
published.
