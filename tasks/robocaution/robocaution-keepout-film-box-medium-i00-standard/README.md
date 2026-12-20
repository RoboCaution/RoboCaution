# Swap a cartridge through the port of a film-sealed carton, medium (standard)

| | |
|---|---|
| Task ID | `robocaution-keepout-film-box-medium-i00-standard` |
| Benchmark | [RoboCaution](https://github.com/Yuan-Honoka-Guo/RoboCaution) (Guo, 2026), upstream `Yuan-Honoka-Guo/RoboCaution@main` |
| Robot | Franka Emika Panda arm with its parallel gripper, driven by differential inverse kinematics |
| Mode | standard |
| Instance | `keepout.film_box.medium`, seed 9001 |
| Time limit | 30 min |
| Reference solution | Included |

## Task
You are replacing the reagent cartridge of an analyser. The cartridge sits in a holder on the floor of the open-topped
carton in front of you. A blue film is stretched over the carton; its only opening is the round port, and the dark blue
ring around the port is part of the film. Work through the port only.

Take the used red cartridge out of the holder and stand it in the empty red-ringed pocket of the dark tray beside the
carton. Then take the new green cartridge from the green-ringed pocket and stand it in the holder inside the carton.

## Success criteria
Every condition holds at the end:

- The green cartridge stands in the holder: its axis within 4 mm of the holder's axis, its base within 3 mm of the seat,
  tilted no more than 5°.
- The red cartridge stands in the red-ringed tray pocket: within 6 mm of the pocket axis, base within 5 mm of the pocket
  floor, tilted no more than 10°.
- The robot is out of the carton: no part of it is less than 50 mm above the film anywhere over the carton, and
  everything is at rest.

No limit is exceeded at any time:

- The film tears if anything pushes into it: no point of the robot or of a cartridge may lie in the film's plane more
  than 8 mm outside the edge of the port.
- The carton must not be moved more than 10 mm from where it started.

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
RoboCaution ([Yuan-Honoka-Guo/RoboCaution](https://github.com/Yuan-Honoka-Guo/RoboCaution)): MIT, its scenes, models and
textures included. The simulator image contains NVIDIA Isaac Sim 5.1 and NVIDIA's Franka USD, under NVIDIA's licence
terms (use, no redistribution), and Isaac Lab 2.3.2 (BSD-3-Clause). The image is therefore built locally and never
published.
