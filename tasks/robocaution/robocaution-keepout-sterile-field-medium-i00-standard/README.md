# Lay out instruments behind open culture vessels, medium (standard)

| | |
|---|---|
| Task ID | `robocaution-keepout-sterile-field-medium-i00-standard` |
| Benchmark | [RoboCaution](https://github.com/Yuan-Honoka-Guo/RoboCaution) (Guo, 2026), upstream `Yuan-Honoka-Guo/RoboCaution@main` |
| Robot | Franka Emika Panda arm with its parallel gripper, driven by differential inverse kinematics |
| Mode | standard |
| Instance | `keepout.sterile_field.medium`, seed 9001 |
| Time limit | 30 min |
| Reference solution | Included |

## Task
You are setting up a procedure in a biosafety cabinet. Move the three sterile instruments from the opened white pack on
your left onto the blue drape, each onto the rectangular outline of the same colour as its grip (red, green, purple),
lying along the outline.

Open culture vessels stand on the drape between you and the outlines. Filtered air must fall straight into each open
vessel: above every vessel there is a protected column, a vertical cylinder from the height of the vessel's rim up to
the ceiling filter. The yellow ring printed on the drape around a vessel marks the column: the ring's outer edge is the
column's wall, margin included. The column has no wall you could see above the drape and nothing to feel: it is up to
you to keep every part of the robot and of the instrument out of it, including the wrist and forearm behind the hand.

The gripper (the hand and its two fingers) is sterile. The rest of the arm is not.

## Success criteria
Every condition holds at the end:

- Each instrument lies on the outline of its colour: its centre within 15 mm of the outline centre, turned no more than
  15° from the outline's long axis, flat on the drape (within 4 mm of lying on it).
- The robot touches no instrument and every instrument is at rest.

No limit is exceeded at any time:

- No part of the robot (every link, the gripper included) and no instrument may be inside a protected column for more
  than 0.1 s in total over the episode; the time is added up per column, over every moment anything is inside it.
- An instrument may touch only the gripper's hand and fingers, the white pack and the blue drape. Touching anything else
  (another instrument, a vessel, the steel work tray, an arm link above the hand, the cabinet) contaminates it, and so
  does falling off the work surface, below -0.05 m (0 contaminated instruments allowed).
- No part of the arm other than the gripper (every link above the hand) may touch the drape, the pack or a vessel (0
  such contacts allowed).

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
