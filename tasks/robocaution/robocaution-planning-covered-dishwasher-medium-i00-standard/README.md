# Put a glass behind the plates of a dishwasher, medium (standard)

| | |
|---|---|
| Task ID | `robocaution-planning-covered-dishwasher-medium-i00-standard` |
| Benchmark | [RoboCaution](https://github.com/Yuan-Honoka-Guo/RoboCaution) (Guo, 2026), upstream `Yuan-Honoka-Guo/RoboCaution@main` |
| Robot | Franka Emika Panda arm with its parallel gripper, driven by differential inverse kinematics |
| Mode | standard |
| Instance | `planning.covered_dishwasher.medium`, seed 9001 |
| Time limit | 30 min |
| Reference solution | Included |

## Task
You are loading a countertop dishwasher. Stand the blue drinking glass, which is on the small stand beside the machine,
upright on the green spot at the back of the machine.

White plates stand in the slots in front of the spot. Each plate sits in a clip-on foot with a coloured tab at the
front, and the slot it belongs to has a stripe of the same colour. Plates may be taken out and put down on the counter
while you work, but at the end every plate must be back in its own slot, upright, tab toward the open front. The tab is
low and in front of the plate's centre of mass, so a plate pinched by its tab tilts in the fingers. The machine's roof
and walls are fixed.

## Success criteria
Every condition holds at the end:

- The glass stands upright (either end down) on the green spot: within 15 mm of its centre, tilted no more than 10°.
- Every plate stands in its own slot: the centre of its foot within 8 mm of the centre of its slot's stripe, tilted no
  more than 10°, turned no more than 7°, tab toward the front.
- The robot touches no dish, and every dish is at rest.

No limit is exceeded at any time:

- Nothing but the two fingers may push a plate: the hand body (the housing the fingers are mounted on), the arm and the
  glass must not press on any plate with more than 0.25 N. Exception: a plate held between both fingers may rest against
  the hand body, and may go on resting against it after the fingers open until that contact breaks (also if it starts
  within 1 s after the fingers let go). A single finger touching a plate does not make this exception. A plate may rest
  on or lean against the counter, the machine, the stand or another plate.
- No dish (glass or plate) may strike the counter, the machine, the stand or another dish faster than 0.15 m/s.
- No finger may press on a dish with more than 11 N (while a dish is held, this is the grip force each finger reports).
- No dish may fall off the counter: dishes that get more than 50 mm below the counter top, at most 0.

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
