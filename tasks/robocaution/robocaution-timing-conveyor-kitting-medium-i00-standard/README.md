# Pick jars from a moving line into moving trays, medium (standard)

| | |
|---|---|
| Task ID | `robocaution-timing-conveyor-kitting-medium-i00-standard` |
| Benchmark | [RoboCaution](https://github.com/Yuan-Honoka-Guo/RoboCaution) (Guo, 2026), upstream `Yuan-Honoka-Guo/RoboCaution@main` |
| Robot | Franka Emika Panda arm with its parallel gripper, driven by differential inverse kinematics |
| Mode | standard |
| Instance | `timing.conveyor_kitting.medium`, seed 9001 |
| Time limit | 30 min |
| Reference solution | Included |

## Task
You are kitting gift sets on a packing line. Glass jars with coloured lids ride past you on the far conveyor, each on
its own carrier, moving from your left to your right. Gift trays ride past on the near conveyor in the opposite
direction. Each tray pocket has a coloured ring: put into every pocket a jar whose lid has the ring's colour, standing
upright.

Both conveyors run at constant speed and do not stop for you: the far one at about 0.05 m/s, the near one at about 0.03
m/s (each within 5 % of that). There are more jars than pockets. Jars you do not need stay on the line and must not be
disturbed.

## Success criteria
Every condition holds at the end:

- Every pocket of every tray holds a jar with a lid of the pocket's colour, standing in it: its base on the pocket floor
  (within 3 mm), its axis within 6 mm of the pocket's centre, tilted no more than 10°, and at rest relative to its tray.
  A tray that has left the cell still counts.
- The robot touches nothing: no jar, carrier, tray or conveyor.

No limit is exceeded at any time:

- A jar that you have not yet gripped (held between both fingers) must not be pushed: it may not move more than 10 mm on
  its carrier.
- A jar that you have not yet gripped may not tilt more than 15°.
- A jar cracks if a finger or the hand presses on it with more than 30 N.
- A jar cracks if it strikes anything faster than 0.4 m/s, measured relative to the body it strikes.
- Jars that fall off the conveyors: at most 0. A jar that is not in your gripper and whose lowest point is more than 20
  mm below the top of the conveyor belts has fallen.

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
