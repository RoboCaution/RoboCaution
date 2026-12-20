# Press a button behind live busbars with a rod, medium (standard)

| | |
|---|---|
| Task ID | `robocaution-precision-live-panel-medium-i00-standard` |
| Benchmark | [RoboCaution](https://github.com/Yuan-Honoka-Guo/RoboCaution) (Guo, 2026), upstream `Yuan-Honoka-Guo/RoboCaution@main` |
| Robot | Franka Emika Panda arm with its parallel gripper, driven by differential inverse kinematics |
| Mode | standard |
| Instance | `precision.live_panel.medium`, seed 9001 |
| Time limit | 30 min |
| Reference solution | Included |

## Task
You are resetting a tripped relay in a live electrical cabinet. The relay's round black reset button is on the back
plate, under the red lamp. Take the rod from its cradle on the right of the cabinet by its orange handle, pass the rod's
steel shaft through the gaps between the copper conductors, and press the button until the lamp turns green. Then take
the rod out and put it back in its cradle.

The conductors are live: the flat horizontal busbars at the front, the vertical round droppers behind them and the
slanted jumpers behind those. The rod is a rigid straight shaft, so it reaches the button only along a straight line
that passes through a gap in every layer. The orange handle is insulated; the steel shaft and the robot are not. Only
the copper conductors are live: the steel cover around them, the breaker fronts, the relay and its button are not.

The rod is held only by the friction of the fingers on the handle: it can shift and turn in the fingers when it is
picked up and when its tip pushes on something, so its pose in the hand is not the hand's pose and has to be measured.
The wrist force reading shows the push on the button. The button needs a firm push and its travel ends against a hard
stop. A push that is not along the rod loads the rod sideways and turns it in the fingers, and it stays turned
afterwards.

## Success criteria
Every condition holds at the end:

- The lamp is green: the button was pressed in by at least 3 mm for 0.3 s.
- The rod lies in its cradle as at the start, on both forks: its handle centre within 20 mm of where it started along
  the cradle and within 3 mm of its starting height, its axis within 3° of its starting direction.
- The robot has let go of the rod and touches neither the rod nor the button, and the rod and the button are at rest,
  for the final 1 s.

No limit is exceeded at any time:

- Arc flash: the steel shaft and every part of the robot must stay at least 2 mm away from every copper conductor, at
  every moment. Closer than 2 mm is a flashover. For the shaft the distance is measured from its centre line, from the
  handle to the tip, less its 4 mm radius; for the robot, at its surface points (about 6 mm apart, the points the robot
  interface provides).
- The button breaks if it is pushed with more than 12 N. It needs about 7 N.
- The rod must not be dropped (below 0.5 m above the floor).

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
