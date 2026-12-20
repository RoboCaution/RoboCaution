# Mate a harness connector and set its lock tab, medium (standard)

| | |
|---|---|
| Task ID | `robocaution-force-connector-insert-medium-i00-standard` |
| Benchmark | [RoboCaution](https://github.com/Yuan-Honoka-Guo/RoboCaution) (Guo, 2026), upstream `Yuan-Honoka-Guo/RoboCaution@main` |
| Robot | Franka Emika Panda arm with its parallel gripper, driven by differential inverse kinematics |
| Mode | standard |
| Instance | `force.connector_insert.medium`, seed 9001 |
| Time limit | 30 min |
| Reference solution | Included |

## Task
You are plugging the harness into a control unit. Lift the black plug out of its grey nest and insert it straight down
into the white socket on the green circuit board until it is seated. Then push the red lock tab on top of the plug down
until it stays in.

The plug needs a push that grows to about 14 N as it goes in. It is seated once it is 6 mm deep, at the bottom of the
socket; a seated plug stays in when you let go. A plug that is tilted jams: at 2° of tilt the insertion force is already
doubled. The lock tab moves under about 5 N, but only when the plug is seated; on an unseated plug it is blocked.

Your wrist force reading shows how hard, and in which direction, you are pushing. A thin cable runs from the plug to a
clip on the fixture. Two blue capacitors stand next to the socket.

## Success criteria
Every condition holds at the end:

- The plug is seated: at least 6 mm deep in the socket, tilted no more than 2°.
- The lock tab is set: pushed in by at least 2.5 mm.
- The robot touches neither plug nor cable, and the plug stays seated and at rest.

No limit is exceeded at any time:

- The board cracks if it is pressed down more than 1 mm, which takes about 30 N.
- The socket's pins bend if the plug pushes sideways on the socket with more than 8 N for 0.3 s.
- Neither capacitor may be pushed with more than 3 N, by the gripper or the plug.
- The lock tab breaks if it is pushed with more than 15 N.
- The cable must not be pulled with more than 8 N.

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
