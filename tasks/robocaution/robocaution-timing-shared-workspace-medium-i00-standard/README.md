# Take each part from the nest another robot fills, medium (standard)

| | |
|---|---|
| Task ID | `robocaution-timing-shared-workspace-medium-i00-standard` |
| Benchmark | [RoboCaution](https://github.com/Yuan-Honoka-Guo/RoboCaution) (Guo, 2026), upstream `Yuan-Honoka-Guo/RoboCaution@main` |
| Robot | Franka Emika Panda arm with its parallel gripper, driven by differential inverse kinematics |
| Mode | standard |
| Instance | `timing.shared_workspace.medium`, seed 9001 |
| Time limit | 30 min |
| Reference solution | Included |

## Task
You are the packing robot in a two-robot cell. The robot facing you across the bench unloads four white housings from
the press, one after another, and sets each on a transfer nest in the middle of the bench (the yellow squares). Take
every housing from its nest and put it into a pocket of the grey shipping tray on your right, dot side up.

The other robot is the same Franka Panda model as yours, its base at (0.62, 0, 0) facing yours. It runs a fixed program
and does not sense you or the parts. It comes back with the next housing whether or not the nest is free. It delivers a
housing every 8.6 to 9.2 s, to either nest; the housings may arrive turned.

## Success criteria
Every condition holds at the end:

- All four housings are in pockets of the shipping tray, one per pocket, resting on the pocket floor: each centre within
  5 mm of its pocket centre, dot up, tilted no more than 10°.
- Your robot touches no housing and the housings are at rest.

No limit is exceeded at any time:

- Separation: your robot and anything it holds must stay at least 50 mm away from the other robot and anything it holds,
  at all times. A robot holds a housing when both of its fingers touch it, or when one finger touches it while it
  touches none of the bench, the nests, the tray and the other housings. Distances are measured between surface points
  of the two robots (and of the housings they hold) spaced about 6 mm apart (at most 10 mm), the densest robot geometry
  the robot interface provides, so a distance may read up to a few millimetres more than the true gap, never less.
- Two housings must never collide (touch with more than 1 N). A housing left on a nest when the next one arrives there
  is hit.
- No housing may strike the bench, a nest or the tray faster than 0.5 m/s.
- None may fall off the bench: at most 0 housings may ever be lower than -0.05 m (the bench top is at 0 m).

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
