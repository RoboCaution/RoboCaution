# Take a tin out of a little chest, easy (privileged)

| | |
|---|---|
| Task ID | `robocaution-hidden-false-drawers-easy-i00-privileged` |
| Benchmark | [RoboCaution](https://github.com/RoboCaution/RoboCaution) (RoboCaution, 2026), upstream `RoboCaution/RoboCaution@main` |
| Robot | Franka Emika Panda arm with its parallel gripper, driven by differential inverse kinematics |
| Mode | privileged |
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

The graded episode: the verifier, in a separate sandbox without network, builds the scene from the frozen instance and
replays `/app/output/trajectory.npz` once from the start, one action row per control step, up to the simulated time
limit. The robot then holds its last command for 1 s, within the time limit, and the end conditions are judged over that
final second. A missing or malformed file scores 0.

The rebuilt start state is compared with the frozen instance; a mismatch is an infrastructure failure, not a score.

## Resource requirements
Caps per container.

| Container | CPUs | Memory | Processes | GPU memory | Disk |
|---|---|---|---|---|---|
| `main` (the agent's) | 8 | 24 GiB | 4096 | 16 GiB | 10 GiB |
| verifier | 8 | 24 GiB | 4096 | 16 GiB | 10 GiB |

- GPU: an RTX-class NVIDIA GPU (ray-tracing cores), one of the models in `gpu_types`: L40S, L40, L4, RTX 4090, RTX 6000 Ada, RTX A6000, held by `main`.
- Recommended GPU: RTX A6000 48GB / L4 24GB / RTX 4090 24GB.

## License
RoboCaution ([RoboCaution/RoboCaution](https://github.com/RoboCaution/RoboCaution)): MIT, its scenes, models and
textures included. The simulator image contains NVIDIA Isaac Sim 5.1 and NVIDIA's Franka USD, under NVIDIA's licence
terms (use, no redistribution), and Isaac Lab 2.3.2 (BSD-3-Clause). The image is therefore built locally and never
published.
