# Lift a loaded tray out of a furnace on a fork, medium (standard)

| | |
|---|---|
| Task ID | `robocaution-tool-fork-transfer-medium-i00-standard` |
| Benchmark | [RoboCaution](https://github.com/Yuan-Honoka-Guo/RoboCaution) (Guo, 2026), upstream `Yuan-Honoka-Guo/RoboCaution@main` |
| Robot | Franka Emika Panda arm with its parallel gripper, driven by differential inverse kinematics |
| Mode | standard |
| Instance | `tool.fork_transfer.medium`, seed 9001 |
| Time limit | 30 min |
| Reference solution | Included |

## Task
You are unloading a laboratory furnace. Use the two-tine fork (orange handle, on its rest at the front right) to lift
the ceramic tray with the three lidded crucibles off the rails inside the furnace, carry it out level, and set it on the
two rails of the cooling stand on your right. Then withdraw the fork and put it down.

The tray is hot: only the fork may touch it, and only its plate. The crucibles hold different amounts of powder, so the
tray's balance point is off-centre, to one side or the other by up to 44 mm, and it cannot be seen. A tray lifted with
its balance point outside the two tines tips over the outer tine. The fork fits between the furnace rails with 20 mm of
play to either side (between the tines' outer edges and the rails' inner faces).

Lifted by a few millimetres on a fork centred between the rails, the tray tips toward its heavy side, which the cameras
show; lowered again, it settles back. Once the tray is carried by the fork alone, the wrist torque about the fork's long
axis divided by the tray's weight gives the sideways distance of its balance point from the hand. While the tray still
rests on a rail, that torque depends on how the weight is shared between the rail and the tines and can point either
way, especially right after the first touch, which can be made by one tine only.

The fork can turn in your fingers under the tray's weight, and how much depends on the grip. Held across the handle's 36
mm width it can pitch by up to a few degrees, more when the fingers hold it near the top of the handle or when the tines
press on something; held across its 76 mm length it hardly turns. So between the first touch and the moment the tray
leaves its rails, the hand rises by a few millimetres in a firm grip and by well over 10 mm in one that slips.

## Success criteria
Every condition holds at the end:

- The tray rests on both rails of the cooling stand: its centre within 10 mm of the stand's centre (horizontally),
  tilted no more than 2°.
- The fork does not touch the tray.
- The robot touches neither the fork nor the tray, and both are at rest for the final 1 s.

No limit is exceeded at any time:

- The tray must never be tilted more than 8° from level: the powders spill.
- The tray must not strike anything faster than 0.1 m/s.
- The robot must never touch the tray or a crucible: robot contacts with them, at most 0.
- The fork and the tray must not press on the furnace's walls, roof, front frame, door or heating rods with more than 5
  N (the hearth and the rails may be touched).
- The tray must not be dropped (its centre may not go below 0.05 m above the bench), and the fork must not fall off the
  bench (below -0.05 m): drops, at most 0.
- The crucibles and their lids must not be knocked: the fork and the heating rods must not push on a crucible, a lid or
  a knob with more than 0.3 N (the fork may carry and push the tray's plate).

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
