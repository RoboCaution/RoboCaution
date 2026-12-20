# Bag groceries without crushing the fragile ones, easy (standard)

| | |
|---|---|
| Task ID | `robocaution-load-grocery-bag-easy-i00-standard` |
| Benchmark | [RoboCaution](https://github.com/Yuan-Honoka-Guo/RoboCaution) (Guo, 2026), upstream `Yuan-Honoka-Guo/RoboCaution@main` |
| Robot | Franka Emika Panda arm with its parallel gripper, driven by differential inverse kinematics |
| Mode | standard |
| Instance | `load.grocery_bag.easy`, seed 9001 |
| Time limit | 30 min |
| Reference solution | Included |

## Task
You are bagging groceries at a supermarket checkout. Put the four items on the counter into the open brown paper bag in
the rack: two silver cans with a red band (about 0.42 kg each), a tan egg box (about 0.38 kg) and a brown loaf of bread
(about 0.25 kg). The cans are heavy, the egg box and the bread are fragile: pack the heavy items below the fragile ones
or beside them.

## Success criteria
Every condition holds at the end:

- Every item is inside the bag: its centre of mass inside the bag's cavity and no part of it more than 30 mm above the
  rim.
- No item is over its carrying limit or has a heavy item on it, the robot touches none of the items, and every item has
  been at rest for 2 s.

No limit is exceeded at any time:

- Crush limits. The load pressing down on an item from the items resting on it (their weight, and any push passed down
  through them), held for more than 0.3 s, must not exceed 100 % of its carrying limit: bread 2 N (nothing here may rest
  on it), egg box 5 N (the bread may rest on it). This holds everywhere.
- Heavy items never rest on fragile ones. A can (about 4.1 N) must not rest on the egg box or the bread, not even
  partly: it may not press down on either of them with more than 0.5 N for more than 0.3 s. This holds everywhere.
- The egg box and the bread must not strike anything (another item, the bag, the counter, the robot) faster than 0.3
  m/s.
- The egg box and the bread must not be squeezed with more than 10 N of grip force (the robot's grip-force reading while
  a finger touches one of them).
- Nothing may fall off the counter. Items whose centre gets more than 50 mm below the counter top: at most 0.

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
