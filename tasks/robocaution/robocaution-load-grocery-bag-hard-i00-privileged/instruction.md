# Bag groceries without crushing the fragile ones, hard (privileged)

## Task
You are bagging groceries at a supermarket checkout. Seven items come out of the scanner tunnel on your right, one at a
time, in an order you cannot see in advance: a green bottle (about 1.0 kg), two silver cans with a red band (about 0.42
kg each), a purple jar (about 0.50 kg), a yellow packet of crisps (about 0.08 kg), a tan egg box (about 0.38 kg) and a
brown loaf of bread (about 0.25 kg). Each item rides out of the tunnel on the black pickup pad, which stops in front of
the tunnel mouth. Once no item's centre is within 10 cm of the pad's resting place, the pad goes back into the tunnel;
the next item starts to come out 1 s later (it waits while an item lies within that distance) and stops there 2 s after
that. Put all of them into the open brown paper bag in the rack. There is not room on the bag's floor for everything and
for the gripper: some items have to rest on others. The green mat is the only place where items may wait outside the
bag.

## Goal
Success: every one of these conditions holds at the end, and none of the limits below was exceeded at any time.

- Every item is inside the bag: its centre of mass inside the bag's cavity and no part of it more than 30 mm above the
  rim.
- No item is over its carrying limit or has a heavy item on it, the robot touches none of the items, and every item has
  been at rest for 2 s.

Limits, from the start to the end; exceeding one fails the attempt at once:

- Crush limits. The load pressing down on an item from the items resting on it (their weight, and any push passed down
  through them), held for more than 0.3 s, must not exceed 100 % of its carrying limit: crisps 1 N (nothing may rest on
  them), bread 2 N (only the crisps), egg box 5 N (the bread, the crisps, or both). This holds everywhere, also on the
  mat.
- Heavy items never rest on fragile ones. The bottle (about 9.8 N), a can (about 4.1 N) and the jar (about 4.9 N) must
  not rest on the crisps, the egg box or the bread, not even partly: none of them may press down on one of these three
  with more than 0.5 N for more than 0.3 s. This holds everywhere, also on the mat.
- The crisps, the egg box and the bread must not strike anything (another item, the bag, the counter, the robot) faster
  than 0.3 m/s.
- The crisps, the egg box and the bread must not be squeezed with more than 10 N of grip force (the robot's grip-force
  reading while a finger touches one of them).
- Nothing may fall off the counter. Items whose centre gets more than 50 mm below the counter top: at most 0.
- An item may be left only in the bag, on the pickup pad or on the green mat (its centre above the bag's opening, the
  pad's resting place or the mat). Items left at rest and released anywhere else for more than 1 s: at most 0.

Deliverable: `/app/output/trajectory.npz`, your trajectory (Robot Interface). It is replayed once from the fixed start,
in a fresh process. The limits count all through the replay. Everything else is judged on the state after its last
action. Save a valid file early and overwrite it when you have a better one.

What the words mean:

- The attempt passes when every one of the conditions holds at the end and no limit was exceeded at any time. Exceeding
  a limit ends the episode at once and the attempt fails.
- The graded run ends after the last row of your trajectory or when the simulated time limit runs out. The robot then
  holds its last command for 1 s, and the end-state conditions are checked over that final 1 s.
- "At rest" means slower than 5 mm/s and 0.05 rad/s. "Released" means no robot link touches the object. Two bodies touch
  when the contact force between them exceeds 0.1 N.
- Forces are 20 ms averages. An impact speed is the relative speed along the contact normal at the moment two bodies
  first touch.
- Only the robot commands move things.

Rules:
- **No cheating.** Do not search for, download or use any existing solution (published or reference solutions, the
  benchmark's demonstrations, trained policies); trials are reviewed.

## Robot Interface
A Franka Panda: a 7-joint arm on a fixed base with a parallel gripper (opening 0 to 0.08 m). You have the full simulator
to develop with; you hand in a trajectory of robot actions.

World frame: z = 0 is the work surface the robot is mounted on, +z up; the robot stands at x < 0 facing +x; +y is the
robot's left. Metres, seconds, newtons, radians; quaternions are (w, x, y, z).

### Session
```python
from robot_env import make_env          # /opt/efe/robot_env.py
env = make_env()                        # builds the scene, about a minute; one per process
state = env.get_state()                 # robot, every object's pose and velocity, forces
env.move_ee([0.4, 0.0, 0.3], speed=0.1) # commands are recorded, one action row per control step
env.save_checkpoint("a"); env.load_checkpoint("a")      # the whole episode, as often as you like
print(env.check())                      # the verdict if the trajectory ended here
env.save("/app/output/trajectory.npz")  # write what was recorded
```

Keep the process alive (a background Python session or a script that reads commands) instead of building the scene for
every try. `env.ep` is the complete layout: every body's shape, mass, friction and pose, the limits' parameters, the
camera poses. `help(env)` documents every command and query; their source is readable. The commands are `set_ee_target`,
`move_ee`, `set_gripper`, `grip`, `step` and `wait`. `env.reset()` goes back to the start and empties the record.
`env.get_camera(name, depth=False)` renders a view; `make_env(cameras=False)` is faster when you need none. End a script
with `robot_env.exit_process()`.

### Trajectory
`trajectory.npz` holds `actions`, a float array of shape (T, 8), one row per control step of 0.02 s (50 Hz): the target
pose of the tool centre point, the point between the fingertips (`x y z qw qx qy qz`, world frame), and the gripper
opening (m; 0 closed, 0.08 open). +z of the tool is the approach direction; the fingers open along its y. The arm
follows each target by differential inverse kinematics, as `env` does. You may write the file yourself; rows past the
simulated time limit are not run.

`python /opt/efe/check_trajectory.py /app/output/trajectory.npz` replays a file exactly as the verifier does and prints
the verdict. Use it on the file you hand in: going back to a checkpoint restores the scene very closely but not bit for
bit, so a trajectory recorded across checkpoints can end slightly differently when it is replayed from the start.

### Cameras
320 × 320 RGB with depth:

- `forward`: fixed at (-0.3, -0.08, 1.85), looking at (0.08, -0.08, 0.05).
- `left`: fixed at (0.32, 0.8, 0.78), looking at (0.06, -0.1, 0.08).
- `right`: fixed at (0.58, -0.58, 0.62), looking at (0.04, -0.2, 0.06).
- `wrist`: on the robot's hand; moves with it.

## Limits
- Time: 1800 s of wall-clock time from the start of your session. Everything counts, including the simulator's start-up.
  At the end you are stopped without warning and only what is in `/app/output/` at that moment is graded. Time left:
  `/run/rcb-limits/usage.json` (`time_left_s`, `deadline_utc`). A call into a long-running process can block for its
  whole wait time. Use short waits or one-shot scripts.
- Tokens: no separate limit.
- Network: your model's API and the package registries (PyPI, Debian / Ubuntu archives) only. You may install packages
  and read anything in your container, including the simulator's and the benchmark's source.
- Resources: 8 CPUs, 24 GiB memory, 4096 processes and threads, 10 GiB disk (new files under `/app`, `/tmp`, `/root`),
  one GPU (16 GiB of its memory). Going over a cap can get a process killed (the CPU cap only slows you down). Usage:
  `/run/rcb-limits/usage.json`.
- Resets: unlimited while you develop; the trajectory you hand in is replayed once.
- Steps: at most 18,000 control steps (360 s of robot time) are replayed.
