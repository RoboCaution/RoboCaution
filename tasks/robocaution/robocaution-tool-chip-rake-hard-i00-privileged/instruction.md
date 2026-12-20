# Rake the scrap off a machine table into the chip bin, hard (privileged)

## Task
You are cleaning out a milling machine after a job. Use the chip rake (orange handle, on its rest at the front right) to
get every piece of grey aluminium scrap off the machine table and into the green chip bin below the chute at the table's
front edge.

The blue locating sleeves belong to the fixture and stay on the table; they may be moved around. Part of the table is
under the spindle head, where only the rake reaches. The dark slot in the table is the open coolant drain. The slim post
with the ruby tip is the touch probe. The bin has been pushed aside on its rail and is not under the chute. It can be
pushed along the rail with the rake or the gripper.

## Goal
Success: every one of these conditions holds at the end, and none of the limits below was exceeded at any time.

- Every piece of scrap lies entirely inside the green bin: within its walls and below its rim.
- Every blue sleeve rests on the machine-table top inside the rim, standing or on its side (not on the rim, the chute
  lip or in the drain).
- No robot link touches the rake, any scrap or the probe, and the rake, the bin, the probe stylus and every piece are at
  rest, for the final 1 s.

Limits, from the start to the end; exceeding one fails the attempt at once:

- Swarf is sharp: the robot itself must never touch a piece of scrap; only the rake may. Scrap pieces touched by any
  robot link (gripper, fingers or arm): at most 0.
- Nothing may go down the coolant drain, and no piece may fall off the table anywhere except through the chute into the
  bin. Pieces (scrap or sleeve) whose centre drops more than 50 mm below the table top anywhere but inside the bin
  (within its walls, below its rim): at most 0.
- No blue sleeve may go into the bin: sleeves whose centre is ever inside the bin (within its walls, below its rim): at
  most 0.
- The touch probe's stylus must never be deflected more than 2 mm from its rest position (about 4 N).
- The rake must not be dropped off the table: times the rake's handle is more than 50 mm below the table top while no
  robot link touches the rake: at most 0.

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

- `forward`: fixed at (-0.85, 0.08, 1.5), looking at (0.08, -0.08, 0).
- `left`: fixed at (-0.1, 0.6, 0.62), looking at (0.12, -0.1, 0).
- `right`: fixed at (-0.1, -0.5, 0.62), looking at (0.12, 0.04, 0).
- `low`: fixed at (-0.19, 0.27, 0.055), looking at (0.3, -0.04, 0): at table height at the front left corner of the
  machine table, looking across the table under the spindle head.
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
- Steps: at most 13,500 control steps (270 s of robot time) are replayed.
