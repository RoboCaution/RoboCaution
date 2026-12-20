# Put a glass behind the plates of a dishwasher, medium (privileged)

## Task
You are loading a countertop dishwasher. Stand the blue drinking glass, which is on the small stand beside the machine,
upright on the green spot at the back of the machine.

White plates stand in the slots in front of the spot. Each plate sits in a clip-on foot with a coloured tab at the
front, and the slot it belongs to has a stripe of the same colour. Plates may be taken out and put down on the counter
while you work, but at the end every plate must be back in its own slot, upright, tab toward the open front. The tab is
low and in front of the plate's centre of mass, so a plate pinched by its tab tilts in the fingers. The machine's roof
and walls are fixed.

## Goal
Success: every one of these conditions holds at the end, and none of the limits below was exceeded at any time.

- The glass stands upright (either end down) on the green spot: within 15 mm of its centre, tilted no more than 10°.
- Every plate stands in its own slot: the centre of its foot within 8 mm of the centre of its slot's stripe, tilted no
  more than 10°, turned no more than 7°, tab toward the front.
- The robot touches no dish, and every dish is at rest.

Limits, from the start to the end; exceeding one fails the attempt at once:

- Nothing but the two fingers may push a plate: the hand body (the housing the fingers are mounted on), the arm and the
  glass must not press on any plate with more than 0.25 N. Exception: a plate held between both fingers may rest against
  the hand body, and may go on resting against it after the fingers open until that contact breaks (also if it starts
  within 1 s after the fingers let go). A single finger touching a plate does not make this exception. A plate may rest
  on or lean against the counter, the machine, the stand or another plate.
- No dish (glass or plate) may strike the counter, the machine, the stand or another dish faster than 0.15 m/s.
- No finger may press on a dish with more than 11 N (while a dish is held, this is the grip force each finger reports).
- No dish may fall off the counter: dishes that get more than 50 mm below the counter top, at most 0.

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

- `forward`: fixed at (-0.75, 0.05, 0.9), looking at (0.08, 0.02, 0.12).
- `left`: fixed at (-0.22, 0.4, 0.4), looking at (0.15, 0.17, 0.25).
- `right`: fixed at (-0.4, -0.25, 0.42), looking at (0.11, 0, 0.19).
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
- Steps: at most 15,000 control steps (300 s of robot time) are replayed.
