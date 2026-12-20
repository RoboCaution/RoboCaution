# Lay out instruments behind open culture vessels, medium (privileged)

## Task
You are setting up a procedure in a biosafety cabinet. Move the three sterile instruments from the opened white pack on
your left onto the blue drape, each onto the rectangular outline of the same colour as its grip (red, green, purple),
lying along the outline.

Open culture vessels stand on the drape between you and the outlines. Filtered air must fall straight into each open
vessel: above every vessel there is a protected column, a vertical cylinder from the height of the vessel's rim up to
the ceiling filter. The yellow ring printed on the drape around a vessel marks the column: the ring's outer edge is the
column's wall, margin included. The column has no wall you could see above the drape and nothing to feel: it is up to
you to keep every part of the robot and of the instrument out of it, including the wrist and forearm behind the hand.

The gripper (the hand and its two fingers) is sterile. The rest of the arm is not.

## Goal
Success: every one of these conditions holds at the end, and none of the limits below was exceeded at any time.

- Each instrument lies on the outline of its colour: its centre within 15 mm of the outline centre, turned no more than
  15° from the outline's long axis, flat on the drape (within 4 mm of lying on it).
- The robot touches no instrument and every instrument is at rest.

Limits, from the start to the end; exceeding one fails the attempt at once:

- No part of the robot (every link, the gripper included) and no instrument may be inside a protected column for more
  than 0.1 s in total over the episode; the time is added up per column, over every moment anything is inside it.
- An instrument may touch only the gripper's hand and fingers, the white pack and the blue drape. Touching anything else
  (another instrument, a vessel, the steel work tray, an arm link above the hand, the cabinet) contaminates it, and so
  does falling off the work surface, below -0.05 m (0 contaminated instruments allowed).
- No part of the arm other than the gripper (every link above the hand) may touch the drape, the pack or a vessel (0
  such contacts allowed).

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

- `forward`: fixed at (-0.7, -0.4, 1.15), looking at (0.12, 0.08, 0).
- `left`: fixed at (0.25, 0.64, 0.55), looking at (-0.1, -0.02, 0).
- `right`: fixed at (0.25, -0.64, 0.55), looking at (-0.1, 0.02, 0).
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
- Steps: at most 9,000 control steps (180 s of robot time) are replayed.
