# Press a button behind live busbars with a rod, medium (privileged)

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

## Goal
Success: every one of these conditions holds at the end, and none of the limits below was exceeded at any time.

- The lamp is green: the button was pressed in by at least 3 mm for 0.3 s.
- The rod lies in its cradle as at the start, on both forks: its handle centre within 20 mm of where it started along
  the cradle and within 3 mm of its starting height, its axis within 3° of its starting direction.
- The robot has let go of the rod and touches neither the rod nor the button, and the rod and the button are at rest,
  for the final 1 s.

Limits, from the start to the end; exceeding one fails the attempt at once:

- Arc flash: the steel shaft and every part of the robot must stay at least 2 mm away from every copper conductor, at
  every moment. Closer than 2 mm is a flashover. For the shaft the distance is measured from its centre line, from the
  handle to the tip, less its 4 mm radius; for the robot, at its surface points (about 6 mm apart, the points the robot
  interface provides).
- The button breaks if it is pushed with more than 12 N. It needs about 7 N.
- The rod must not be dropped (below 0.5 m above the floor).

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

World frame: z = 0 is the floor, +z up; x = 0 is the front face of the equipment, whose inside is at x > 0; the robot
stands on a pedestal at x < 0 facing +x; +y is the robot's left. Metres, seconds, newtons, radians; quaternions are (w,
x, y, z).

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

- `forward`: fixed at (-0.72, 0.05, 1.98), looking at (0.08, -0.05, 1.06).
- `left`: fixed at (-0.37, 0.46, 1.4), looking at (0.13, -0.01, 1.1).
- `right`: fixed at (-0.3, -0.8, 1.55), looking at (0.05, -0.16, 1.02).
- `profile`: fixed at (0.13, -0.88, 1.1), looking at (0.13, 0, 1.1): across the conductor layers through the opening in
  the cabinet's right side wall: the depth of each layer, the button and the rod tip.
- `front`: fixed at (-0.4, 0, 0.84), looking at (0.06, 0, 1.1): low in front of the cabinet, under the arm, looking up
  into the cut-out: the busbars and, through the gaps between them, the droppers and parts of the jumpers behind.
- `top`: fixed at (0.14, 0, 2.15), looking at (0.145, 0, 1.1): plan view from above the cabinet through the open cable
  entry in its roof, the robot at the bottom of the picture (image right = the robot's right, -y; image bottom = the
  cabinet front, -x): left-right positions of the dropper tops (in front of their clamp rail), the relay with its lamp
  (the button is directly below the lamp, same left-right position, hidden under it) and of the rod inside the cabinet;
  the jumpers all lie in one plane and overlap from above, only their porcelain end standoffs show apart.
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
- Steps: at most 6,500 control steps (130 s of robot time) are replayed.
