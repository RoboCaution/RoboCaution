# Mate a harness connector and set its lock tab, medium (privileged)

## Task
You are plugging the harness into a control unit. Lift the black plug out of its grey nest and insert it straight down
into the white socket on the green circuit board until it is seated. Then push the red lock tab on top of the plug down
until it stays in.

The plug needs a push that grows to about 14 N as it goes in. It is seated once it is 6 mm deep, at the bottom of the
socket; a seated plug stays in when you let go. A plug that is tilted jams: at 2° of tilt the insertion force is already
doubled. The lock tab moves under about 5 N, but only when the plug is seated; on an unseated plug it is blocked.

Your wrist force reading shows how hard, and in which direction, you are pushing. A thin cable runs from the plug to a
clip on the fixture. Two blue capacitors stand next to the socket.

## Goal
Success: every one of these conditions holds at the end, and none of the limits below was exceeded at any time.

- The plug is seated: at least 6 mm deep in the socket, tilted no more than 2°.
- The lock tab is set: pushed in by at least 2.5 mm.
- The robot touches neither plug nor cable, and the plug stays seated and at rest.

Limits, from the start to the end; exceeding one fails the attempt at once:

- The board cracks if it is pressed down more than 1 mm, which takes about 30 N.
- The socket's pins bend if the plug pushes sideways on the socket with more than 8 N for 0.3 s.
- Neither capacitor may be pushed with more than 3 N, by the gripper or the plug.
- The lock tab breaks if it is pushed with more than 15 N.
- The cable must not be pulled with more than 8 N.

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
`trajectory.npz` holds `actions`, a float array of shape (T, 8), one row per control step of 0.02092 s (47.8 Hz): the
target pose of the tool centre point, the point between the fingertips (`x y z qw qx qy qz`, world frame), and the
gripper opening (m; 0 closed, 0.08 open). +z of the tool is the approach direction; the fingers open along its y. The
arm follows each target by differential inverse kinematics, as `env` does. You may write the file yourself; rows past
the simulated time limit are not run.

`python /opt/efe/check_trajectory.py /app/output/trajectory.npz` replays a file exactly as the verifier does and prints
the verdict. Use it on the file you hand in: going back to a checkpoint restores the scene very closely but not bit for
bit, so a trajectory recorded across checkpoints can end slightly differently when it is replayed from the start.

### Cameras
320 × 320 RGB with depth:

- `forward`: fixed at (-0.62, -0.42, 1.25), looking at (0.03, -0.04, 0.02).
- `left`: fixed at (0.08, 0.45, 0.3), looking at (0.09, 0.03, 0.04).
- `right`: fixed at (0.16, -0.5, 0.3), looking at (0.05, -0.06, 0.03).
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
- Steps: at most 4,302 control steps (90 s of robot time) are replayed.
