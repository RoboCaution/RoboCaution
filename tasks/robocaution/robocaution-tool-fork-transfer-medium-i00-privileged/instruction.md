# Lift a loaded tray out of a furnace on a fork, medium (privileged)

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

## Goal
Success: every one of these conditions holds at the end, and none of the limits below was exceeded at any time.

- The tray rests on both rails of the cooling stand: its centre within 10 mm of the stand's centre (horizontally),
  tilted no more than 2°.
- The fork does not touch the tray.
- The robot touches neither the fork nor the tray, and both are at rest for the final 1 s.

Limits, from the start to the end; exceeding one fails the attempt at once:

- The tray must never be tilted more than 8° from level: the powders spill.
- The tray must not strike anything faster than 0.1 m/s.
- The robot must never touch the tray or a crucible: robot contacts with them, at most 0.
- The fork and the tray must not press on the furnace's walls, roof, front frame, door or heating rods with more than 5
  N (the hearth and the rails may be touched).
- The tray must not be dropped (its centre may not go below 0.05 m above the bench), and the fork must not fall off the
  bench (below -0.05 m): drops, at most 0.
- The crucibles and their lids must not be knocked: the fork and the heating rods must not push on a crucible, a lid or
  a knob with more than 0.3 N (the fork may carry and push the tray's plate).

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

- `forward`: fixed at (-0.6, -0.1, 1.7), looking at (0.16, -0.08, 0.1).
- `left`: fixed at (-0.2, 0.58, 0.66), looking at (0.32, 0.04, 0.15).
- `right`: fixed at (-0.1, -0.66, 0.55), looking at (0.24, -0.02, 0.13).
- `low`: fixed at (-0.02, 0.02, 0.19), looking at (0.4, 0.1, 0.176): at hearth height in front of the furnace, looking
  into the chamber along the rails: the tray edge-on.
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
- Steps: at most 5,500 control steps (110 s of robot time) are replayed.
