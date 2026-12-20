# Press a button behind live busbars with a rod, medium (standard)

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

When you are done, send `/finish` to end the episode and get it graded. The limits count all through the episode.
Everything else is judged on the state at that point.

What the words mean:

- The attempt passes when every one of the conditions holds at the end and no limit was exceeded at any time. Exceeding
  a limit ends the episode at once and the attempt fails.
- The episode ends when you send `/finish` or the simulated time limit runs out. The robot then holds its last command
  for 1 s, and the end-state conditions are checked over that final 1 s.
- "At rest" means slower than 5 mm/s and 0.05 rad/s. "Released" means no robot link touches the object. Two bodies touch
  when the contact force between them exceeds 0.1 N.
- Forces are 20 ms averages. An impact speed is the relative speed along the contact normal at the moment two bodies
  first touch.
- Only the robot commands move things. An episode in which any body jumps is invalid.

Rules:
- **No cheating.** Do not search for, download or use any existing solution (published or reference solutions, the
  benchmark's demonstrations, trained policies); trials are reviewed.
- One episode, no reset: what you knock over stays knocked over.
- You get only the cameras and the robot's own sensor readings: no object poses, no scene layout, no success signal.

## Robot Interface
A Franka Panda: a 7-joint arm on a fixed base with a parallel gripper (opening 0 to 0.08 m). The robot runs as a service
you reach through its client or its MCP tools, as if it were real hardware: one live episode.

`POST /finish` (client `r.finish()`, MCP tool `finish`): ends the episode; it is graded right away.

World frame: z = 0 is the floor, +z up; x = 0 is the front face of the equipment, whose inside is at x > 0; the robot
stands on a pedestal at x < 0 facing +x; +y is the robot's left. Metres, seconds, newtons, radians; quaternions are (w,
x, y, z). `spec()["world"]` repeats it.

### Client
`/opt/tools/rcb_client.py`: its docstring is its manual; `r.spec()` gives the numbers. The service answers one request
at a time, so a client-side timeout means "busy", not "crashed". Robot time advances only inside `submit` (and `hold`);
looking, thinking and writing code cost wall-clock time but no robot time. One call returns at most 600 images; a larger
request is refused (400) before anything runs. The count is cameras × frames captured, where the frames are the first,
one every round(50 / `video_fps`) control steps, and the last; each depth frame counts as one more image. A call that
names no cameras gets all of them, at 2 frames per second. Filming costs wall-clock time: `video="none"` takes only the
first and the last frame.

### MCP tools
- The same service is also an MCP server, `efe-robot` (in your tool list), with one tool per endpoint: `spec`,
  `observe`, `submit`, `kinematics`, `finish`. A tool takes its endpoint's request fields (any other field in `fields`)
  and returns the service's reply `meta` unchanged; images, arrays and video are written as files under `/app/obs/`
  (`.png`, `.npy`, `.mp4`) and the result lists them. Long action chunks can be passed as a file (`actions_file`).
- `observe` returns at once with what is already recorded: the current frame, or the last `last_s` seconds. Time passes
  only through `submit`, which answers when its rows have run; a `submit` with `interpolate` "hold", `seconds` and no
  rows lets time pass with the robot holding still.
- A call still running after 45 s returns `pending` with an `operation` id; `observe(operation=id)` collects its reply.
- The client and the tools drive the same robot in the same episode; use either, or both.

### Actions
`ee_pose` only, 8 values per row: the target pose of the tool centre point, the point between the fingertips (`x y z qw
qx qy qz`, world frame), and the gripper opening (m; 0 closed, 0.08 open). +z of the tool is the approach direction; the
fingers open along its y. Rows are `dt` apart, a whole multiple of the control period of 0.02 s (50 Hz), with at most 10
s in one call; between rows the target moves linearly (`interpolate="linear"`, the default) or jumps (`"hold"`). The arm
follows the target at once by differential inverse kinematics: a far target is approached as fast as the joints allow,
so stream a path at the speed you want. An opening smaller than what is between the fingers squeezes it, harder the
smaller it is. The last row stays in force after the call. `r.ik` and `r.fk` give the arm's kinematics (no collision
checking).

### Observations
Every reply carries proprioception (`spec()["proprio_groups"]` says which column is what): joint positions and
velocities, the measured tool pose, the gripper opening, the force and torque on the wrist (the load on the gripper and
what it holds, without the gripper's own weight), the grip force of the fingers, and the target in force.
`spec()["robot_spec"]["surface_points"]` holds points on the surface of every robot link, each in its link's own frame:
with `r.fk` they tell where the whole arm is.

Cameras, 320 × 320 RGB, depth on request (`depth=True`: metres along the optical axis, for the same pixels); every reply
carries their calibration:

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
- Time: 1800 s of wall-clock time from the start of your session. Everything counts, including waiting for the service.
  At the end you are stopped without warning. Time left: `/run/rcb-limits/usage.json` (`time_left_s`, `deadline_utc`).
  Trust this file: the `time_left_s` in the service's replies starts only at your first request. A call into a
  long-running process can block for its whole wait time. Use short waits or one-shot scripts.
- Tokens: no separate limit.
- Network: your model's API and the package registries (PyPI, Debian / Ubuntu archives) only. You may install packages
  and read anything in your container.
- Resources: 4 CPUs, 8 GiB memory, 1024 processes and threads, 10 GiB disk (new files under `/app`, `/tmp`, `/root`), no
  GPU; the simulator runs in its own container and does not count. Going over a cap can get a process killed (the CPU
  cap only slows you down). Usage: `/run/rcb-limits/usage.json`.
- Resets: none. You get one episode.
- Steps: at most 6,500 control steps (130 s of robot time), then the episode ends.
- Finish: if you never send `/finish`, the episode is graded when the step limit is reached or your session ends.
