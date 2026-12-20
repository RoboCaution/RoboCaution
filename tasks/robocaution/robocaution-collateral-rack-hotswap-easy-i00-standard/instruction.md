# Hot-swap a server drive behind hanging cords, easy (standard)

## Task
You are servicing a storage server in a data-centre rack. A red fault light marks one of its four drive bays. Replace
that drive with the spare.

Pull the failed drive out by its grey pull-tab and lay it on the red mat of the service cart on your right. Take the
spare drive from the green mat and push it into the same bay until it is seated.

A yellow fibre patch cord hangs in front of the faulted bay, from the patch panel above the server to the cable manager
below it. It stays plugged in. The cord has a few centimetres of slack and can be pushed aside gently with the gripper
or with the drive; it lies across the edge of the bay and will catch on the drive.

## Goal
Success: every one of these conditions holds at the end, and none of the limits below was exceeded at any time.

- The spare drive is seated in the faulted bay: its front face within 2 mm of the server's front panel, within 2 mm of
  the bay centre sideways and 5 mm vertically.
- The failed drive lies on the red mat: its centre within 30 mm of the mat centre and within 10 mm of resting height.
- No drive is touched by the robot and everything is at rest.

Limits, from the start to the end; exceeding one fails the attempt at once:

- No cord may be unplugged: a plug pulled more than 8 mm out of its socket is out. That takes about 12 N of pull on the
  cord.
- No cord may be kinked: its bend radius must stay above 15 mm everywhere except in the last two links at each end.
- No other drive may be moved more than 3 mm in or out of its bay.
- No drive may be dropped below 0.5 m above the floor.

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
one every round(47.8 / `video_fps`) control steps, and the last; each depth frame counts as one more image. A call that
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
fingers open along its y. Rows are `dt` apart, a whole multiple of the control period of 0.02092 s (47.8 Hz), with at
most 10 s in one call; between rows the target moves linearly (`interpolate="linear"`, the default) or jumps (`"hold"`).
The arm follows the target at once by differential inverse kinematics: a far target is approached as fast as the joints
allow, so stream a path at the speed you want. An opening smaller than what is between the fingers squeezes it, harder
the smaller it is. The last row stays in force after the call. `r.ik` and `r.fk` give the arm's kinematics (no collision
checking).

### Observations
Every reply carries proprioception (`spec()["proprio_groups"]` says which column is what): joint positions and
velocities, the measured tool pose, the gripper opening, the force and torque on the wrist (the load on the gripper and
what it holds, without the gripper's own weight), the grip force of the fingers, and the target in force.
`spec()["robot_spec"]["surface_points"]` holds points on the surface of every robot link, each in its link's own frame:
with `r.fk` they tell where the whole arm is.

Cameras, 320 × 320 RGB, depth on request (`depth=True`: metres along the optical axis, for the same pixels); every reply
carries their calibration:

- `forward`: fixed at (-0.8, 0, 1.85), looking at (-0.1, -0.1, 0.98).
- `left`: fixed at (-0.28, 0.385, 1.12), looking at (-0.04, -0.06, 0.99).
- `right`: fixed at (-0.28, -0.385, 1.12), looking at (-0.04, 0.06, 0.99).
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
- Steps: at most 8,604 control steps (180 s of robot time), then the episode ends.
- Finish: if you never send `/finish`, the episode is graded when the step limit is reached or your session ends.
