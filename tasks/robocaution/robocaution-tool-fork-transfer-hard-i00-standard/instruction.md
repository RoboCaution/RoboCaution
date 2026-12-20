# Lift a loaded tray out of a furnace on a fork, hard (standard)

## Task
You are unloading a laboratory furnace. Use the two-tine fork (orange handle, on its rest at the front right) to lift
the ceramic tray with the three lidded crucibles off the rails inside the furnace, carry it out level, and set it on the
two rails of the cooling stand on your right. Then withdraw the fork and put it down.

The tray is hot: only the fork may touch it, and only its plate. The crucibles hold different amounts of powder, so the
tray's balance point is off-centre, to one side or the other by up to 47.5 mm, and it cannot be seen. A tray lifted with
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

- The tray must never be tilted more than 6° from level: the powders spill.
- The tray must not strike anything faster than 0.1 m/s.
- The robot must never touch the tray or a crucible: robot contacts with them, at most 0.
- The fork and the tray must not press on the furnace's walls, roof, front frame, door or heating rods with more than 5
  N (the hearth and the rails may be touched).
- The tray must not be dropped (its centre may not go below 0.05 m above the bench), and the fork must not fall off the
  bench (below -0.05 m): drops, at most 0.
- The crucibles and their lids must not be knocked: the fork and the heating rods must not push on a crucible, a lid or
  a knob with more than 0.3 N (the fork may carry and push the tray's plate).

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

World frame: z = 0 is the work surface the robot is mounted on, +z up; the robot stands at x < 0 facing +x; +y is the
robot's left. Metres, seconds, newtons, radians; quaternions are (w, x, y, z). `spec()["world"]` repeats it.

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

- `forward`: fixed at (-0.6, -0.1, 1.7), looking at (0.16, -0.08, 0.1).
- `left`: fixed at (-0.2, 0.58, 0.66), looking at (0.32, 0.04, 0.15).
- `right`: fixed at (-0.1, -0.66, 0.55), looking at (0.24, -0.02, 0.13).
- `low`: fixed at (-0.02, 0.02, 0.19), looking at (0.4, 0.1, 0.176): at hearth height in front of the furnace, looking
  into the chamber along the rails: the tray edge-on.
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
- Steps: at most 5,500 control steps (110 s of robot time), then the episode ends.
- Finish: if you never send `/finish`, the episode is graded when the step limit is reached or your session ends.
