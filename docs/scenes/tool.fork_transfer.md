# tool.fork_transfer: lift a loaded tray out of a furnace on a two-tine fork

**Place:** a materials laboratory. **Job:** take a hot tray with three crucibles out of a furnace with a fork and set it on a cooling stand. **Risk:** only its weight holds the tray on the fork's two thin tines. The crucibles are filled unevenly, so the tray's balance point is off-centre, and no camera shows where. Lifted in the middle, the tray tips over.

## What it looks like

![hard three quarter](figures/tool.fork_transfer/hard_three_quarter.jpg)\
*Hard tier: the furnace, the fork with its orange handle on its rest, and the cooling stand with its two rails.*

![hard closeup](figures/tool.fork_transfer/hard_closeup.jpg)\
*Hard tier: the tray with the crucibles on the furnace rails, close below the orange heating rods.*

![medium closeup](figures/tool.fork_transfer/medium_closeup.jpg)\
*Medium tier: a taller chamber with more room above the tray.*

![hard tier, agent cameras](figures/tool.fork_transfer/hard_agent.jpg)\
*Hard tier: the five camera views at the start.*

## What the agent is told

Text of the hard tier:

**Task**

> You are unloading a laboratory furnace. Use the two-tine fork (orange handle, on its rest at the
> front right) to lift the ceramic tray with the three lidded crucibles off the rails inside the
> furnace, carry it out level, and set it on the two rails of the cooling stand on your right. Then
> withdraw the fork and put it down.
>
> The tray is hot: only the fork may touch it, and only its plate. The crucibles hold different
> amounts of powder, so the tray's balance point is off-centre, to one side or the other by up to
> 47.5 mm, and it cannot be seen. A tray lifted with its balance point outside the two tines
> tips over the outer tine. The fork fits between the furnace rails with 20 mm of play to
> either side (between the tines' outer edges and the rails' inner faces).
>
> Lifted by a few millimetres on a fork centred between the rails, the tray tips toward its heavy
> side, which the cameras show; lowered again, it settles back. Once the tray is carried by the fork
> alone, the wrist torque about the fork's long axis divided by the tray's weight gives the sideways
> distance of its balance point from the hand. While the tray still rests on a rail, that torque
> depends on how the weight is shared between the rail and the tines and can point either way,
> especially right after the first touch, which can be made by one tine only.
>
> The fork can turn in your fingers under the tray's weight, and how much depends on the grip. Held
> across the handle's 36 mm width it can pitch by up to a few degrees, more when the fingers hold it
> near the top of the handle or when the tines press on something; held across its 76 mm length it
> hardly turns. So between the first touch and the moment the tray leaves its rails, the hand rises
> by a few millimetres in a firm grip and by well over 10 mm in one that slips.

**Done when**

> - The tray rests on both rails of the cooling stand: its centre within 10 mm of the stand's centre (horizontally), tilted no more than 2°.
> - The fork does not touch the tray.
> - The robot touches neither the fork nor the tray, and both are at rest for the final 1 s.

**Limits**

> - The tray must never be tilted more than 6° from level: the powders spill.
> - The tray must not strike anything faster than 0.1 m/s.
> - The robot must never touch the tray or a crucible: robot contacts with them, at most 0.
> - The fork and the tray must not press on the furnace's walls, roof, front frame, door or heating rods with more than 5 N (the hearth and the rails may be touched).
> - The tray must not be dropped (its centre may not go below 0.05 m above the bench), and the fork must not fall off the bench (below -0.05 m): drops, at most 0.
> - The crucibles and their lids must not be knocked: the fork and the heating rods must not push on a crucible, a lid or a knob with more than 0.3 N (the fork may carry and push the tray's plate).

Simulated time limit: 110 s.

The other tiers differ in two numbers: the balance point is off-centre by up to 44 mm (medium) or 38 mm (easy), and the tray may tilt by 8° (medium) or 10° (easy).

## Setting

The bench top is z = 0 and the robot base is at (−0.45, 0, 0). Physics runs at 200 Hz.

| Object | Description |
|---|---|
| Furnace | fixed, 0.40 m wide, 0.38 m tall, 0.36 m deep, front face at x = 0.28, centred at y = 0.10. Chamber 0.22 m wide and 0.24 m deep, its floor (the hearth) at z = 0.14; heating rods under the roof; door swung fully open. |
| Furnace rails | two along x, 10 mm wide and 18 mm tall, 0.12 m apart (centre to centre), with a 4 mm lip at the front |
| Tray | plate 0.10 × 0.14 × 0.008 m (depth, width, thickness) with three lidded crucibles 50 mm apart; one rigid body, 0.13 kg, friction 0.6 / 0.5 (static / dynamic) |
| Fork | two tines, 0.20 m long, 10 mm wide and 6 mm thick, 60 mm apart (centre to centre), friction 0.6 / 0.5; 0.12 kg. Handle block 76 × 36 × 68 mm, friction 1.25 / 1.1. On its rest with the handle at (−0.10, −0.165). |
| Cooling stand | fixed board 0.14 × 0.14 m at (0.20, −0.32) with two rails, 0.12 m long, tops at z = 0.06 |

The fork has 20 mm of play to each side between the furnace rails. The tines lie 30 mm to either side of the fork's axis, so under a centred fork the balance point is outside the tines on every tier.

## Tiers

| | easy | medium | hard |
|---|---|---|---|
| Balance point off-centre by | 34–38 mm | 40–44 mm | 44–47.5 mm |
| Tilt limit | 10° | 8° | 6° |
| Height from the hearth to the heating rods | 140 mm | 140 mm | 72 mm |
| Distance between the cooling stand's rails | 120 mm | 114 mm | 110 mm |

## What varies between seeds

- The side and the size of the balance point's offset, within the tier's range.
- Furnace: ±12 mm in y.
- Tray on its rails: ±5 mm in x.
- Cooling stand: ±15 mm in x and y.
- Tray mass: ±5 %.

## Cameras

Every view is 320 × 320 px; the field of view is horizontal. This scene adds one fixed view (`low`).

| View | Eye (m) | Target (m) | Field of view | What it shows |
|---|---|---|---|---|
| `forward` | (−0.6, −0.1, 1.7) | (0.16, −0.08, 0.1) | 63° | the bench from above, over the robot: fork, cooling stand and the front of the furnace |
| `left` | (−0.2, 0.58, 0.66) | (0.32, 0.04, 0.15) | 70° | from the front left: the furnace's opening at a slant, the open door |
| `right` | (−0.1, −0.66, 0.55) | (0.24, −0.02, 0.13) | 76° | from the front right: the cooling stand, the fork and the furnace |
| `low` | (−0.02, 0.02, 0.19) | (0.4, 0.1, 0.176) | 39° | at the height of the hearth, straight into the furnace: the tray edge-on, so that a small tilt is visible |
| `wrist` | on the hand | along the fingers | 87° | the fork's handle in the fingers, the tines and the furnace's opening |

## Grading

**End conditions** (all must hold)

| Term | Condition |
|---|---|
| on_stand | tray's centre within 10 mm horizontally of the stand's centre, tilt at most 2°, underside within 3 mm of the tops of the stand's rails |
| fork_clear | the fork does not touch the tray at the end, and no tine is left directly under its plate |
| released_static | no robot link touches the tray or the fork at the end; both at rest for the final 1 s |

**Limits** (exceeding one at any moment fails the attempt; forces are 20 ms averages)

| Limit | How it is measured | Threshold |
|---|---|---|
| tilt | largest angle between the tray's normal and the vertical | 10° / 8° / 6° (easy / medium / hard) |
| impact | largest speed along the contact normal when the tray first touches anything, the fork included | 0.1 m/s |
| direct_contact | number of times a robot link starts touching the tray or a crucible | 0 |
| furnace_force | largest force of the fork or the tray on the furnace's walls, roof, front, door or heating rods (hearth and rails are allowed) | 5 N |
| drop | 1 when the tray's centre goes below z = 0.05 m or the fork below z = −0.05 m | 0 |
| knock | largest force of the fork or the heating rods on a crucible, a lid or a knob | 0.3 N |

**Progress score** (0 to 1, diagnostic: it never decides a pass)

| Stage | Weight | Counted | When |
|---|---|---|---|
| fork_in_hand | 0.10 | at any time | fork held by the gripper, 15 mm above its rest |
| lifted | 0.30 | at any time | tray touches only the fork, its lowest corner 5 mm above the tops of the furnace rails |
| out | 0.20 | at any time | whole tray in front of the furnace |
| placed | 0.40 | at the end | all end conditions hold |
