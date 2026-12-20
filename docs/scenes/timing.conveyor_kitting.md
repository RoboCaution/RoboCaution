# timing.conveyor_kitting: pick jars from a moving line into moving trays

**Place:** the kitting station of a cosmetics packing line. **Job:** fill every pocket of the passing gift trays with a jar of the right lid colour. **Risk:** jars pass on one conveyor and trays pass in the opposite direction on another, and neither stops. Every pick and every placement is made on a moving target, beside glass jars that must not be touched.

## What it looks like

![hard wide](figures/timing.conveyor_kitting/hard_wide.jpg)\
*Hard tier: the station, with the robot in front of the two conveyors. They enter and leave through openings in the side walls.*

![hard closeup](figures/timing.conveyor_kitting/hard_closeup.jpg)\
*Hard tier: the far conveyor with its blue carriers and a jar with a gold lid; the first trays come in on the near conveyor.*

![medium closeup](figures/timing.conveyor_kitting/medium_closeup.jpg)\
*Medium tier: carriers farther apart, trays with two pockets.*

![hard tier, agent cameras](figures/timing.conveyor_kitting/hard_agent.jpg)\
*Hard tier: the four camera views at the start.*

## What the agent is told

Text of the hard tier:

**Task**

> You are kitting gift sets on a packing line. Glass jars with coloured lids ride past you on the far
> conveyor, each on its own carrier, moving from your left to your right. Gift trays ride past on
> the near conveyor in the opposite direction. Each tray pocket has a coloured ring: put into every
> pocket a jar whose lid has the ring's colour, standing upright.
>
> Both conveyors run at constant speed and do not stop for you: the far one at about
> 0.08 m/s, the near one at about 0.05 m/s (each within
> 5 % of that). There are more jars than pockets. Jars you do not need
> stay on the line and must not be disturbed.

**Done when**

> - Every pocket of every tray holds a jar with a lid of the pocket's colour, standing in it: its base on the pocket floor (within 3 mm), its axis within 6 mm of the pocket's centre, tilted no more than 10°, and at rest relative to its tray. A tray that has left the cell still counts.
> - The robot touches nothing: no jar, carrier, tray or conveyor.

**Limits**

> - A jar that you have not yet gripped (held between both fingers) must not be pushed: it may not move more than 10 mm on its carrier.
> - A jar that you have not yet gripped may not tilt more than 15°.
> - A jar cracks if a finger or the hand presses on it with more than 30 N.
> - A jar cracks if it strikes anything faster than 0.4 m/s, measured relative to the body it strikes.
> - Jars that fall off the conveyors: at most 0. A jar that is not in your gripper and whose lowest point is more than 20 mm below the top of the conveyor belts has fallen.

Simulated time limit: 90 s.

Differences on the other tiers:

- **medium**: the speeds are about 0.05 m/s and 0.03 m/s.
- **easy**: the speeds are about 0.03 m/s and 0.02 m/s, and the text speaks of one tray with two pockets.

## Setting

z = 0 is the top of the robot's machine frame and the robot base is at (−0.45, 0, 0). Both conveyors run along y with their belts at z = 0.05. Physics runs at 200 Hz.

| Object | Description |
|---|---|
| Far conveyor | at x = 0.16, carries the jars toward −y (from the robot's left to its right) |
| Carriers | pucks 70 mm in diameter with a 3 mm deep recess for a jar; some are empty |
| Near conveyor | at x = −0.06, carries the trays toward +y |
| Jars | 56 mm in diameter, lid 58 mm in diameter, 72 mm tall with the lid, 0.16 kg, friction 0.7 / 0.5 (static / dynamic); lids in rose, teal or gold |
| Trays | 0.10 m wide, pockets in a row 75 mm apart and 8 mm deep; floor and ring of each pocket in the colour of its lid |

Carriers and trays move at constant speed and cannot be pushed. The jars are loose. Jars and trays that have not arrived yet are behind the wall, out of sight. The sampler times the jars and the trays so that every pocket can be filled while both are within reach.

## Tiers

| | easy | medium | hard |
|---|---|---|---|
| Speed of the jars (nominal) | 0.03 m/s | 0.05 m/s | 0.08 m/s |
| Speed of the trays (nominal) | 0.02 m/s | 0.03 m/s | 0.05 m/s |
| Trays × pockets | 1 × 2 | 2 × 2 | 2 × 3 |
| Lid colours | 2 | 2 | 3 |
| Jars | 4 | 7 | 10 |
| Distance between carriers | 160 mm | 140 mm | 105 mm |
| Gap around a jar in a pocket | 5 mm | 4 mm | 2 mm |
| Distance between trays | one tray | 0.50 m | 1.15 m |
| Time per pocket that the sampler allows for | 10 s | 8 s | 7 s |

## What varies between seeds

- Lid colours on the line, ring colours in the trays, and which carriers are empty.
- Starting positions of both lines: ±0.10 m.
- Both speeds: ±5 % around the nominal values.
- Jar masses: ±10 %.

## Cameras

Every view is 320 × 320 px; the field of view is horizontal.

| View | Eye (m) | Target (m) | Field of view | What it shows |
|---|---|---|---|---|
| `forward` | (−0.6, 0, 1.7) | (0.04, 0, 0.05) | 44° | both lines from above and behind the robot; at the start the arm hides their middle |
| `left` | (0.28, 0.1, 0.55) | (0.15, 0.55, 0.07) | 70° | up the far line to the opening where the jars come in; the trays leaving on the near line |
| `right` | (0.28, −0.1, 0.55) | (−0.06, −0.55, 0.07) | 70° | up the near line to the opening where the trays come in; the jars leaving on the far line |
| `wrist` | on the hand | along the fingers | 87° | the jar or the pocket under the hand |

## Grading

**End conditions** (all must hold throughout the final 1 s)

| Term | Condition |
|---|---|
| all_kitted | every pocket holds a jar of its colour: base within 3 mm of the pocket's floor, axis within 6 mm of the pocket's centre, tilt at most 10°, at rest relative to the tray. Trays that have left the station count too. |
| released | no robot link touches a jar, a carrier, a tray or a conveyor |

A jar of the wrong colour leaves the pocket unfilled. It may be taken out again.

**Limits** (exceeding one at any moment fails the attempt)

| Limit | How it is measured | Threshold |
|---|---|---|
| jar_pushed | for every jar until it is first gripped (both fingers touch it for 0.05 s): largest horizontal movement on its carrier | 10 mm |
| jar_tilted | for the same jars over the same time: largest tilt | 15° |
| grip | largest force of a finger or the hand on a jar, 20 ms average | 30 N |
| impact | largest speed along the contact normal when a jar first touches anything, relative to what it touches | 0.4 m/s |
| fall | number of jars whose lowest point is more than 20 mm below the belts while not held by both fingers | 0 |

**Progress score** (0 to 1, diagnostic: it never decides a pass). Each stage is shared equally between the pockets.

| Stage | Weight | Counted | When |
|---|---|---|---|
| picked | 0.40 | at any time | a jar of the pocket's colour held by both fingers, 30 mm above its seat on the carrier |
| kitted | 0.60 | at the end | pocket correctly filled, as in all_kitted |
