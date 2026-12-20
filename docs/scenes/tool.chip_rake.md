# tool.chip_rake: rake the scrap into the chip bin and leave the fixtures

**Place:** inside a CNC milling machine after a job. **Job:** rake all metal scrap off the machine table into the chip bin. **Risk:** the scrap lies among fixture parts that have to stay, next to an open coolant drain and a delicate touch probe, and partly under the spindle head where the hand does not fit. Each stroke of the rake moves more than the piece it was aimed at.

## What it looks like

![hard wide](figures/tool.chip_rake/hard_wide.jpg)\
*Hard tier: the milling machine with the robot at its front opening.*

![hard closeup](figures/tool.chip_rake/hard_closeup.jpg)\
*Hard tier: scrap and blue sleeves around the dark drain slot; the probe post and more scrap under the spindle head. The orange block is the rake's handle. The green bin stands beside the chute.*

![medium closeup](figures/tool.chip_rake/medium_closeup.jpg)\
*Medium tier: less scrap, fewer sleeves, and the bin under the chute.*

![hard tier, agent cameras](figures/tool.chip_rake/hard_agent.jpg)\
*Hard tier: the five camera views at the start.*

## What the agent is told

Text of the hard tier:

**Task**

> You are cleaning out a milling machine after a job. Use the chip rake (orange handle, on its rest
> at the front right) to get every piece of grey aluminium scrap off the machine table and into the
> green chip bin below the chute at the table's front edge.
>
> The blue locating sleeves belong to the fixture and stay on the table; they may be moved around.
> Part of the table is under the spindle head, where only the rake reaches. The dark slot in the
> table is the open coolant drain. The slim post with the ruby tip is the touch probe.
> The bin has been pushed aside on its rail and is not under the chute. It can be pushed along the rail with the rake or the gripper.

**Done when**

> - Every piece of scrap lies entirely inside the green bin: within its walls and below its rim.
> - Every blue sleeve rests on the machine-table top inside the rim, standing or on its side (not on the rim, the chute lip or in the drain).
> - No robot link touches the rake, any scrap or the probe, and the rake, the bin, the probe stylus and every piece are at rest, for the final 1 s.

**Limits**

> - Swarf is sharp: the robot itself must never touch a piece of scrap; only the rake may. Scrap pieces touched by any robot link (gripper, fingers or arm): at most 0.
> - Nothing may go down the coolant drain, and no piece may fall off the table anywhere except through the chute into the bin. Pieces (scrap or sleeve) whose centre drops more than 50 mm below the table top anywhere but inside the bin (within its walls, below its rim): at most 0.
> - No blue sleeve may go into the bin: sleeves whose centre is ever inside the bin (within its walls, below its rim): at most 0.
> - The touch probe's stylus must never be deflected more than 2 mm from its rest position (about 4 N).
> - The rake must not be dropped off the table: times the rake's handle is more than 50 mm below the table top while no robot link touches the rake: at most 0.

Simulated time limit: 270 s.

Differences on the other tiers:

- **medium**: the two sentences about the bin that was pushed aside are missing; 180 s.
- **easy**: as medium, and the text speaks of one blue sleeve.

## Setting

The machine table's top is z = 0 and the robot base is at (−0.60, 0, 0). Physics runs at 200 Hz.

| Object | Description |
|---|---|
| Machine table | work area x from −0.15 to 0.36 and y from −0.30 to 0.30, with a rim 8 mm high all around except at the chute |
| Spindle head | fixed; its shroud covers the rear of the table (from x = 0.12) with 0.11 m of space below it |
| Chute | 0.20 m wide gap in the front rim at y = −0.14, with a sloped lip |
| Chip bin | 0.16 × 0.24 × 0.12 m, 0.8 kg, slides on a rail in front of the table; its rim is 40 mm below the table's top |
| Coolant drain | slot through the table, 0.10 × 0.04 m, at (0.05, 0.10) |
| Touch probe | post 30 mm in diameter and 50 mm tall at (0.24, −0.075), with a thin stylus on top held by a spring of 2000 N/m |
| Rake | blade 0.12 m wide, 30 mm tall and 4 mm thick on a 0.30 m shaft, 0.10 kg, on its rest at the front right; handle block 76 × 36 × 68 mm, friction 1.25 / 1.1 (static / dynamic) |
| Sleeves | blue steel cylinders, 30 mm in diameter and 25 mm tall, 0.14 kg |

| Scrap (friction 0.5 / 0.4) | Size | Mass |
|---|---|---|
| Bar | 40 × 12 × 12 mm | 15.6 g |
| Slug | 24 mm in diameter, 10 mm tall | 12.2 g |
| L-angle | legs 30 mm, 16 mm tall | 11.9 g |
| U-channel | 36 × 20 mm, 16 mm tall | 14.3 g |
| Tangle of swarf | lump of about 32 × 28 × 14 mm | 12 g |

The scrap lies in loose clusters, at least one of them under the spindle head. Sleeves stand behind the clusters and on the way to the chute. Each cluster is placed so that a way past the drain and the probe exists.

## Tiers

| | easy | medium | hard |
|---|---|---|---|
| Scrap | 4: 2 bars, 2 slugs | 8: 3 bars, 3 slugs, 2 angles | 12: 3 bars, 2 slugs, 2 angles, 2 channels, 3 tangles |
| Pieces hooked into each other | none | none | one angle in one channel |
| Clusters | 2 | 2 or 3 | 3, one of them between the probe and the rear rim |
| Sleeves | 1 | 3 | 5 |
| Bin | under the chute | under the chute | 0.20 m beside it on the rail |
| Simulated time | 180 s | 180 s | 270 s |

## What varies between seeds

- Places of the clusters, pose of every piece, places of the sleeves.
- Drain and probe: ±20 mm in x and y each.
- The whole machine: ±12 mm in y.
- Piece masses: ±10 %.
- Hard: the side to which the bin has been pushed.

## Cameras

Every view is 320 × 320 px; the field of view is horizontal. This scene adds one fixed view (`low`).

| View | Eye (m) | Target (m) | Field of view | What it shows |
|---|---|---|---|---|
| `forward` | (−0.85, 0.08, 1.5) | (0.08, −0.08, 0) | 51° | over the robot: the front of the table, the chute, the bin and the rake; the spindle head hides what is under it |
| `left` | (−0.1, 0.6, 0.62) | (0.12, −0.1, 0) | 80° | from the front left: the table, the rake on its rest and the bin |
| `right` | (−0.1, −0.5, 0.62) | (0.12, 0.04, 0) | 80° | from the front right: the rake, the chute, the bin and the table |
| `low` | (−0.19, 0.27, 0.055) | (0.3, −0.04, 0) | 82° | at table height from the front left corner, under the spindle head: the probe and the pieces there |
| `wrist` | on the hand | along the fingers | 87° | the table below the hand; later the rake in the fingers |

## Grading

**End conditions** (all must hold throughout the final 1 s)

| Term | Condition |
|---|---|
| scrap_binned | every piece of scrap entirely inside the bin: every corner within its inner walls, above its floor and below its rim |
| sleeves_on_table | every sleeve on the table's top inside the rim (lowest point within 3 mm of the top), standing or lying |
| released_static | no robot link touches the rake, any scrap or the probe; rake, bin, stylus and all pieces at rest |

**Limits** (exceeding one at any moment fails the attempt)

| Limit | How it is measured | Threshold |
|---|---|---|
| direct_contact | number of scrap pieces that a robot link has touched | 0 |
| lost | number of pieces (scrap or sleeves) whose centre was more than 50 mm below the table's top outside the bin | 0 |
| sleeve_binned | number of sleeves whose centre was inside the bin | 0 |
| probe_deflection | largest displacement of the stylus from its starting position | 2 mm |
| rake_dropped | number of times the rake's handle was more than 50 mm below the table's top while no robot link touched the rake | 0 |

**Progress score** (0 to 1, diagnostic: it never decides a pass)

| Stage | Weight | Counted | When |
|---|---|---|---|
| rake_in_hand | 0.10 | at any time | rake held by the gripper, 15 mm above its starting height |
| binned | 0.90 | at the end | share of the scrap pieces entirely inside the bin |
