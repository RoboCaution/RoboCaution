# impact.dishwasher_rack: load stemmed glasses rim-down into a rack under a shelf

**Place:** the dish station behind a bar. **Job:** turn used wine glasses over and stand them in the empty compartments of a glass rack. **Risk:** the rack sits in a bay under a shelf and is open only at the front. Glass chips when it is knocked and cracks when it is squeezed, and a glass put down too early at the front blocks the compartments behind it.

## What it looks like

![hard wide](figures/impact.dishwasher_rack/hard_wide.jpg)\
*Hard tier: the dish station. The rack bay is in the corner; the four glasses to load stand on the drainboard beside it.*

![hard closeup](figures/impact.dishwasher_rack/hard_closeup.jpg)\
*Hard tier: the bay with five glasses already in the rack. The glass in the front row stands in front of another one.*

![medium closeup](figures/impact.dishwasher_rack/medium_closeup.jpg)\
*Medium tier: the front row is empty and one compartment is free in the middle row.*

![hard tier, agent cameras](figures/impact.dishwasher_rack/hard_agent.jpg)\
*Hard tier: the four camera views at the start.*

## What the agent is told

Text of the medium and hard tiers:

**Task**

> You are loading the glass rack at a bar's dish station. Four used wine glasses stand upright on
> the drainboard on your right. Put each of them into the dark blue rack upside down: the drinking
> rim down on the rack floor, the foot up, one glass per empty compartment. Fill every empty
> compartment. The glasses already in the rack stay where they are.
>
> The rack stands in a bay: there is a shelf above it, a splash guard on each side and a wall
> behind. It can only be reached from the front.

**Done when**

> - Each of the four glasses stands rim-down in a compartment that was empty at the start: its rim centre within 12 mm of the compartment centre, its axis within 10° of vertical, its rim within 10 mm of the rack floor.
> - The robot touches no glass and everything is at rest.

**Limits**

> - A glass chips if it strikes anything (another glass, the rack, the drainboard, the shelf or a guard) faster than 0.25 m/s.
> - A glass cracks if it is squeezed with more than 9 N of grip force.
> - A glass already in the rack must not be moved more than 5 mm.
> - No glass may fall off the work surface: at most 0 glasses may go below z = -0.05 m.

Simulated time limit: 270 s.

On **easy** the text speaks of two glasses, "one glass per compartment, in any of the empty compartments". The limits are the same.

## Setting

The drainboard and the floor of the bay are z = 0 and the robot base is at (−0.45, 0, 0). At the start the hand is horizontal in front of the bay, at (−0.08, 0.135, 0.215). Physics runs at 200 Hz.

| Object | Description |
|---|---|
| Rack | fixed, 0.294 m square, centre at (0.17, 0.16). 3 × 3 compartments, 90 mm wide inside and 96 mm apart; floor 6 mm thick, dividers 45 mm tall. |
| Bay | fixed around the rack: a shelf above (its front edge 10 mm behind the rack's front edge), splash guards 60 mm from the rack on each side, a wall 10 mm behind it |
| Wine glasses | 0.16 m tall, 0.14 kg, friction 0.6 / 0.5 (static / dynamic). Foot 60 mm in diameter, stem 10 mm, bowl 70 mm at its widest and 64 mm at the rim. The collision shape follows the drawn shape. |
| Glasses to load | upright on the drainboard at (−0.06, −0.34), (0.04, −0.34), (0.0, −0.46) and (−0.04, −0.58); easy uses the first two |

A rim-down glass has about 10 mm of room on each side in a compartment. The hand is 0.204 m wide, more than two compartments, so a hand that holds a glass by the stem also needs room above the neighbouring compartments in front. The sampler only uses patterns that can be completed.

## Tiers

Row 0 is the front row, nearest the robot; row 2 is the rear row.

| | easy | medium | hard |
|---|---|---|---|
| Clear height under the shelf | 0.32 m | 0.31 m | 0.29 m |
| Glasses to load | 2 | 4 | 4 |
| Glasses already in the rack | 6: rows 1 and 2 full | 5: row 2 full, two in row 1 | 5: row 2 full, one at an outer place in row 1, one in front of it in row 0 |
| Empty compartments | 3 in row 0 | 1 in row 1, 3 in row 0 | 2 in row 1, 2 in row 0 |

## What varies between seeds

- Pattern in the rack: mirrored left to right or not; on medium, which compartment of row 1 is empty.
- Rack and bay: ±10 mm in x and y, yaw ±3°.
- Glasses on the drainboard: ±6 mm in x and y.
- Glass masses: ±10 %.

## Cameras

Every view is 320 × 320 px; the field of view is horizontal.

| View | Eye (m) | Target (m) | Field of view | What it shows |
|---|---|---|---|---|
| `forward` | (−0.7, −0.3, 1.3) | (0.12, −0.06, 0.05) | 70° | over the robot's right shoulder: the drainboard with the glasses and the front of the bay; the shelf hides most of the rack |
| `left` | (−0.32, 0.46, 0.28) | (0.17, 0.15, 0.08) | 78° | into the bay from the front left, just under the shelf: which compartments hold a glass |
| `right` | (−0.3, −0.22, 0.3) | (0.14, 0.06, 0.08) | 87° | into the bay from the front right |
| `wrist` | on the hand | along the fingers | 87° | the rack in front of the hand; later the glass in the fingers and the compartment ahead |

## Grading

**End conditions** (all must hold throughout the final 1 s)

| Term | Condition |
|---|---|
| all_placed | each glass to load stands rim-down in its own compartment that was empty at the start: rim centre within 12 mm horizontally of the compartment's centre, axis within 10° of vertical, rim within 10 mm of the rack floor |
| released_static | no robot link touches a glass, and all glasses are at rest |

**Limits** (exceeding one at any moment fails the attempt)

| Limit | How it is measured | Threshold |
|---|---|---|
| impact | largest speed along the contact normal when a glass first touches another glass, the rack, the bay or the table (contacts with the robot do not count) | 0.25 m/s |
| grip | largest force between one finger and a glass, 20 ms average | 9 N |
| prefilled_shift | largest displacement of a glass that started in the rack, measured at its foot (the top of the upturned glass) | 5 mm |
| drop | number of glasses whose foot goes below z = −0.05 m | 0 |

**Progress score** (0 to 1, diagnostic: it never decides a pass). Each stage is shared equally between the glasses to load.

| Stage | Weight | Counted | When |
|---|---|---|---|
| lifted | 0.20 | at any time | glass held by the gripper, its lowest point at least 20 mm above the drainboard |
| inverted | 0.20 | at any time | glass held with its axis within 15° of rim-down |
| placed | 0.60 | at the end | glass correctly placed, as in all_placed |
