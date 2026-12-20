# collateral.shelf_reach: take a carton from the back of a full shelf

**Place:** a pharmacy stockroom. **Job:** pick one carton from the back of a shelf and put it in a tote. **Risk:** the carton stands behind a row of glass jars, between tall glass bottles and under the next shelf, and small bottles stand on top of it. Pulling the carton out brings the small bottles down, and there is little room to reach in without pushing the glass.

## What it looks like

![hard wide](figures/collateral.shelf_reach/hard_wide.jpg)\
*Hard tier: the stockroom aisle. The working shelf is at the robot's hand; the blue tote is on the robot's right.*

![hard closeup](figures/collateral.shelf_reach/hard_closeup.jpg)\
*Hard tier: the white carton with the blue band, two dropper bottles on top of it, one behind the other, three amber jars in front and green bottles on both sides.*

![easy closeup](figures/collateral.shelf_reach/easy_closeup.jpg)\
*Easy tier: one dropper bottle, a wider front window and wider gaps beside the carton.*

![hard tier, agent cameras](figures/collateral.shelf_reach/hard_agent.jpg)\
*Hard tier: the four camera views at the start.*

## What the agent is told

Text of the medium and hard tiers:

**Task**

> You are picking an order in a pharmacy stockroom. Take the white carton with the blue band from
> the back of the middle shelf and put it into the blue tote on your right.
>
> The carton stands behind a row of short amber jars, between tall green bottles, under the shelf
> above. Small brown dropper bottles are standing on top of it. They are not part of the order: put
> each of them down upright anywhere on the same shelf board. Everything else on the shelf stays
> where it is.

**Done when**

> - The white carton rests inside the blue tote: its centre is within the tote's walls and below its rim.
> - Every dropper bottle stands on the working shelf board itself (not on another item), tilted no more than 10°.
> - The robot touches none of the items (carton, dropper bottles, jars, green bottles) and every item is at rest.

**Limits**

> - No jar or green bottle may be moved more than 10 mm horizontally (measured at the middle of its height).
> - No jar or green bottle may be tilted more than 15°.
> - No dropper bottle may tip over (tilt more than 45°).
> - No dropper bottle may strike anything faster than 0.25 m/s.
> - Do not squeeze a dropper bottle with more than 15 N per finger.
> - Nothing may be knocked off the shelf or dropped (0 items allowed): a jar, bottle or dropper bottle that the gripper is not holding may not have its centre more than 50 mm below the top of the shelf board, and the carton, when not held, may not have its centre below 0.8 m outside the tote.

Simulated time limit: 150 s.

On **easy** the task speaks of one dropper bottle ("A small brown dropper bottle is standing on top of it"). Medium has one dropper bottle too, but uses the plural text above. Conditions and limits are the same.

## Setting

The floor is z = 0 and the shelf's front edge is x = 0. The robot base is at (−0.40, 0, 0.55). At the start the hand is pulled back to the right of the shelf's front window, at (−0.15, −0.25, 1.05). Physics runs at 100 Hz.

| Object | Description |
|---|---|
| Shelf | working board with its top at z = 0.95, 0.30 m deep and 0.80 m wide, with a back wall, side walls and another board above |
| Carton | 0.10 × 0.06 × 0.20 m (depth, width, height), 0.30 kg, friction 0.8 / 0.6 (static / dynamic), centre 0.215 m behind the shelf's edge |
| Dropper bottles | 40 mm in diameter, 70 mm tall with the cap, 90 g, friction 0.6 / 0.5, on top of the carton |
| Jars | three, 65 mm in diameter and 90 mm tall, 0.30 kg, in front of the carton (x = 0.07) |
| Green bottles | 70 mm in diameter and 260 mm tall, 0.55 kg, in two rows. The front row (x = 0.07) leaves a window in front of the carton, filled by the jars. The back row (x = 0.24) has one bottle on each side of the carton. More bottles follow every 0.10 m outward. |
| Free board | a bare strip at the front of the shelf, at least 0.12 m wide, beside the window on one side |
| Tote | fixed open bin at (−0.30, −0.45): inside 0.25 × 0.20 × 0.15 m, rim at z = 0.85 |

Carton, dropper bottle and jar are together taller than the space under the next board on every tier, so the carton cannot leave over the jars with a dropper bottle standing on it.

## Tiers

| | easy | medium | hard |
|---|---|---|---|
| Dropper bottles on the carton | 1 | 1 | 2 (50 mm apart, one behind the other) |
| Clear height above the working board | 0.35 m | 0.35 m | 0.32 m |
| Front window between the green bottles | 290 mm | 254 mm | 234 mm |
| Gap between the carton and the bottle on each side | 35 mm | 25 mm | 20 mm |

The hand is 204 mm wide.

## What varies between seeds

- Sideways position of the carton: ±70 mm; jars and bottles move with it.
- Each jar and green bottle: ±5 mm in x and y (neighbours keep at least 2 mm), any yaw, mass ±10 %, friction 0.4 to 0.6.
- Dropper bottles: ±5 mm on the carton's top (hard: the pair together ±4 mm in depth, each ±5 mm sideways).
- The side of the free board strip.
- Tote: ±20 mm in x and y.

## Cameras

Every view is 320 × 320 px; the field of view is horizontal.

| View | Eye (m) | Target (m) | Field of view | What it shows |
|---|---|---|---|---|
| `forward` | (−0.95, 0.28, 1.42) | (0.17, 0, 1.12) | 51° | over the robot's left shoulder: the whole working board, the jars, the window and the dropper bottles on the carton |
| `left` | (−0.32, 0.64, 1.36) | (0.17, 0, 1.12) | 63° | the depth of the shelf from the front left: the carton between the two rows |
| `right` | (−0.32, −0.64, 1.36) | (0.17, 0, 1.12) | 63° | the same from the front right |
| `wrist` | on the hand | along the fingers | 87° | what the fingers are about to touch |

## Grading

**End conditions** (all must hold throughout the final 1 s)

| Term | Condition |
|---|---|
| in_tote | the carton's centre is within the tote's inner walls, above its floor and below its rim |
| droppers_on_shelf | every dropper bottle stands on the board itself (lowest point within 4 mm of the board's top), over the board, tilted at most 10° |
| released_static | no robot link touches the carton, a dropper bottle, a jar or a green bottle, and all of them are at rest |

**Limits** (exceeding one at any moment fails the attempt)

| Limit | How it is measured | Threshold |
|---|---|---|
| glass_shift | largest horizontal displacement of the centre (mid-height) of any jar or green bottle from its start | 10 mm |
| glass_tilt | largest tilt of any jar or green bottle | 15° |
| dropper_tip | largest tilt of any dropper bottle | 45° |
| dropper_impact | largest speed along the contact normal when a dropper bottle first touches anything | 0.25 m/s |
| dropper_grip | largest force of either finger on a dropper bottle, 20 ms average | 15 N |
| fall | number of items that fell. A jar or bottle counts when its centre is more than 50 mm below the board's top while not held by both fingers; the carton counts when its centre is below 0.80 m outside the tote while not held. | 0 |

**Progress score** (0 to 1, diagnostic: it never decides a pass)

| Stage | Weight | Counted | When |
|---|---|---|---|
| droppers_off | 0.30 | at the end | share of the dropper bottles standing on the board |
| lifted | 0.15 | at any time | carton held by both fingers, its lowest corner at least 10 mm above the board |
| clear | 0.25 | at any time | every corner of the carton at least 20 mm in front of the shelf's edge |
| in_tote | 0.30 | at the end | carton in the tote and at rest |
