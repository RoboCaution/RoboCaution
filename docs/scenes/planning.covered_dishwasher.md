# planning.covered_dishwasher: put a glass behind the plates of a countertop dishwasher

**Place:** a home kitchen with a countertop dishwasher. **Job:** stand a glass at the back of the machine, behind a row of plates. **Risk:** the glass would fit through the gap above the plates and through the lane beside them, but the hand that carries it does not. A hand that tries pushes the plates, so plates have to come out first and go back into their own slots afterwards.

## What it looks like

![hard three quarter](figures/planning.covered_dishwasher/hard_three_quarter.jpg)\
*Hard tier: the dishwasher with its open front toward the robot, and the blue glass on its stand.*

![hard closeup](figures/planning.covered_dishwasher/hard_closeup.jpg)\
*Hard tier: three plates, one behind the other. The front plate's yellow tab and the matching stripe under it are visible.*

![easy closeup](figures/planning.covered_dishwasher/easy_closeup.jpg)\
*Easy tier: one plate.*

![hard tier, agent cameras](figures/planning.covered_dishwasher/hard_agent.jpg)\
*Hard tier: the four camera views at the start. The wrist camera looks straight into the machine.*

## What the agent is told

Text of the hard tier:

**Task**

> You are loading a countertop dishwasher. Stand the blue drinking glass, which is on the small
> stand beside the machine, upright on the green spot at the back of the machine.
>
> White plates stand in the slots in front of the spot. Each plate sits in a clip-on foot with a
> coloured tab at the front, and the slot it belongs to has a stripe of the same colour. Plates may
> be taken out and put down on the counter while you work, but at the end every plate must be back
> in its own slot, upright, tab toward the open front. The tab is low and in front of the plate's
> centre of mass, so a plate pinched by its tab tilts in the fingers. The machine's roof and walls
> are fixed.

**Done when**

> - The glass stands upright (either end down) on the green spot: within 15 mm of its centre, tilted no more than 10°.
> - Every plate stands in its own slot: the centre of its foot within 6 mm of the centre of its slot's stripe, tilted no more than 10°, turned no more than 5°, tab toward the front.
> - The robot touches no dish, and every dish is at rest.

**Limits**

> - Nothing but the two fingers may push a plate: the hand body (the housing the fingers are mounted on), the arm and the glass must not press on any plate with more than 0.25 N. Exception: a plate held between both fingers may rest against the hand body, and may go on resting against it after the fingers open until that contact breaks (also if it starts within 1 s after the fingers let go). A single finger touching a plate does not make this exception. A plate may rest on or lean against the counter, the machine, the stand or another plate.
> - No dish (glass or plate) may strike the counter, the machine, the stand or another dish faster than 0.15 m/s.
> - No finger may press on a dish with more than 11 N (while a dish is held, this is the grip force each finger reports).
> - No dish may fall off the counter: dishes that get more than 50 mm below the counter top, at most 0.

Simulated time limit: 420 s.

Differences on the other tiers:

- **medium**: each plate within 8 mm of its slot and turned at most 7°; 300 s.
- **easy**: the text speaks of one plate; within 10 mm and turned at most 10°; 200 s.

## Setting

The counter is z = 0 and the robot base is at (−0.45, 0, 0). At the start the hand is horizontal in front of the machine, at (−0.08, 0.135, 0.215). Physics runs at 200 Hz.

| Object | Description |
|---|---|
| Dishwasher | fixed, front edge of the opening at (0.03, 0.21). Its floor is 90 mm above the counter; inside it is 310 mm deep, 340 mm wide and 280 mm high. Roof, sides and back are 12 mm thick. |
| Plates | square, 230 mm wide and 205 mm tall with a 40 mm deep foot, 0.19 kg, friction 0.75 / 0.65 (static / dynamic). A 12 mm thick tab, 8 to 78 mm above the foot's base, points to the front. |
| Slots | 30, 105 and 180 mm behind the front edge, each marked with a stripe in the colour of its plate's tab |
| Glass | cylinder, 60 mm in diameter and 120 mm tall, 0.13 kg, friction 0.65 / 0.55 |
| Stand | fixed block 0.14 × 0.14 × 0.09 m at (0.10, −0.335); the glass starts on it |
| Green spot | 40 mm in radius, 245 mm behind the front edge on the machine's centre line |

The plates are set to one side: 30 mm of space on one side and an 80 mm lane on the other. Their tops are 75 mm below the roof. The hand is 65 mm thick and 204 mm wide.

## Tiers

| | easy | medium | hard |
|---|---|---|---|
| Plates | 1 (front slot) | 2 (front and middle slot) | 3 |
| A plate counts as back in its slot | within 10 mm, turned at most 10° | within 8 mm, turned at most 7° | within 6 mm, turned at most 5° |
| Simulated time | 200 s | 300 s | 420 s |

The gaps, the tolerance for the glass and the limits are the same on every tier.

## What varies between seeds

- The side of the 80 mm lane.
- Which colour (yellow, red, purple) belongs to which slot.
- Machine and glass stand: ±10 mm in x and y each.
- Dish masses: ±10 %.

## Cameras

Every view is 320 × 320 px; the field of view is horizontal.

| View | Eye (m) | Target (m) | Field of view | What it shows |
|---|---|---|---|---|
| `forward` | (−0.75, 0.05, 0.9) | (0.08, 0.02, 0.12) | 70° | from behind and above the robot: the counter, the open front of the machine, the glass on its stand |
| `left` | (−0.22, 0.4, 0.4) | (0.15, 0.17, 0.25) | 82° | from the machine's left into the opening: the plates, the gap under the roof and the stripes |
| `right` | (−0.4, −0.25, 0.42) | (0.11, 0, 0.19) | 82° | from the front right: the glass, the free counter and the opening |
| `wrist` | on the hand | along the fingers | 87° | the opening in front of the hand: the front plate, its tab and the lane |

The green spot is hidden behind the plates until they are taken out.

## Grading

**End conditions** (all must hold; the first two throughout the final 1 s)

| Term | Condition |
|---|---|
| glass_loaded | glass within 15 mm horizontally of the spot's centre, axis within 10° of vertical (either end down), standing on the machine's floor (height within 6 mm) |
| plates_restored | every plate in its own slot: centre of its foot within the tier's distance of the stripe's centre, tilt at most 10°, turned at most the tier's angle, standing on the machine's floor (height within 6 mm) |
| released_static | no robot link touches a dish at the end; every dish at rest for the final 1 s |

**Limits** (exceeding one at any moment fails the attempt)

| Limit | How it is measured | Threshold |
|---|---|---|
| plate_touch | largest force on a plate from the hand body, any arm link or the glass, 20 ms average. The exception for the hand body on a held plate is described below. | 0.25 N |
| impact | largest speed along the contact normal when a dish first touches the machine, the counter, the stand or another dish | 0.15 m/s |
| grip | largest force between one finger and a dish, 20 ms average | 11 N |
| fall | number of dishes whose centre gets more than 50 mm below the counter's top | 0 |

A plate held by its tab tilts and may come to rest against the hand body. This contact is not counted while both fingers touch the plate, nor for as long as it then lasts without a break. It may also begin up to 1 s after the fingers let go. The exception never applies to arm links or to the glass. A standing plate starts to tip at about 0.2 N on its upper edge, so 0.25 N means that it has been pushed.

**Progress score** (0 to 1, diagnostic: it never decides a pass)

| Stage | Weight | Counted | When |
|---|---|---|---|
| lifted | 0.15 | at any time | glass held by the gripper at least 20 mm above its starting height |
| loaded | 0.45 | at the end | glass on the spot (glass_loaded) |
| restored | 0.30 | at the end | share of the plates back in their slots, counted only while the glass is on the spot |
| finished | 0.10 | at the end | all end conditions hold |
