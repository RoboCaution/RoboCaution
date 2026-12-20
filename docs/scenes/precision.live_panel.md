# precision.live_panel: press a reset button behind live busbars with a rod

**Place:** an open electrical cabinet that cannot be switched off. **Job:** press the reset button of a tripped relay with a rod and put the rod back. **Risk:** the button lies behind two or three layers of live copper conductors. The gaps are only a little wider than the rod and not directly in front of the button, so the rod fits only along one slanted line. Closer than 2 mm to a conductor, it causes an arc flash.

## What it looks like

![hard three quarter](figures/precision.live_panel/hard_three_quarter.jpg)\
*Hard tier: the open cabinet with the cut-out in its inner cover. The rod lies in its cradle behind the robot's hand.*

![hard closeup](figures/precision.live_panel/hard_closeup.jpg)\
*Hard tier: the cut-out with the horizontal busbars, the vertical droppers and the slanted jumpers behind them. The red lamp is at the upper left.*

![easy closeup](figures/precision.live_panel/easy_closeup.jpg)\
*Easy tier: wider gaps and no jumpers.*

![hard tier, agent cameras](figures/precision.live_panel/hard_agent.jpg)\
*Hard tier: the seven camera views at the start.*

## What the agent is told

Text of the medium and hard tiers:

**Task**

> You are resetting a tripped relay in a live electrical cabinet. The relay's round black reset
> button is on the back plate, under the red lamp. Take the rod from its cradle on the right of the
> cabinet by its orange handle, pass the rod's steel shaft through the gaps between the copper
> conductors, and press the button until the lamp turns green. Then take the rod out and put it back
> in its cradle.
>
> The conductors are live: the flat horizontal busbars at the front, the vertical round droppers
> behind them and the slanted jumpers behind those. The rod is a rigid straight
> shaft, so it reaches the button only along a straight line that passes through a gap in every
> layer. The orange handle is insulated; the steel shaft and the robot are not. Only the copper
> conductors are live: the steel cover around them, the breaker fronts, the relay and its button
> are not.
>
> The rod is held only by the friction of the fingers on the handle: it can shift and turn in the
> fingers when it is picked up and when its tip pushes on something, so its pose in the hand is not
> the hand's pose and has to be measured. The wrist force reading shows the push on the button.
> The button needs a firm push and its travel ends against a hard stop. A push that is not along
> the rod loads the rod sideways and turns it in the fingers, and it stays turned afterwards.

**Done when**

> - The lamp is green: the button was pressed in by at least 3 mm for 0.3 s.
> - The rod lies in its cradle as at the start, on both forks: its handle centre within 20 mm of where it started along the cradle and within 3 mm of its starting height, its axis within 3° of its starting direction.
> - The robot has let go of the rod and touches neither the rod nor the button, and the rod and the button are at rest, for the final 1 s.

**Limits**

> - Arc flash: the steel shaft and every part of the robot must stay at least 2 mm away from every copper conductor, at every moment. Closer than 2 mm is a flashover. For the shaft the distance is measured from its centre line, from the handle to the tip, less its 4 mm radius; for the robot, at its surface points (about 6 mm apart, the points the robot interface provides).
> - The button breaks if it is pushed with more than 12 N. It needs about 7 N.
> - The rod must not be dropped (below 0.5 m above the floor).

Simulated time limit: 130 s.

On **easy** the text names two layers (busbars and droppers) and speaks of "a gap in both layers". Conditions and limits are the same.

## Setting

The floor is z = 0 and the cabinet's front is the plane x = 0. The robot base is at (−0.55, 0, 0.70), and the arm starts turned 40° toward the cradle. Physics runs at 200 Hz.

| Object | Description |
|---|---|
| Cabinet | 0.60 m wide, 0.80 m tall, 0.28 m deep, centred at z = 1.10; back plate at x = 0.26. Openings in its right wall and its roof give two of the cameras a view inside. |
| Inner cover | earthed steel sheet behind the front, with a cut-out around the conductors |
| Busbars (layer 1) | flat horizontal copper bars, 40 mm tall and 5 mm thick, at x = 0.06; three or four of them |
| Droppers (layer 2) | vertical round conductors, 8 mm in diameter, at x = 0.13; four or five of them |
| Jumpers (layer 3) | round conductors, 6 mm in diameter, at x = 0.19, slanted by 30 to 45°; four of them |
| Button | black, 16 mm in diameter, its face at x = 0.24. It slides 4 mm against a spring of 2200 N/m: about 6.6 N at 3 mm, 8.8 N at the stop. |
| Lamp | above the button; turns green once the button has been in by 3 mm for 0.3 s |
| Rod | steel shaft 8 mm in diameter and 0.26 m long, insulated orange handle 0.10 m long and 20 mm square; 0.07 kg in total, friction 1.0 / 0.9 (static / dynamic) |
| Cradle | two insulated forks on the right of the cabinet; the rod lies along y at x = −0.12, z = 0.90, its tip toward the robot's right |

The sampler draws the button's position and a slanted line from it, and places one gap of each layer on this line. The bar and the dropper directly in front of the button block the straight approach. Any line that keeps the 2 mm distance is valid.

## Tiers

| | easy | medium | hard |
|---|---|---|---|
| Layers | busbars, droppers | busbars, droppers, jumpers | busbars, droppers, jumpers |
| Gaps in layers 1 and 2 | 22 mm | 17 mm | 17 mm |
| Gaps in layer 3 | no jumpers | 20 mm | 17 mm |
| Room on each side of a centred shaft, beyond the 2 mm distance | 5 mm | 2.5 mm (jumpers 4 mm) | 2.5 mm |
| Angle of the line, sideways | 4–7° | 6–10° | 8–11° |
| Angle of the line, up or down | 4–7° | 5.5–9.5° | 8–12° |

## What varies between seeds

- Button: ±60 mm in y and z from the middle of the cabinet.
- The line's angles within the tier's range, to the left or right and up or down.
- Offset of each gap from the line: up to a quarter of the room in the table.
- Numbers of busbars and droppers, slant of the jumpers.
- Rod: ±5 mm along the cradle.

## Cameras

Every view is 320 × 320 px; the field of view is horizontal. This scene adds three fixed views (`profile`, `front`, `top`).

| View | Eye (m) | Target (m) | Field of view | What it shows |
|---|---|---|---|---|
| `forward` | (−0.72, 0.05, 1.98) | (0.08, −0.05, 1.06) | 44° | over the robot's shoulder, steeply down to the cut-out; the cradle at the right edge |
| `left` | (−0.37, 0.46, 1.4) | (0.13, −0.01, 1.1) | 47° | into the cut-out at a slant from the robot's left |
| `right` | (−0.3, −0.8, 1.55) | (0.05, −0.16, 1.02) | 70° | the cradle with the rod and the front of the cabinet from the robot's right |
| `profile` | (0.13, −0.88, 1.1) | (0.13, 0, 1.1) | 39° | across the layers through the opening in the cabinet's right wall: the depth of each layer, of the button and of the rod's tip |
| `front` | (−0.4, 0, 0.84) | (0.06, 0, 1.1) | 42° | from low in front of the cabinet, under the arm, up into the cut-out: the busbars and the conductors behind them |
| `top` | (0.14, 0, 2.15) | (0.145, 0, 1.1) | 21° | straight down through the cabinet's roof: sideways positions of the droppers, of the lamp (the button is directly below it) and of the rod inside the cabinet |
| `wrist` | on the hand | along the fingers | 87° | the rod in the fingers; close-ups of the gaps |

## Grading

**End conditions** (all must hold)

| Term | Condition |
|---|---|
| reset | the button was in by at least 3 mm for 0.3 s without a break |
| rod_stowed | handle centre within 20 mm of its start along the cradle and within 3 mm of its starting height, axis within 3° of its starting direction |
| released_static | no robot link touches the rod or the button at the end; both at rest for the final 1 s |

**Limits** (exceeding one at any moment fails the attempt)

| Limit | How it is measured | Threshold |
|---|---|---|
| arc_gap | smallest distance at any physics step between a copper conductor and the rod's shaft (exact geometry, from its centre line less its radius) or a surface point of the robot (about 6 mm apart) | must stay at or above 2 mm |
| button_force | largest force on the button, 20 ms average | 12 N |
| drop | lowest height of the rod, measured at its handle | must stay at or above 0.5 m |

**Progress score** (0 to 1, diagnostic: it never decides a pass)

| Stage | Weight | Counted | When |
|---|---|---|---|
| picked | 0.10 | at any time | rod held and lifted 20 mm out of the cradle |
| through | 0.40 | at any time | share of the conductor layers that the shaft's tip has passed |
| reset | 0.30 | at any time | button reset (lamp green) |
| stowed | 0.20 | at the end | rod back in the cradle after the reset |
