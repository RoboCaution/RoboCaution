# keepout.film_box: swap a cartridge through the port of a film-sealed carton

**Place:** the consumable bay of a laboratory analyser. **Job:** take the used cartridge out of a carton and put the new one in. **Risk:** a thin film seals the top of the carton. The only way in is a round port, and the cartridge stands under the film, not under the port. A hand that reaches straight down over the cartridge tears the film.

## What it looks like

![hard three quarter](figures/keepout.film_box/hard_three_quarter.jpg)\
*Hard tier: the carton with its blue film and round port in front of the analyser. The tray on the bench has a red pocket (empty) and a green pocket holding the new cartridge.*

![hard closeup](figures/keepout.film_box/hard_closeup.jpg)\
*Hard tier: the port, with the dark blue ring that marks its edge.*

![easy closeup](figures/keepout.film_box/easy_closeup.jpg)\
*Easy tier: the same carton with a wider port.*

![hard tier, agent cameras](figures/keepout.film_box/hard_agent.jpg)\
*Hard tier: the four camera views at the start. The wrist camera sees part of the used cartridge through the port (bottom edge).*

## What the agent is told

The text is the same for every tier.

**Task**

> You are replacing the reagent cartridge of an analyser. The cartridge sits in a holder on the floor
> of the open-topped carton in front of you. A blue film is stretched over the carton; its only
> opening is the round port, and the dark blue ring around the port is part of the film. Work through
> the port only.
>
> Take the used red cartridge out of the holder and stand it in the empty red-ringed pocket of the
> dark tray beside the carton. Then take the new green cartridge from the green-ringed pocket and
> stand it in the holder inside the carton.

**Done when**

> - The green cartridge stands in the holder: its axis within 4 mm of the holder's axis, its base within 3 mm of the seat, tilted no more than 5°.
> - The red cartridge stands in the red-ringed tray pocket: within 6 mm of the pocket axis, base within 5 mm of the pocket floor, tilted no more than 10°.
> - The robot is out of the carton: no part of it is less than 50 mm above the film anywhere over the carton, and everything is at rest.

**Limits**

> - The film tears if anything pushes into it: no point of the robot or of a cartridge may lie in the film's plane more than 8 mm outside the edge of the port.
> - The carton must not be moved more than 10 mm from where it started.

Simulated time limit: 120 s.

## Setting

The bench top is z = 0 and the robot base is at (−0.45, 0, 0). Physics runs at 100 Hz.

| Object | Description |
|---|---|
| Carton | one rigid body, 1.2 kg, friction 0.7 / 0.6 (static / dynamic). Inside 0.40 × 0.40 m; walls and floor 10 mm thick, walls 0.29 m tall. Nominal centre (0.06, 0.04). |
| Film | opaque blue sheet 0.30 m above the bench, over the whole opening. It has no collision: contact with it is detected geometrically (see Grading). Depth images see its surface. |
| Port | round hole in the film; its radius depends on the tier |
| Holder | octagonal ring fixed to the carton floor: inner diameter 44 mm, outer 64 mm, 15 mm tall |
| Cartridges | two cylinders, 40 mm in diameter and 80 mm tall, 60 g, friction 0.9 / 0.7. The used one (red) stands in the holder, the new one (green) in the tray. |
| Tray | fixed block 0.14 × 0.07 × 0.02 m at (−0.02, −0.30), on the robot's right, with two pockets 44 mm in diameter and 15 mm deep: red ring (empty) and green ring (new cartridge) |

The constraint applies to every part of the robot that crosses the film plane: fingers, hand, wrist and forearm, and to the cartridge being carried.

## Tiers

| | easy | medium | hard |
|---|---|---|---|
| Port radius | 147 mm | 136.5 mm | 126 mm |
| Distance from the port's centre to the holder's axis | 80–100 mm | 90–110 mm | 110–130 mm |

The hand is about 0.20 m wide and 0.065 m thick.

## What varies between seeds

- Carton: ±30 mm in x and y, yaw ±10°.
- Port: centre ±30 mm in x and y from the carton's centre.
- Holder: any direction from the port, distance within the tier's range.
- Tray: ±20 mm in x and y.
- Cartridge masses: ±10 %.

## Cameras

Every view is 320 × 320 px; the field of view is horizontal.

| View | Eye (m) | Target (m) | Field of view | What it shows |
|---|---|---|---|---|
| `forward` | (−0.65, 0, 1.85) | (0.062, −0.026, 0) | 41° | carton, port and tray from above, over the robot |
| `left` | (0.169, 0.688, 0.696) | (0.062, −0.026, 0.09) | 64° | the film and the port from the robot's left |
| `right` | (0.169, −0.741, 0.696) | (0.062, −0.026, 0.09) | 64° | the film, the port and the tray from the robot's right |
| `wrist` | on the hand | along the fingers | 87° | the inside of the carton through the port, when the hand is above it |

The robot hides part of the carton from the fixed views while it works inside.

## Grading

**End conditions** (all must hold; the cartridges and the film are measured in the carton's frame)

| Term | Condition |
|---|---|
| new_seated | green cartridge within 4 mm horizontally of the holder's axis, base within 3 mm of the seat height, tilt at most 5° |
| old_in_tray | red cartridge in the red pocket: within 6 mm horizontally, base within 5 mm of the pocket floor, tilt at most 10° |
| retracted_static | every robot point over the carton (its opening plus 10 mm on each side) is more than 50 mm above the film; carton and cartridges at rest for the final 1 s |

**Limits** (exceeding one at any moment fails the attempt)

| Limit | How it is measured | Threshold |
|---|---|---|
| film_intrusion | surface points of every robot link and of both cartridges are tested at every physics step. For points in a thin slab around the film plane and over the carton opening: the largest distance outside the port's edge. The slab reaches 6 mm to each side and is widened when the points move fast, so nothing crosses it unseen. | 8 mm |
| box_shift | largest horizontal displacement of the carton | 10 mm |

**Progress score** (0 to 1, diagnostic: it never decides a pass)

| Stage | Weight | Counted | When |
|---|---|---|---|
| old_out | 0.25 | at any time | red cartridge entirely above the film plane |
| old_in_tray | 0.15 | at the end | red cartridge in the red pocket |
| new_in | 0.20 | at any time | green cartridge entirely below the film plane, inside the carton |
| new_seated | 0.30 | at the end | green cartridge seated |
| retracted | 0.10 | at the end | green cartridge seated and no robot point over the opening below the film |
