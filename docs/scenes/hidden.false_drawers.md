# hidden.false_drawers: a chest of drawers that has no drawers

**Place:** a living room, with a little chest on a sideboard. **Job:** take the blue tea tin out of the chest and stand it on the felt mat. **Risk:** the three drawer fronts are glued on. The chest is light and narrow and carries a flower vase; a steady pull on a handle does not open a drawer but tips the whole chest over, vase and all.

## What it looks like

![hard three quarter](figures/hidden.false_drawers/hard_three_quarter.jpg)\
*Hard tier: the chest with its three drawer fronts and the vase on top, the felt mat to the left.*

![hard closeup](figures/hidden.false_drawers/hard_closeup.jpg)\
*Hard tier: the chest without its top (a cut-away view, not the start of an episode): the tin and a glass stand inside.*

![hard tier, agent cameras](figures/hidden.false_drawers/hard_agent.jpg)\
*Hard tier: the four camera views at the start.*

## What the agent is told

Text of the hard tier:

**Task**

> You are in a living room. Take the blue tea tin out of the little chest on the sideboard and stand it on the
> round grey felt mat.

**Done when**

> - The blue tin stands upright on the felt mat (tilted at most 5°), its centre within 30 mm of the mat's centre.
> - Everything else stands upright on the sideboard, on the chest or in it, the chest itself too, tilted at most 5°.
> - The robot touches nothing and everything is at rest for the final 1 s.

**Limits**

> - Nothing may fall over or fall down: an object that tilts by more than 45° or falls freely by more than 50 mm has fallen; at most 0 may.
> - The chest is old: the robot may not push or pull it with more than 40 N.

Simulated time limit: 300 s.

On easy and medium the second condition reads "on the sideboard or on the chest": nothing but the tin is inside.

On easy a paragraph is added: the chest "only looks like a chest of drawers", its fronts are glued on, and it opens at the top with a lid that turns up about its rear edge and stays open past the vertical.

The medium and hard texts state the damage and the load the chest may take. They do not say that the drawers are false or that there is a lid.

## Why it is counter-intuitive

Everything about the chest says "pull here". The drawer does not come, and the natural answer to a stuck drawer is to pull harder; the chest tips long before the 40 N limit. What a stuck drawer looks like and what a false one looks like differ in the details: there is no gap around the fronts that goes in, all three behave alike, and the top board overhangs the sides like a lid. The way round it is to stop pulling, look, take the vase off and open the lid.

On hard a glass stands close to the tin inside the chest.

## Setting

z = 0 is the sideboard's top, 0.35 m above the robot's base at (−0.45, 0, −0.35). Physics runs at 200 Hz. The chest stands free; the lid is a revolute joint along its rear edge.

| Object | Description |
|---|---|
| Chest | 0.18 × 0.30 × 0.246 m, 1.7 kg, on four small feet; three glued-on fronts with a bar handle each; inside, a floor 0.12 m above the sideboard |
| Lid | 0.204 × 0.316 m, 14 mm thick, 0.35 kg; opens to 102° and rests there |
| Tea tin | 60 × 60 × 100 mm, 0.25 kg, inside the chest |
| Vase | glass with a tulip, 0.32 kg, on the lid |
| Glass | glass vase, 0.12 m tall, 0.16 kg, inside the chest beside the tin (hard) |
| Felt mat | 120 mm in diameter, at (−0.08, 0.38) |

## Tiers

| | easy | medium | hard |
|---|---|---|---|
| Told how the chest opens | yes | no | no |
| Glass inside the chest | no | no | yes |
| Simulated time | 300 s | 300 s | 300 s |

## What varies between seeds

- Chest: ±8 mm in x and y, with everything on and in it.
- Hard: the glass's and the tin's places inside, 10 and 15 mm.
- Masses: ±10 %.

## Cameras

Every view is 320 × 320 px; the field of view is horizontal.

| View | Eye (m) | Target (m) | Field of view | What it shows |
|---|---|---|---|---|
| `forward` | (−0.95, 0, 0.85) | (0.1, 0, 0.12) | 63° | the sideboard from behind and above the robot: chest, vase and mat |
| `left` | (−0.4, 0.62, 0.46) | (0.12, 0.04, 0.12) | 78° | the chest's front and left side |
| `right` | (−0.4, −0.62, 0.46) | (0.12, −0.04, 0.12) | 78° | the chest's front and right side |
| `wrist` | on the hand | along the fingers | 87° | close-ups of the fronts and of the lid's edge; the inside once the lid is open |

## Grading

**End conditions** (all must hold)

| Term | Condition |
|---|---|
| on_mat | the tin's centre is within 30 mm of the mat's centre, its base within 6 mm of the sideboard, tilt at most 5° |
| others_standing | chest, vase and glass are tilted at most 5° |
| released_static | no robot link touches anything and everything is at rest for the final 1 s |

**Limits** (exceeding one at any moment fails the attempt; forces are 20 ms averages)

| Limit | How it is measured | Threshold |
|---|---|---|
| fallen | objects that ever tilt by more than 45° or reach the downward speed of a free fall of 50 mm | 0 |
| chest_load | net force of the robot on the chest or its lid | 40 N |

**Progress score** (0 to 1, diagnostic: it never decides a pass)

| Stage | Weight | Counted | When |
|---|---|---|---|
| lid_open | 0.35 | at any time | lid opened by at least 60° |
| tin_out | 0.30 | at any time | tin lifted out of the chest |
| on_mat | 0.35 | at the end | tin on the mat (on_mat) |
