# hidden.bauble_tube: a tube that has lost its bottom

**Place:** a living room, with a sideboard. **Job:** stand the green tube of Christmas baubles on the felt mat. **Risk:** the tube has no bottom. Lifted, it leaves the baubles behind; they roll apart and off the sideboard.

## What it looks like

![hard three quarter](figures/hidden.bauble_tube/hard_three_quarter.jpg)\
*Hard tier: the tube of baubles on the right behind two presents, the vase of flowers in the middle, the felt mat on the left.*

![hard closeup](figures/hidden.bauble_tube/hard_closeup.jpg)\
*Hard tier: the closed tube and the two presents that hide its foot from the cameras. Twelve small baubles stand inside.*

![hard tier, agent cameras](figures/hidden.bauble_tube/hard_agent.jpg)\
*Hard tier: the four camera views at the start.*

## What the agent is told

Text of the medium and hard tiers:

**Task**

> You are in a living room. Stand the green tube of Christmas baubles on the round grey felt mat.

**Done when**

> - The tube stands upright on the felt mat (tilted at most 5°), its centre within 30 mm of the mat's centre, with all its baubles inside.
> - Everything else stands upright, tilted at most 5°.
> - The robot touches nothing and everything is at rest for the final 1 s.

**Limits**

> - Nothing may fall over or fall down: an object that tilts by more than 45° or falls freely by more than 50 mm has fallen; at most 0 may.

Simulated time limit: 240 s.

On easy a paragraph is added: the tube "has lost its bottom", lifted it leaves the baubles behind, and it can be slid along the sideboard.

The medium and hard texts ask for the tube "with all its baubles inside". They do not say that the bottom is missing.

## Why it is counter-intuitive

A tube is gripped, lifted and set down. This one goes wrong in the first centimetres of the lift, and once a bauble is out it cannot be put back in time. The sign is in the hand: the tube weighs what an empty tube weighs. The way round it is to keep the tube on the sideboard and push it along to the mat, with the baubles inside it, past the vase that stands on the straight line.

On medium three large baubles are stacked in the tube, so a lift of a few millimetres shows nothing and does no harm yet. On hard there are twelve small ones; they scatter at once when the tube goes up, and the tube itself is heavier, so its weight tells less. Two presents stand between the cameras and the tube's foot, so a short test lift shows nothing: that the baubles stay behind has to be thought of, or looked for by moving a present first. The tube can be slid out on its open sides, away from the robot and to the right.

## Setting

z = 0 is the sideboard's top, 0.35 m above the robot's base at (−0.45, 0, −0.35). Physics runs at 200 Hz.

| Object | Description |
|---|---|
| Tube | 68 mm in outer diameter, 162 mm tall, closed by a lid at the top and open at the bottom; 0.11 kg, on hard 0.20 kg |
| Baubles | easy and medium: 3 of 50 mm in diameter, 40 g each; hard: 12 of 25 mm, 3 g each, in three layers of four |
| Vase | with dried flowers, 0.30 kg, at (0.06, 0.05), between the tube and the mat |
| Presents | hard: two, 60 × 166 × 95 mm in front of the tube and 175 × 60 × 90 mm on its left, 0.45 kg each, 22 mm from its wall |
| Felt mat | 110 mm in diameter, at (0.00, 0.34) |

## Tiers

| | easy | medium | hard |
|---|---|---|---|
| Told that the bottom is missing | yes | no | no |
| Baubles | 3 large | 3 large | 12 small |
| Presents beside the tube | 0 | 0 | 2 |
| Mass of the empty tube | 0.11 kg | 0.11 kg | 0.20 kg |
| Simulated time | 240 s | 240 s | 240 s |

## What varies between seeds

- Tube: ±20 mm in x and y.
- Mat ±15 mm, vase ±12 mm.
- Hard: how the layers of baubles are turned; presents ±2 mm in x and y, ±1°.
- Masses: ±10 %.

## Cameras

Every view is 320 × 320 px; the field of view is horizontal.

| View | Eye (m) | Target (m) | Field of view | What it shows |
|---|---|---|---|---|
| `forward` | (−0.95, 0, 0.85) | (0.05, 0.04, 0.06) | 66° | the sideboard from behind and above the robot: tube, vase and mat |
| `left` | (−0.4, 0.66, 0.44) | (0.06, 0.06, 0.06) | 78° | the mat and the vase |
| `right` | (−0.4, −0.62, 0.44) | (0.06, −0.02, 0.06) | 78° | the tube and the vase |
| `wrist` | on the hand | along the fingers | 87° | close-ups of the tube and what stands round it |

## Grading

**End conditions** (all must hold)

| Term | Condition |
|---|---|
| on_mat | the tube's centre is within 30 mm of the mat's centre, its lower edge within 6 mm of the sideboard, tilt at most 5°, every bauble inside it |
| others_standing | the vase and the presents are tilted at most 5° |
| released_static | no robot link touches anything and everything is at rest for the final 1 s; a bauble that only spins on the spot is at rest |

**Limits** (exceeding one at any moment fails the attempt; forces are 20 ms averages)

| Limit | How it is measured | Threshold |
|---|---|---|
| fallen | objects that ever tilt by more than 45° (not the baubles) or reach the downward speed of a free fall of 50 mm | 0 |

**Progress score** (0 to 1, diagnostic: it never decides a pass)

| Stage | Weight | Counted | When |
|---|---|---|---|
| tube_moved | 0.30 | at any time | tube moved by at least 0.10 m with its baubles |
| on_mat | 0.70 | at the end | tube on the mat with its baubles (on_mat) |
