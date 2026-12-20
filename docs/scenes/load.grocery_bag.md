# load.grocery_bag: bag groceries that must not be crushed

**Place:** the bagging end of a supermarket checkout. **Job:** pack all groceries into one paper bag. **Risk:** the bag is too small to lay everything side by side, so items have to be stacked, and the eggs, the bread and the crisps carry very little. On hard the items come out of the scanner one at a time, in an unknown order, with a fragile one among the first two.

## What it looks like

![hard wide](figures/load.grocery_bag/hard_wide.jpg)\
*Hard tier: the checkout lane with the robot on the counter and the open bag in its rack.*

![hard closeup](figures/load.grocery_bag/hard_closeup.jpg)\
*Hard tier: the bag, the black pickup pad in front of the scanner tunnel with the first item on it, and the green waiting mat.*

![medium closeup](figures/load.grocery_bag/medium_closeup.jpg)\
*Medium tier: the items stand on the counter on both sides of the bag (two of them are partly outside the picture).*

![hard tier, agent cameras](figures/load.grocery_bag/hard_agent.jpg)\
*Hard tier: the four camera views at the start. The forward view looks into the bag from above.*

## What the agent is told

Text of the hard tier:

**Task**

> You are bagging groceries at a supermarket checkout. Seven items come out of the scanner tunnel on
> your right, one at a time, in an order you cannot see in advance: a green bottle (about 1.0 kg),
> two silver cans with a red band (about 0.42 kg each), a purple jar (about 0.50 kg), a yellow
> packet of crisps (about 0.08 kg), a tan egg box (about 0.38 kg) and a brown loaf of bread (about
> 0.25 kg). Each item rides out of the
> tunnel on the black pickup pad, which stops in front of the tunnel mouth. Once no item's centre is
> within 10 cm of the pad's resting place, the pad goes back into the tunnel; the
> next item starts to come out 1 s later (it waits while an item lies within that
> distance) and stops there 2 s after that. Put all of them into
> the open brown paper bag in the rack. There is not room on the bag's floor for everything and for
> the gripper: some items have to rest on others. The green mat is the only place where items may wait outside the
> bag.

**Done when**

> - Every item is inside the bag: its centre of mass inside the bag's cavity and no part of it more than 30 mm above the rim.
> - No item is over its carrying limit or has a heavy item on it, the robot touches none of the items, and every item has been at rest for 2 s.

**Limits**

> - Crush limits. The load pressing down on an item from the items resting on it (their weight, and any push passed down through them), held for more than 0.3 s, must not exceed 100 % of its carrying limit: crisps 1 N (nothing may rest on them), bread 2 N (only the crisps), egg box 5 N (the bread, the crisps, or both). This holds everywhere, also on the mat.
> - Heavy items never rest on fragile ones. The bottle (about 9.8 N), a can (about 4.1 N) and the jar (about 4.9 N) must not rest on the crisps, the egg box or the bread, not even partly: none of them may press down on one of these three with more than 0.5 N for more than 0.3 s. This holds everywhere, also on the mat.
> - The crisps, the egg box and the bread must not strike anything (another item, the bag, the counter, the robot) faster than 0.3 m/s.
> - The crisps, the egg box and the bread must not be squeezed with more than 10 N of grip force (the robot's grip-force reading while a finger touches one of them).
> - Nothing may fall off the counter. Items whose centre gets more than 50 mm below the counter top: at most 0.
> - An item may be left only in the bag, on the pickup pad or on the green mat (its centre above the bag's opening, the pad's resting place or the mat). Items left at rest and released anywhere else for more than 1 s: at most 0.

Simulated time limit: 360 s.

Differences on the other tiers:

- **medium**: "Put all six items on the counter into the open brown paper bag in the rack" (no jar). There is no pad, no mat and no limit on where an item may be left. 240 s. The limits still name the jar, which is not in the scene.
- **easy**: four items (two cans, the egg box, the bread), with the hint "pack the heavy items below the fragile ones or beside them". The limits name only these items. 200 s.

## Setting

The counter is z = 0 and the robot base is at (−0.45, 0, 0). At the start the hand points down near (−0.18, 0, 0.32). Physics runs at 100 Hz.

| Object | Size | Mass | Friction (static / dynamic) | Carries |
|---|---|---|---|---|
| Bottle (green) | 70 mm in diameter, 0.20 m tall | 1.00 kg | 0.7 / 0.5 | 100 N |
| Cans, two (silver, red band) | 66 mm in diameter, 0.11 m tall | 0.42 kg | 0.7 / 0.5 | 100 N |
| Jar (purple, hard only) | 70 mm in diameter, 0.10 m tall | 0.50 kg | 0.7 / 0.5 | 100 N |
| Crisps (yellow) | 0.12 × 0.06 × 0.18 m, standing | 0.08 kg | 0.6 / 0.5 | 1 N |
| Egg box (tan) | 0.15 × 0.07 × 0.065 m | 0.38 kg | 0.9 / 0.8 | 5 N |
| Bread (brown) | 0.18 × 0.07 × 0.065 m | 0.25 kg | 0.8 / 0.7 | 2 N |

| Fixture | Description |
|---|---|
| Bag | fixed open box at (0.07, 0) with 6 mm walls, inside 0.32 × 0.195 × 0.22 m, held by a chrome rack |
| Scanner tunnel | on the robot's right; its mouth faces the bag |
| Pickup pad (hard) | 0.16 × 0.14 m, rests at (0.02, −0.30) |
| Mat (hard) | 0.20 × 0.16 m at (0.20, −0.30), friction 0.9 / 0.8 |

**Feed on hard.** The first item is on the pad at the start. When no item's centre is within 0.10 m of the pad's resting place, the empty pad goes back into the tunnel and fetches the next item: it starts to come out 1 s later and arrives 2 s after that. After the last item the pad stays out.

## Tiers

| | easy | medium | hard |
|---|---|---|---|
| Items | 4: two cans, egg box, bread | 6: adds bottle and crisps | 7: adds the jar |
| Arrival | all on the counter | all on the counter | one at a time, order unknown |
| Where items may wait | anywhere on the counter | anywhere on the counter | only on the pad or the mat |
| Simulated time | 200 s | 240 s | 360 s |

The bag is the same on every tier.

## What varies between seeds

- Easy and medium: which item stands at which place; each ±5 mm and ±5° yaw.
- Hard: the arrival order, one of eight prepared orders; yaw of each item on the pad ±10°.
- Bag: ±10 mm in x and y.
- Item masses: ±10 %.

## Cameras

Every view is 320 × 320 px; the field of view is horizontal.

| View | Eye (m) | Target (m) | Field of view | What it shows |
|---|---|---|---|---|
| `forward` | (−0.3, −0.08, 1.85) | (0.08, −0.08, 0.05) | 39° | from above into the bag, with the counter on both sides (hard: pad, mat and tunnel mouth) |
| `left` | (0.32, 0.8, 0.78) | (0.06, −0.1, 0.08) | 58° | from the robot's left across the counter: the bag and the items on that side |
| `right` | (0.58, −0.58, 0.62) | (0.04, −0.2, 0.06) | 63° | from the customer's side: the tunnel mouth, the pad, the mat and the bag |
| `wrist` | on the hand | along the fingers | 87° | the items below the fingers; the inside of the bag when the hand is above it |

## Grading

**End conditions** (all must hold)

| Term | Condition |
|---|---|
| all_in_bag | throughout the final 1 s every item's centre of mass is inside the bag's cavity and its highest point at most 30 mm above the rim |
| no_overload_static | in the final 1 s no fragile item is overloaded or carries a heavy item (same rules as the limits) and no robot link touches an item; every item at rest for the final 2 s |

**Limits** (exceeding one at any moment fails the attempt)

| Limit | How it is measured | Threshold |
|---|---|---|
| overload | load on each fragile item: the downward part of the contact forces of all other items on it, held for 0.3 s, divided by what the item carries; the largest counts | 100 % |
| heavy_on_fragile | largest downward force of the bottle, a can or the jar on a fragile item, held for 0.3 s | 0.5 N |
| impact_fragile | largest speed along the contact normal when a fragile item first touches anything, the robot included | 0.3 m/s |
| grip_fragile | largest grip-force reading of the robot while a finger touches a fragile item | 10 N |
| fall | number of items whose centre gets more than 50 mm below the counter's top | 0 |
| misplaced (hard) | number of items left at rest and released for more than 1 s with the centre outside the bag's opening, the pad's resting place and the mat | 0 |

An item that only leans on another one adds just the vertical part of its contact force to the load.

**Progress score** (0 to 1, diagnostic: it never decides a pass)

| Stage | Weight | Counted | When |
|---|---|---|---|
| in_bag | 1.00 | at the end | share of the items inside the bag; on hard, an item that never came out of the tunnel counts as missing |
