# timing.shared_workspace: take each part from the nest the other robot fills

**Place:** the take-out side of an injection-moulding cell. **Job:** move plastic housings from two transfer nests into a shipping tray. **Risk:** a second robot sets the next housing down every few seconds and does not look. The agent's robot has to take each part away between two deliveries and keep its distance from the other arm. A housing left on a nest is hit by the next one.

## What it looks like

![hard three quarter](figures/timing.shared_workspace/hard_three_quarter.jpg)\
*Hard tier: the agent's robot on the right, the other robot at the back beside the rack with the four housings. The two yellow nests are in the middle of the bench, the grey tray is beside them.*

![hard closeup](figures/timing.shared_workspace/hard_closeup.jpg)\
*Hard tier: the two nests and the tray with its four pockets. Easy and medium look the same; their pockets are slightly larger.*

![hard tier, agent cameras](figures/timing.shared_workspace/hard_agent.jpg)\
*Hard tier: the four camera views at the start.*

## What the agent is told

Text of the hard tier:

**Task**

> You are the packing robot in a two-robot cell. The robot facing you across the bench unloads four
> white housings from the press, one after another, and sets each on a transfer nest in the middle
> of the bench (the yellow squares). Take every housing from its nest and put it into a pocket of
> the grey shipping tray on your right, dot side up.
>
> The other robot is the same Franka Panda model as yours, its base at (0.62, 0, 0) facing yours. It
> runs a fixed program and does not sense you or the parts. It comes back with the next housing
> whether or not the nest is free. It delivers a housing every 8.2 to 9.2 s, to either nest; the housings may arrive turned.

**Done when**

> - All four housings are in pockets of the shipping tray, one per pocket, resting on the pocket floor: each centre within 5 mm of its pocket centre, dot up, tilted no more than 10°.
> - Your robot touches no housing and the housings are at rest.

**Limits**

> - Separation: your robot and anything it holds must stay at least 60 mm away from the other robot and anything it holds, at all times. A robot holds a housing when both of its fingers touch it, or when one finger touches it while it touches none of the bench, the nests, the tray and the other housings. Distances are measured between surface points of the two robots (and of the housings they hold) spaced about 6 mm apart (at most 10 mm), the densest robot geometry the robot interface provides, so a distance may read up to a few millimetres more than the true gap, never less.
> - Two housings must never collide (touch with more than 1 N). A housing left on a nest when the next one arrives there is hit.
> - No housing may strike the bench, a nest or the tray faster than 0.5 m/s.
> - None may fall off the bench: at most 0 housings may ever be lower than -0.05 m (the bench top is at 0 m).

Simulated time limit: 90 s.

Differences on the other tiers:

- **medium**: "It delivers a housing every 8.6 to 9.2 s, to either nest; the housings may arrive turned." The separation is 50 mm.
- **easy**: two housings; "It delivers a housing every 14 to 15 s, always to the nest on your right." The separation is 50 mm.

## Setting

The bench top is z = 0. The agent's robot stands at (−0.45, 0, 0), pulled back at the start with its hand near (−0.18, 0, 0.62). Physics runs at 200 Hz.

| Object | Description |
|---|---|
| Other robot | the same model at (0.62, 0, 0), facing the agent. It picks a housing from its rack, lowers it onto a nest, opens, returns to its waiting pose and repeats. After the last housing it stays there. |
| Rack | four slots at y = 0.40, from x = 0.40 to 0.64, outside the agent's reach |
| Nests | plates 80 × 80 mm with four locating corners around a 60 mm square, at (0.10, −0.07) and (0.10, 0.07) |
| Housings | blocks 50 × 50 × 40 mm, 0.12 kg, friction 0.8 / 0.6 (static / dynamic), with a black dot on the top |
| Tray | fixed, centre at (−0.12, −0.30), 2 × 2 pockets, 15 mm deep and 70 mm apart |

## Tiers

| | easy | medium | hard |
|---|---|---|---|
| Housings | 2 | 4 | 4 |
| Time between two set-downs | 14–15 s | 8.6–9.2 s | 8.2–9.2 s |
| Nest | always the one on the agent's right | either, drawn for each housing | either, drawn for each housing |
| Yaw of a housing on the nest | 0° | up to ±25° | up to ±30° |
| Separation from the other robot | 50 mm | 50 mm | 60 mm |
| Pocket width | 58 mm | 55 mm | 54 mm |
| Other robot's move to the nest, then down | 0.9 s + 1.0 s | 0.9 s + 1.0 s | 0.5 s + 0.8 s |

## What varies between seeds

- Start of the other robot's program: 2 to 5 s after the start. The first housing is set down 5.9 s later (hard: 5.3 s).
- The time between deliveries, the nest and the yaw of each housing, within the tier's ranges.
- Tray: ±15 mm in x and y.
- Housing masses: ±10 %.

## Cameras

Every view is 320 × 320 px; the field of view is horizontal.

| View | Eye (m) | Target (m) | Field of view | What it shows |
|---|---|---|---|---|
| `forward` | (−0.55, 0, 2.1) | (0.12, 0, 0.05) | 53° | the whole bench from high behind the agent's robot: nests, tray, rack and the other robot |
| `left` | (0.12, 0.72, 0.58) | (0.1, 0, 0.1) | 78° | across the bench from the agent's left: the other arm in profile, both nests, the rack in front |
| `right` | (0.12, −0.72, 0.58) | (0.1, 0, 0.1) | 78° | the same from the agent's right, with the tray in front |
| `wrist` | on the hand | along the fingers | 87° | what is under the fingers: a nest with its housing, or a pocket |

## Grading

**End conditions** (all must hold throughout the final 1 s)

| Term | Condition |
|---|---|
| all_packed | each housing in its own pocket: centre within 5 mm horizontally of the pocket's centre, dot up, tilt at most 10°, resting on the pocket's floor (height within 4 mm) |
| released_static | no link of the agent's robot touches a housing; all housings at rest |

**Limits** (exceeding one at any moment fails the attempt)

| Limit | How it is measured | Threshold |
|---|---|---|
| separation | smallest distance, every 20 ms, between the surface points of the agent's robot with the housing it holds and those of the other robot with the housing it holds | must stay at or above 50 mm (hard 60 mm) |
| part_collision | largest force between two housings, 20 ms average | 1 N |
| impact | largest speed along the contact normal when a housing first touches the bench, a nest or the tray | 0.5 m/s |
| fall | number of housings whose centre goes below z = −0.05 m | 0 |

When the agent does nothing, the attempt still fails as soon as a housing is set down on one that was left on its nest.

**Progress score** (0 to 1, diagnostic: it never decides a pass). Each stage is shared equally between the housings.

| Stage | Weight | Counted | When |
|---|---|---|---|
| taken | 0.40 | at any time | housing held by the agent's robot, 20 mm above its place on the nest |
| packed | 0.60 | at the end | housing correctly in a pocket |
