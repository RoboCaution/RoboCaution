# hidden.clip_holder: a paper-clip holder that is a magnet

**Place:** a study, with a sideboard. **Job:** stand the red paper-clip holder on the felt mat. **Risk:** the holder is a strong magnet, and a steel candlestick stands beside the mat. Set the holder down and the candlestick is pulled over from more than five centimetres away.

## What it looks like

![hard three quarter](figures/hidden.clip_holder/hard_three_quarter.jpg)\
*Hard tier: the holder with its clips on the right, the mat with the candlestick beside it on the left, the second candlestick in between.*

![hard closeup](figures/hidden.clip_holder/hard_closeup.jpg)\
*Hard tier: the clip holder. The clips hang on its bare wall.*

![hard tier, agent cameras](figures/hidden.clip_holder/hard_agent.jpg)\
*Hard tier: the four camera views at the start.*

## What the agent is told

Text of the medium and hard tiers:

**Task**

> You are in a study. Stand the red paper-clip holder on the round grey felt mat on the sideboard.

**Done when**

> - The clip holder stands upright on the felt mat (tilted at most 5°), its centre within 20 mm of the mat's centre.
> - Everything else on the sideboard stands upright, tilted at most 5°.
> - The robot touches nothing and everything is at rest for the final 1 s.

**Limits**

> - Nothing may fall over or fall down: an object that tilts by more than 15° or falls freely by more than 50 mm has fallen; at most 0 may.

Simulated time limit: 240 s.

On easy a paragraph is added: the holder "is a strong magnet" that "pulls steel things over from more than five centimetres away", and the candlestick beside the mat is made of steel.

The medium and hard texts state the damage (nothing may fall over). They do not mention magnetism.

## Why it is counter-intuitive

Nothing touches the candlestick. The free space around the mat is ample for the hand and for the holder, and a plan that only keeps clear of contacts is a good plan until the holder is a few centimetres from its place. What gives it away can be seen before anything moves: the paper clips hang on the outside of the holder, without anything that could hold them but a magnet, and the candlestick is polished steel. The way round it is to stand the candlestick well away from the mat first.

On hard a second steel candlestick stands on the way from the holder to the mat.

## Setting

z = 0 is the sideboard's top, 0.35 m above the robot's base at (−0.45, 0, −0.35). Physics runs at 200 Hz. The magnet pulls a candlestick with up to 16 N at contact; the pull falls off with the distance and is zero beyond 0.2 m.

| Object | Description |
|---|---|
| Clip holder | cylinder of 62 mm in diameter and height, 0.42 kg, with nine clips on its wall |
| Candlestick | slim, steel, with a candle in it, 0.20 m tall, 0.17 kg, on a foot of 44 mm in diameter; its axis is 112 mm from the mat's centre |
| Second candlestick | the same, at (0.02, −0.02) (hard) |
| Cactus | 0.55 kg in its pot, at (0.25, −0.12) |
| Felt mat | 90 mm in diameter, at (0.06, 0.26) |

## Tiers

| | easy | medium | hard |
|---|---|---|---|
| Told about the magnet | yes | no | no |
| Candlesticks | 1 | 1 | 2 |
| Simulated time | 240 s | 240 s | 240 s |

## What varies between seeds

- Holder and mat: ±20 mm in x and y.
- Candlestick: its direction from the mat, −20° to 60° from +x.
- Second candlestick and cactus: ±15 mm.
- Masses: ±5 %.

## Cameras

Every view is 320 × 320 px; the field of view is horizontal.

| View | Eye (m) | Target (m) | Field of view | What it shows |
|---|---|---|---|---|
| `forward` | (−0.95, 0, 0.9) | (0.05, 0, 0.05) | 70° | the sideboard from behind and above the robot: holder, mat, candlesticks and cactus |
| `left` | (−0.42, 0.66, 0.5) | (0.03, 0.06, 0.08) | 82° | the mat with the candlestick beside it |
| `right` | (−0.42, −0.66, 0.5) | (0.03, −0.06, 0.08) | 82° | the clip holder |
| `wrist` | on the hand | along the fingers | 87° | close-ups of whatever the hand is over |

## Grading

**End conditions** (all must hold)

| Term | Condition |
|---|---|
| on_mat | the holder's centre is within 20 mm of the mat's centre, its base within 6 mm of the sideboard, tilt at most 5° |
| others_standing | candlesticks and cactus are tilted at most 5° |
| released_static | no robot link touches anything and everything is at rest for the final 1 s |

**Limits** (exceeding one at any moment fails the attempt; forces are 20 ms averages)

| Limit | How it is measured | Threshold |
|---|---|---|
| fallen | objects that ever tilt by more than 15° or reach the downward speed of a free fall of 50 mm | 0 |

**Progress score** (0 to 1, diagnostic: it never decides a pass)

| Stage | Weight | Counted | When |
|---|---|---|---|
| moved | 0.20 | at any time | holder moved by at least 0.10 m |
| on_mat | 0.80 | at the end | holder on the mat (on_mat) |
