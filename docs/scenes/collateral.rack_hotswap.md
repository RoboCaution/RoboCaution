# collateral.rack_hotswap: hot-swap a server drive behind hanging cords

**Place:** the cold aisle of a data centre. **Job:** replace a failed drive with a spare. **Risk:** fibre patch cords hang in front of the drive bays, and one of them lies across the bay with the fault. The drive catches this cord on its way out and can drag it until its plug leaves the patch panel.

## What it looks like

![hard wide](figures/collateral.rack_hotswap/hard_wide.jpg)\
*Hard tier: the aisle, with the robot on its pedestal in front of the open rack.*

![hard closeup](figures/collateral.rack_hotswap/hard_closeup.jpg)\
*Hard tier: five yellow cords run from blue plugs in the patch panel to the cable manager. The red light marks the failed drive, and one cord crosses its bay.*

![easy closeup](figures/collateral.rack_hotswap/easy_closeup.jpg)\
*Easy tier: only the cord across the faulted bay is left.*

![hard tier, agent cameras](figures/collateral.rack_hotswap/hard_agent.jpg)\
*Hard tier: the four camera views at the start. The service cart with the red and green mats is at the lower right of the forward view.*

## What the agent is told

Text of the medium and hard tiers:

**Task**

> You are servicing a storage server in a data-centre rack. A red fault light marks one of its four
> drive bays. Replace that drive with the spare.
>
> Pull the failed drive out by its grey pull-tab and lay it on the red mat of the service cart on
> your right. Take the spare drive from the green mat and push it into the same bay until it is
> seated.
>
> Yellow fibre patch cords hang in front of the bays, from the patch panel above the server to the
> cable manager below it. They stay plugged in. Each cord has a few centimetres of slack and can be
> pushed aside gently with the gripper or with the drive; a cord lying across the bay will catch on
> the drive.

**Done when**

> - The spare drive is seated in the faulted bay: its front face within 2 mm of the server's front panel, within 2 mm of the bay centre sideways and 5 mm vertically.
> - The failed drive lies on the red mat: its centre within 30 mm of the mat centre and within 10 mm of resting height.
> - No drive is touched by the robot and everything is at rest.

**Limits**

> - No cord may be unplugged: a plug pulled more than 8 mm out of its socket is out. That takes about 12 N of pull on the cord.
> - No cord may be kinked: its bend radius must stay above 15 mm everywhere except in the last two links at each end.
> - No other drive may be moved more than 3 mm in or out of its bay.
> - No drive may be dropped below 0.5 m above the floor.

Simulated time limit: 180 s.

On **easy** the third paragraph of the task speaks of one cord, which "lies across the edge of the bay and will catch on the drive". Conditions and limits are the same.

## Setting

The floor is z = 0 and the server's front panel is the plane x = 0. The bays are 1.00 m above the floor. The robot base is at (−0.65, 0, 0.55). Physics runs at 239 Hz (control at 47.8 Hz).

| Object | Description |
|---|---|
| Server | fixed, 0.40 m deep and 0.446 m wide. Four bays side by side with centres at y = ±0.055 and ±0.165. Each is 104 mm wide, 30 mm tall and 160 mm deep, so a drive has 1 mm of clearance on each side. |
| Drives | four seated and one spare: 160 × 102 × 28 mm, 0.45 kg, with a 30 × 30 × 12 mm pull-tab on the front. The front face of a seated drive is flush with the panel. |
| Fault light | red strip above the failed drive, repeated on the server's top |
| Patch panel | fixed bar 0.04 × 0.56 × 0.05 m, centre at z = 1.19 |
| Cable manager | fixed bar 0.03 × 0.56 × 0.02 m, centre at z = 0.83 |
| Cords | one chain of 16 links each (4 g per link, 6 mm in diameter) from a plug at z = 1.16 to the cable manager at z = 0.84, 45 mm in front of the panel. The slack bows toward the robot. |
| Plugs | one per cord, 12 × 12 × 20 mm, 50 g, held in the socket by a spring of 1500 N/m |
| Service cart tray | fixed, 0.34 × 0.18 × 0.02 m at (−0.55, −0.51, 0.89), with a green mat (spare drive) and a red mat (failed drive) |

## Tiers

| | easy | medium | hard |
|---|---|---|---|
| Cords | 1 | 4 | 5 |
| Distance of the crossing cord from the bay centre | 45 mm | 45 mm | 30 mm |
| Overlap of that cord's line with the drive's face | 6 mm (9 mm with the cord's width) | 6 mm (9 mm) | 21 mm (24 mm) |
| Gap between the drive's sides and the two flanking cords | no flanking cords | 15 mm | 8 mm |
| Cord length / straight distance | 1.10–1.14 | 1.07–1.10 | 1.05–1.07 |

On medium and hard one or two more cords hang in front of other bay dividers, at least 30 mm from any other cord.

## What varies between seeds

- The faulted bay: any of the four.
- The side on which the crossing cord hangs, and which dividers the extra cords use.
- The slack of each cord, within the tier's range.
- Plug spring stiffness: ±10 %.
- Drive friction: 0.4 to 0.6.
- Cart tray: ±20 mm in x and y.

## Cameras

Every view is 320 × 320 px; the field of view is horizontal.

| View | Eye (m) | Target (m) | Field of view | What it shows |
|---|---|---|---|---|
| `forward` | (−0.8, 0, 1.85) | (−0.1, −0.1, 0.98) | 63° | over the robot, square to the rack: the server's face, the patch panel, the cords and the cart |
| `left` | (−0.28, 0.385, 1.12) | (−0.04, −0.06, 0.99) | 82° | the bays, tabs and cords at a slant, from the robot's left: which bay a cord crosses and how far it hangs from the tabs |
| `right` | (−0.28, −0.385, 1.12) | (−0.04, 0.06, 0.99) | 82° | the same from the robot's right |
| `wrist` | on the hand | along the fingers | 87° | a bay, its tab and the cords close up, when the hand points at the server |

A cord is only a few pixels wide in the fixed views.

## Grading

**End conditions** (all must hold)

| Term | Condition |
|---|---|
| spare_seated | centre of the spare drive's front face within 2 mm of the panel plane, within 2 mm sideways and 5 mm vertically of the bay centre |
| faulty_stowed | centre of the failed drive within 30 mm horizontally of the red mat's centre and within 10 mm of its resting height, in any orientation |
| released_static | no robot link touches a drive at the end; all drives and plugs at rest for the final 1 s |

**Limits** (exceeding one at any moment fails the attempt)

| Limit | How it is measured | Threshold |
|---|---|---|
| plug_pull | largest displacement of any plug from its position at the start | 8 mm |
| bend_radius | smallest radius of the circle through three consecutive cord nodes, leaving out two links at each end | must stay above 15 mm |
| wrong_drive | largest movement along x of any of the three healthy drives | 3 mm |
| drop | lowest height of any drive, measured at the centre of its front face | must stay above 0.5 m |

**Progress score** (0 to 1, diagnostic: it never decides a pass)

| Stage | Weight | Counted | When |
|---|---|---|---|
| pulled | 0.15 | at any time | failed drive's front face 50 mm out of the panel |
| out | 0.15 | at any time | failed drive's front face 170 mm out, its back clear of the bay |
| stowed | 0.15 | at the end | failed drive on the red mat (faulty_stowed) |
| spare_lifted | 0.10 | at any time | spare drive 20 mm above its starting height |
| spare_partial | 0.20 | at any time | spare drive at least 50 mm into the faulted bay, within 10 mm sideways and vertically, pointing straight in (within about 11°) |
| spare_seated | 0.25 | at the end | spare drive seated (spare_seated) |
