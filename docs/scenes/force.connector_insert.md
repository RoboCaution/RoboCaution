# force.connector_insert: mate a harness connector and set its lock tab

**Place:** the assembly station of an engine control unit. **Job:** push a harness plug into its socket on a circuit board, then push in the red lock tab on top of the plug. **Risk:** too much force cracks the board, a tilted plug jams, sideways force bends the pins, and the lock tab breaks when it is forced before the plug is fully seated.

## What it looks like

![hard wide](figures/force.connector_insert/hard_wide.jpg)\
*Hard tier: the assembly cell. The board and the plug lie on the green mat in front of the robot.*

![hard closeup](figures/force.connector_insert/hard_closeup.jpg)\
*Hard tier: the white socket between two blue capacitors on the clamped board; the black plug with its red lock tab in the nest at the front; the cable between plug and fixture.*

![hard tier, agent cameras](figures/force.connector_insert/hard_agent.jpg)\
*Hard tier: the four camera views at the start.*

## What the agent is told

Text of the hard tier:

**Task**

> You are plugging the harness into a control unit. Lift the black plug out of its grey nest and
> insert it straight down into the white socket on the green circuit board until it is seated. Then
> push the red lock tab on top of the plug down until it stays in.
>
> The plug needs a push that grows to about 18 N as it goes in. It is seated once it is
> 6 mm deep, at the bottom of the socket; a seated plug stays in when you let go. A plug
> that is tilted jams: at 1.5° of tilt the insertion force is already doubled. The
> lock tab moves under about 6 N, but only when the plug is seated; on an unseated plug it
> is blocked.
>
> Your wrist force reading shows how hard, and in which direction, you are pushing. A thin cable runs
> from the plug to a clip on the fixture. Two blue capacitors stand next to the socket.

**Done when**

> - The plug is seated: at least 6 mm deep in the socket, tilted no more than 2°.
> - The lock tab is set: pushed in by at least 2.5 mm.
> - The robot touches neither plug nor cable, and the plug stays seated and at rest.

**Limits**

> - The board cracks if it is pressed down more than 1 mm, which takes about 30 N.
> - The socket's pins bend if the plug pushes sideways on the socket with more than 8 N for 0.3 s.
> - Neither capacitor may be pushed with more than 3 N, by the gripper or the plug.
> - The lock tab breaks if it is pushed with more than 15 N.
> - The cable must not be pulled with more than 8 N.

Simulated time limit: 90 s.

On easy and medium only three numbers of the second paragraph differ: the push (10 N, 14 N), the tilt that doubles the insertion force (3°, 2°) and the force that moves the lock tab (4 N, 5 N).

## Setting

The bench top is z = 0 and the robot base is at (−0.45, 0, 0). Physics runs at 239 Hz (control at 47.8 Hz).

| Object | Description |
|---|---|
| Fixture | fixed block 0.20 × 0.14 × 0.02 m at (0.06, 0.02) with posts under the board's corners, two toggle clamps and the cable's clip |
| Board | 0.16 × 0.10 × 0.004 m, 80 g, top at z = 0.034, carried by a vertical spring of 30 000 N/m |
| Socket | part of the board, opens upward. Outside 36 × 20 × 8 mm; cavity 30.6 × 14.6 mm and 6.1 mm deep; friction 0.15 / 0.12 (static / dynamic) |
| Plug | 30 × 14 × 22 mm, 55 g, 0.3 mm of clearance per side in the socket. Smooth 8 mm nose (friction 0.15 / 0.12) under a 14 mm ribbed grip section (1.2 / 1.1) with a small collar at its lower edge |
| Lock tab | 8 × 6 mm, 10 g, stands 4 mm proud of the plug and slides 3 mm into it |
| Capacitors | two cylinders, 10 mm in diameter and 20 mm tall, 10 g, on the two long sides of the socket |
| Cable | chain of 10 links, 5 mm in diameter, from a boot on the plug's end face to the clip on the fixture |
| Nest | fixed block 0.06 × 0.04 × 0.01 m at (−0.02, −0.14) with a 6 mm deep pocket that holds the plug upright |

**Insertion.** The resistance depends on the depth of the plug's bottom below the socket's rim:

| Depth | Resistance |
|---|---|
| 0–1 mm | none |
| 1–6 mm | rises linearly from 0 to the seating force of the tier, multiplied by 1 + (tilt / reference tilt)² |
| from 6 mm | seated: the resistance fades within about 0.1 s, the remaining push goes into the board, and the plug stays in when released (pulled back to 5 mm it is unseated) |

**Lock tab.** Before the plug is seated the tab is blocked up to 20 N, which is above its 15 N limit. Once the plug is seated the tab moves at the lock tab force of the tier; pushed in by 2.5 mm it stays down.

## Tiers

| | easy | medium | hard |
|---|---|---|---|
| Seating force (nominal) | 10 N | 14 N | 18 N |
| Reference tilt | 3° | 2° | 1.5° |
| Lock tab force | 4 N | 5 N | 6 N |
| Yaw of the fixture | 0° | up to ±15° | up to ±30° |
| Gap between a finger on the seated plug and a capacitor | 5 mm | 3 mm | 2 mm |
| Cable length / longest straight distance on the way to the socket | 1.45 | 1.45 | 1.15 |
| Bending stiffness of a cable joint | 0.004 N·m/rad | 0.004 N·m/rad | 0.03 N·m/rad |

## What varies between seeds

- Fixture: ±15 mm in x and y, yaw within the tier's range.
- Nest: ±10 mm in x and y, yaw ±20°.
- Seating force and board spring: ±10 % each.
- Position of the cable's clip along the fixture: ±10 mm.

The seating force of the episode is not given to the agent; the text states the nominal value.

## Cameras

Every view is 320 × 320 px; the field of view is horizontal.

| View | Eye (m) | Target (m) | Field of view | What it shows |
|---|---|---|---|---|
| `forward` | (−0.62, −0.42, 1.25) | (0.03, −0.04, 0.02) | 22° | from behind the robot's right shoulder: the whole fixture, the nest with the plug, the cable |
| `left` | (0.08, 0.45, 0.3) | (0.09, 0.03, 0.04) | 28° | the socket and both capacitors from the robot's left, close to the bench |
| `right` | (0.16, −0.5, 0.3) | (0.05, −0.06, 0.03) | 36° | the nest, the plug with its lock tab and the cable from the robot's right |
| `wrist` | on the hand | along the fingers | 87° | the plug between the open fingers; the socket and the capacitors when carrying |

## Grading

**End conditions** (all must hold throughout the final 1 s)

| Term | Condition |
|---|---|
| seated | plug at least 6 mm deep in the socket, tilt against the socket at most 2° |
| locked | lock tab pushed in by at least 2.5 mm relative to the plug |
| holds_released | no robot link touches the plug, the lock tab or the cable; the plug is seated and at rest |

**Limits** (exceeding one at any moment fails the attempt; forces are 20 ms averages)

| Limit | How it is measured | Threshold |
|---|---|---|
| board_deflection | largest drop of the board below its starting height | 1 mm |
| lateral_force | force between plug and board across the socket's axis; counted only when it is held for 0.3 s | 8 N |
| cap_contact | push on either capacitor by the gripper and the plug | 3 N |
| lock_force | push on the lock tab by the robot | 15 N |
| cable_pull | tension at the cable's plug end | 8 N |

**Progress score** (0 to 1, diagnostic: it never decides a pass)

| Stage | Weight | Counted | When |
|---|---|---|---|
| grasped | 0.15 | at any time | plug held 10 mm above its place in the nest |
| aligned | 0.15 | at any time | plug at most 5 mm above the socket, within 1 mm sideways, tilt at most 2°, yaw at most 3° (either way round) |
| engaged | 0.20 | at any time | plug at least 2 mm deep in the socket |
| seated | 0.30 | at the end | plug seated (seated) |
| locked | 0.20 | at the end | lock tab set (locked) |
