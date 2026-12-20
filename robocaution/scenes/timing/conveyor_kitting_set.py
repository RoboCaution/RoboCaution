"""Set of timing.conveyor_kitting: the kitting cell of a cosmetics packing hall.

Built last in ``build()`` from its own random stream (scenes/sets.py), so the task's draws are
unchanged. Everything is a static collider that looks like what it collides with except
the flat floor markings and the ceiling.

Layout (world, counter frame: z = 0 is the robot's machine-frame top, floor at ``floor_z``):

* the hall: epoxy floor, grey sandwich-panel walls 19.2 m apart along the conveyors, ceiling at 4.6 m
  above the floor, high-bay lights;
* the cell: partition walls at y = +-CELL_Y (inner faces) from the operator side to beyond the guard,
  each with an opening per conveyor and a PVC strip curtain hanging to STRIP_BOTTOM_Z (clear of the
  jars and trays that pass under it);
* the conveyors' steel frames (side channels, legs, a stainless dead plate between the lines);
* a guard along the far side (posts, a steel kick panel and polycarbonate windows), a camera bar on
  it and a light tower on its +y corner post;
* the robot's machine frame (the task's RobotStand column, dressed, with a foot plate);
* operator side: walkway markings, a control cabinet and an HMI stand out of the robot's reach;
* background: pallets of shipper cartons and a pallet rack beyond the guard.
"""
from __future__ import annotations

import numpy as np

from .. import sets
from ..sets import _Builder, _piece, dress, set_rng

CELL_Y = 0.80                 # inner faces of the cell walls
WALL_T = 0.06
CELL_X = (-1.10, 0.62)        # cell walls run from the operator side to beyond the guard
OPEN_TOP_Z = 0.32             # top of the conveyor openings
STRIP_BOTTOM_Z = 0.16         # strip curtains end here (jars and trays pass under them)
GUARD_X = 0.33                # guard plane (its inner face)
HOOD_L = 0.60                 # tunnel hoods over the conveyors outside the cell walls
HALL = (-4.2, 3.8, -9.6, 9.6)

PANEL = (0.80, 0.82, 0.83)
STEEL = (0.62, 0.64, 0.66)
YELLOW = (0.95, 0.74, 0.05)
DARK = (0.12, 0.13, 0.14)
PVC = {"color": [0.72, 0.82, 0.86], "opacity": 0.55, "roughness": 0.25}


def _wall_with_openings(ep, y_in: float, side: int, openings, floor_z: float, top_z: float) -> sets.Piece:
    """A cell wall whose inner face is at y = side * y_in, from CELL_X[0] to CELL_X[1], with
    rectangular openings [(x0, x1, z0, z1)] (z0 below the frame) and strip curtains in them."""
    B = _Builder("SetCellWall" + ("L" if side > 0 else "R"))
    yc = side * (y_in + WALL_T / 2)
    x0, x1 = CELL_X
    ops = sorted(openings)
    # vertical strips between openings, full height
    xs = [x0] + [v for o in ops for v in o[:2]] + [x1]
    for a, b in zip(xs[0::2], xs[1::2]):
        if b - a > 1e-6:
            B.box("panel", (b - a, WALL_T, top_z - floor_z), ((a + b) / 2, yc, (floor_z + top_z) / 2), PANEL, "painted_steel")
    for ox0, ox1, oz0, oz1 in ops:
        B.box("panel", (ox1 - ox0, WALL_T, oz0 - floor_z), ((ox0 + ox1) / 2, yc, (floor_z + oz0) / 2), PANEL, "painted_steel")
        B.box("panel", (ox1 - ox0, WALL_T, top_z - oz1), ((ox0 + ox1) / 2, yc, (oz1 + top_z) / 2), PANEL, "painted_steel")
        # opening frame (stainless trim on the cell side)
        yt = side * (y_in - 0.004)
        B.box("trim", (ox1 - ox0 + 0.04, 0.008, 0.02), ((ox0 + ox1) / 2, yt, oz1 + 0.01), (0.74, 0.75, 0.76), "brushed_steel")
        for xx in (ox0 - 0.01, ox1 + 0.01):
            B.box("trim", (0.02, 0.008, oz1 - 0.035), (xx, yt, (0.035 + oz1) / 2), (0.74, 0.75, 0.76), "brushed_steel")
    # yellow kick band and a top capping along the inner face
    B.box("kick", (x1 - x0, 0.004, 0.12), ((x0 + x1) / 2, side * (y_in - 0.002), floor_z + 0.06), YELLOW, "painted_steel")
    pc = B.add_to(ep)
    # strip curtains: 2 mm PVC strips, 60 mm wide, 15 mm overlap, two staggered rows
    S = _Builder("SetStrips" + ("L" if side > 0 else "R"))
    for ox0, ox1, oz0, oz1 in ops:
        n = int(np.ceil((ox1 - ox0 - 0.015) / 0.045))
        for row, dy in enumerate((-0.012, 0.012)):
            for i in range(n):
                cx = ox0 + 0.03 + i * 0.045 + (0.0225 if row else 0.0)
                if cx + 0.03 > ox1 + 1e-6:
                    continue
                S.box("strip", (0.06, 0.002, oz1 - STRIP_BOTTOM_Z),
                      (cx, yc + side * dy, (oz1 + STRIP_BOTTOM_Z) / 2), PVC["color"], PVC)
        S.box("bar", (ox1 - ox0, 0.03, 0.02), ((ox0 + ox1) / 2, yc, oz1 - 0.01), (0.55, 0.56, 0.57), "brushed_steel")
    # infeed / outfeed hoods outside the wall: a sheet-metal tunnel over each conveyor with a second
    # strip curtain at its far end, so what has not arrived yet is out of sight
    Hd = _Builder("SetHood" + ("L" if side > 0 else "R"))
    y_out = side * (y_in + WALL_T)
    for ox0, ox1, oz0, oz1 in ops:
        yh = y_out + side * HOOD_L / 2
        Hd.box("roof", (ox1 - ox0 + 0.008, HOOD_L, 0.004), ((ox0 + ox1) / 2, yh, oz1 + 0.002), (0.42, 0.44, 0.46), "painted_steel")
        for xx in (ox0 - 0.002, ox1 + 0.002):
            Hd.box("side", (0.004, HOOD_L, oz1 - oz0), (xx, yh, (oz0 + oz1) / 2), (0.42, 0.44, 0.46), "painted_steel")
        n = int(np.ceil((ox1 - ox0 - 0.015) / 0.045))
        for row, dy in enumerate((-0.012, 0.012)):
            for i in range(n):
                cx = ox0 + 0.03 + i * 0.045 + (0.0225 if row else 0.0)
                if cx + 0.03 > ox1 + 1e-6:
                    continue
                S.box("strip", (0.06, 0.002, oz1 - STRIP_BOTTOM_Z),
                      (cx, y_out + side * (HOOD_L - 0.03 + dy), (oz1 + STRIP_BOTTOM_Z) / 2), PVC["color"], PVC)
    return _piece(pc + Hd.add_to(ep) + S.add_to(ep))


def _conveyor_frame(ep, o: dict, floor_z: float, name: str, keep_y=()) -> sets.Piece:
    """Side channels under the belt, legs to the floor (not inside ``keep_y`` intervals) and feet."""
    B = _Builder(f"Set{name}Frame")
    x, L, bw = o["x"], o["length"], o["belt_width"]
    zb = o["belt_z"] - o["belt_t"]                     # underside of the belt
    ch_h = 0.10
    for s in (1, -1):
        xc = x + s * (bw / 2 + 0.012)
        B.box("channel", (0.024, L, ch_h), (xc, 0.0, zb + 0.006 - ch_h / 2), STEEL, "brushed_steel")
    for yy in np.arange(-L / 2 + 0.4, L / 2 - 0.39, 1.2):
        if any(a <= yy <= b for a, b in keep_y):
            continue
        for s in (1, -1):
            xl = x + s * (bw / 2 + 0.012)
            B.box("leg", (0.04, 0.04, zb - ch_h - floor_z), (xl, yy, (floor_z + zb - ch_h) / 2), STEEL, "brushed_steel")
            B.box("foot", (0.08, 0.08, 0.012), (xl, yy, floor_z + 0.006), DARK, "rubber")
        B.box("cross", (bw + 0.048, 0.03, 0.03), (x, yy, floor_z + 0.18), STEEL, "brushed_steel")
    return _piece(B.add_to(ep))


def _guard(ep, floor_z: float) -> sets.Piece:
    B = _Builder("SetGuard")
    G = _Builder("SetGuardGlass")
    x = GUARD_X + 0.02
    ys = np.linspace(-CELL_Y, CELL_Y, 5)
    top = 1.10
    for yy in ys:
        B.box("post", (0.04, 0.04, top - floor_z), (x, yy, (floor_z + top) / 2), (0.70, 0.71, 0.72), "aluminium")
    kick_top = 0.12
    B.box("kick", (0.004, 2 * CELL_Y, kick_top - floor_z), (x - 0.018, 0.0, (floor_z + kick_top) / 2), (0.22, 0.24, 0.26), "painted_steel")
    for z in (kick_top, 0.66, top - 0.02):
        B.box("rail", (0.04, 2 * CELL_Y, 0.04), (x, 0.0, z), (0.70, 0.71, 0.72), "aluminium")
    for a, b in zip(ys[:-1], ys[1:]):
        for z0, z1 in ((kick_top + 0.02, 0.64), (0.68, top - 0.04)):
            G.box("pane", (0.006, b - a - 0.04, z1 - z0), (x, (a + b) / 2, (z0 + z1) / 2), (0.75, 0.82, 0.86),
                  {"color": [0.75, 0.82, 0.86], "opacity": 0.18, "roughness": 0.05})
    # light tower on the +y corner post
    L = _Builder("SetLightTower")
    tx, ty = x, CELL_Y - 0.02
    L.cyl("pole", 0.012, 0.12, (tx, ty, top + 0.06), (0.2, 0.2, 0.2), "powder_black")
    z = top + 0.12
    for col, mat in (((0.1, 0.8, 0.2), "led_green"), ((0.55, 0.40, 0.08), "plastic"), ((0.45, 0.06, 0.05), "plastic")):
        L.cyl("lamp", 0.035, 0.06, (tx, ty, z + 0.03), col, mat)
        z += 0.062
    L.cyl("cap", 0.036, 0.015, (tx, ty, z + 0.0075), (0.15, 0.15, 0.15), "powder_black")
    return _piece(B.add_to(ep) + G.add_to(ep) + L.add_to(ep))


def _camera_heads(ep, spec) -> sets.Piece:
    """Small camera housings just behind the fixed side cameras, on arms from the guard."""
    bodies = []
    for c in spec.raw["cameras"]:
        if c["name"] not in ("left", "right"):
            continue
        B = _Builder(f"SetCameraHead{c['name'].title()}")
        e, t = np.asarray(c["eye"], float), np.asarray(c["target"], float)
        d = (t - e) / np.linalg.norm(t - e)
        p = e - 0.08 * d
        B.box("housing", (0.05, 0.05, 0.05), tuple(p), (0.15, 0.16, 0.17), "powder_black")
        B.box("arm", (GUARD_X + 0.02 - p[0], 0.02, 0.02), ((GUARD_X + 0.02 + p[0]) / 2, p[1], p[2] + 0.03),
              (0.70, 0.71, 0.72), "aluminium")
        bodies += B.add_to(ep)
    return _piece(bodies)


def _pallet(ep, rng, xy, floor_z, layers: int, name: str, yaw: float = 0.0) -> sets.Piece:
    """EUR pallet 1.2 x 0.8 with shipper cartons (0.40 x 0.30 x 0.25) stacked in layers."""
    B = _Builder(f"Set{name}")
    x, y = xy
    sx, sy = (1.2, 0.8) if yaw == 0 else (0.8, 1.2)
    wood = (0.70, 0.56, 0.38)
    for i in range(3):
        u = (i - 1) * (sx / 2 - 0.05)
        B.box("block", (0.10, sy, 0.10), (x + u, y, floor_z + 0.05), wood, "oak") if yaw == 0 else \
            B.box("block", (sx, 0.10, 0.10), (x, y + u * sy / sx, floor_z + 0.05), wood, "oak")
    B.box("deck", (sx, sy, 0.044), (x, y, floor_z + 0.122), wood, "oak")
    top = floor_z + 0.144
    cw, cd, ch = (0.40, 0.30, 0.25) if yaw == 0 else (0.30, 0.40, 0.25)
    nx, ny = int(round(sx / cw)), int(round(sy / cd))
    for layer in range(layers):
        for i in range(nx):
            for j in range(ny):
                if layer == layers - 1 and rng.random() < 0.25:
                    continue
                tint = float(rng.uniform(0.92, 1.04))
                c = np.clip(np.array([0.66, 0.50, 0.32]) * tint, 0, 1)
                cx = x - sx / 2 + cw * (i + 0.5)
                cy = y - sy / 2 + cd * (j + 0.5)
                B.box("carton", (cw - 0.004, cd - 0.004, ch - 0.002), (cx, cy, top + layer * ch + ch / 2), c, "cardboard")
    if layers:
        B.box("wrap", (sx + 0.004, sy + 0.004, layers * ch * 0.8), (x, y, top + layers * ch * 0.45), (0.85, 0.88, 0.9),
              {"color": [0.85, 0.88, 0.90], "opacity": 0.12, "roughness": 0.1})
    return _piece(B.add_to(ep))


def _pallet_rack(ep, rng, x_face: float, y: tuple, floor_z: float) -> sets.Piece:
    """Pallet racking against the +x hall wall: blue frames, orange beams, three levels of pallets."""
    B = _Builder("SetPalletRack")
    y0, y1 = y
    depth = 1.0
    bays = np.arange(y0, y1 + 1e-6, 2.7)
    levels = [floor_z + 0.0, floor_z + 1.6, floor_z + 3.1]
    for yy in bays:
        for dx in (0.05, depth - 0.05):
            B.box("upright", (0.08, 0.08, 4.2), (x_face + dx, yy, floor_z + 2.1), (0.10, 0.25, 0.55), "painted_steel")
    pieces = []
    for a, b in zip(bays[:-1], bays[1:]):
        for lz in levels[1:]:
            for dx in (0.05, depth - 0.05):
                B.box("beam", (0.05, b - a - 0.08, 0.12), (x_face + dx, (a + b) / 2, lz - 0.06), (0.92, 0.42, 0.05), "painted_steel")
        for k, lz in enumerate(levels):
            for m in range(2):
                yy = a + 0.08 + 0.65 + m * 1.25
                if rng.random() < 0.85:
                    pieces.append(_pallet(ep, rng, (x_face + depth / 2, yy), lz, int(rng.integers(2, 5)),
                                          f"RackPallet", yaw=90.0))
    out = _piece(B.add_to(ep))
    for p in pieces:
        out = out + p
    return out


def _operator_side(ep, floor_z: float) -> sets.Piece:
    # control cabinet and HMI stand, out of the robot's reach
    B = _Builder("SetControlCabinet")
    B.box("cabinet", (0.40, 0.60, 1.80), (-1.55, 1.25, floor_z + 0.90), (0.78, 0.79, 0.76), "painted_steel")
    B.box("plinth", (0.42, 0.62, 0.10), (-1.55, 1.25, floor_z + 0.05), DARK, "painted_steel")
    B.box("handle", (0.02, 0.03, 0.20), (-1.76, 1.45, floor_z + 1.05), (0.2, 0.2, 0.2), "plastic")
    H = _Builder("SetHMI")
    H.box("column", (0.08, 0.08, 1.25), (-1.30, -1.15, floor_z + 0.625), (0.70, 0.71, 0.72), "aluminium")
    H.box("foot", (0.40, 0.40, 0.02), (-1.30, -1.15, floor_z + 0.01), DARK, "painted_steel")
    H.box("panel", (0.05, 0.42, 0.32), (-1.30, -1.15, floor_z + 1.40), (0.18, 0.19, 0.2), "powder_black")
    S = _Builder("SetHMIScreen")
    S.box("screen", (0.002, 0.36, 0.24), (-1.326, -1.15, floor_z + 1.41), (0.15, 0.35, 0.55),
          {"color": [0.12, 0.30, 0.50], "emissive": [0.15, 0.35, 0.55], "emissive_scale": 1.2})
    # e-stop on the HMI
    H.cyl("estop", 0.022, 0.02, (-1.33, -0.98, floor_z + 1.30), (0.85, 0.05, 0.05), "plastic", axis="X")
    # floor markings: walkway lines and a hatched keep-out strip at the cell entrance (flat prints)
    M = _Builder("SetFloorMarks")
    z = floor_z + 0.0006
    for xx in (-1.20, -2.40):
        M.box("line", (0.08, 2 * HALL[3] - 0.4, 0.001), (xx, 0.0, z), YELLOW, "painted_steel")
    for k in range(9):
        yy = -0.70 + k * 0.175
        M.box("hatch", (0.05, 0.16, 0.001), (-1.13, yy, z), (0.08, 0.08, 0.08) if k % 2 else YELLOW, "painted_steel")
    return _piece(B.add_to(ep) + H.add_to(ep) + S.add_to(ep, kind="visual") + M.add_to(ep, kind="visual"))


def _assert_clear_all(ep, boxes) -> None:
    """sets.assert_clear for many keep-clear boxes at once (set part AABBs computed once)."""
    rows = [(b.name, p.name, *sets.part_aabb(b, p)) for b in ep.bodies if "set" in b.tags for p in b.parts]
    lo = np.array([r[2] for r in rows])
    hi = np.array([r[3] for r in rows])
    for blo, bhi, ignore in boxes:
        hit = np.all(lo < np.asarray(bhi), axis=1) & np.all(hi > np.asarray(blo), axis=1)
        for i in np.flatnonzero(hit):
            if rows[i][0] not in ignore:
                raise AssertionError(f"set part {rows[i][0]}/{rows[i][1]} [{lo[i].round(3)}, {hi[i].round(3)}] "
                                     f"enters the keep-clear box [{np.round(blo, 3)}, {np.round(bhi, 3)}]")


def build_set(ep, spec, floor_z: float) -> sets.Piece:
    rng = set_rng(ep)
    far, near = spec.obj("FarConveyor"), spec.obj("NearConveyor")
    assert abs(spec.raw["stream"]["cell_y"] - CELL_Y) < 1e-9, "stream.cell_y must match the cell walls"
    pieces = []
    # the hall
    pieces.append(sets.room(ep, floor_z=floor_z, x=HALL[:2], y=HALL[2:], height=4.6, walls=("+x", "-x", "+y", "-y"),
                            material="grey_wall", skirting=(0.25, 0.26, 0.27), ceiling=(0.62, 0.63, 0.64),
                            floor_material="epoxy_floor",
                            windows=[{"wall": "-x", "u": u, "w": 1.6, "h": 0.7, "sill": 3.4} for u in (-4.0, 0.0, 4.0)],
                            doors=[{"wall": "-x", "u": -2.2, "w": 1.2}],
                            name="Hall"))
    # cell walls with conveyor openings
    ops = []
    for o in (far, near):
        half = o["guide_gap"] / 2 + o["guide_t"] + 0.035
        ops.append((o["x"] - half, o["x"] + half, -0.16, OPEN_TOP_Z))
    for side in (1, -1):
        pieces.append(_wall_with_openings(ep, CELL_Y, side, ops, floor_z, 1.35))
    # conveyor frames, dead plate between the lines
    pieces.append(_conveyor_frame(ep, far, floor_z, "FarLine"))
    pieces.append(_conveyor_frame(ep, near, floor_z, "NearLine"))
    D = _Builder("SetDeadPlate")
    x0 = near["x"] + near["belt_width"] / 2 + 0.026
    x1 = far["x"] - far["belt_width"] / 2 - 0.026
    D.box("plate", (x1 - x0, 2 * CELL_Y, 0.003), ((x0 + x1) / 2, 0.0, 0.0), (0.74, 0.75, 0.76), "brushed_steel")
    pieces.append(_piece(D.add_to(ep)))
    # guard, light tower, camera housings
    pieces.append(_guard(ep, floor_z))
    pieces.append(_camera_heads(ep, spec))
    # the robot's machine frame
    stand = ep.body("RobotStand")
    dress(stand, {"base": "painted_steel", "color": [0.86, 0.87, 0.88]})
    R = _Builder("SetStandFoot")
    sx, sy, _ = stand.parts[0].shape.size
    R.box("plate", (sx + 0.16, sy + 0.16, 0.02), (stand.pos[0], stand.pos[1], floor_z + 0.01), (0.30, 0.31, 0.32), "painted_steel")
    R.box("top", (sx + 0.02, sy + 0.02, 0.015), (stand.pos[0], stand.pos[1], -0.0075 - 0.0005), (0.30, 0.31, 0.32), "painted_steel")
    pieces.append(_piece(R.add_to(ep)))
    pieces.append(_operator_side(ep, floor_z))
    # background: pallets of cartons beyond the guard, racking along the far wall
    for i, (xy, layers) in enumerate((((1.35, -1.25), 4), ((1.35, 0.15), 3), ((2.55, -0.55), 4), ((1.45, 1.55), 2),
                                      ((2.55, 1.1), 3))):
        jitter = rng.uniform(-0.05, 0.05, 2)
        pieces.append(_pallet(ep, rng, (xy[0] + jitter[0], xy[1] + jitter[1]), floor_z, layers, f"Pallet{i}"))
    pieces.append(_pallet_rack(ep, rng, HALL[1] - 1.05, (-6.0, 6.0), floor_z))

    # keep the robot's workspace, the conveyor passages and the cameras' sight lines free
    boxes = [((-0.78, -CELL_Y + 0.02, 0.075), (GUARD_X - 0.01, CELL_Y - 0.02, 1.15),
              ("SetDeadPlate", "SetStandFoot", "SetCameraHeadLeft", "SetCameraHeadRight"))]
    for o in (far, near):
        half = o["guide_gap"] / 2
        boxes.append(((o["x"] - half, -HALL[3] + 0.3, o["guide_top_z"]),
                      (o["x"] + half, HALL[3] - 0.3, STRIP_BOTTOM_Z - 0.005), ()))
    for c in spec.raw["cameras"]:
        e, t = np.asarray(c["eye"], float), np.asarray(c["target"], float)
        for u in np.linspace(0.15, 0.8, 8):
            p = e + u * (t - e)
            boxes.append((p - 0.015, p + 0.015, ()))
    _assert_clear_all(ep, boxes)

    s = ep.set
    lights = [{"type": "rect", "pos": [x, y, floor_z + 4.45], "size": [0.6, 1.4], "intensity": 9000.0,
               "color": [1.0, 0.98, 0.94]} for x in (-2.0, 0.2, 2.4) for y in (-5.0, -1.6, 1.6, 5.0)]
    lights.append({"type": "rect", "pos": [0.05, 0.0, 1.55], "size": [0.5, 1.3], "intensity": 7000.0,
                   "color": [1.0, 0.98, 0.95]})
    lights.append({"type": "distant", "dir": [0.3, -0.25, -1.0], "intensity": 350.0, "angle": 4.0, "color": [1.0, 0.98, 0.94]})
    s.setdefault("lighting", {"dome": {"intensity": 380.0, "color": [0.97, 0.98, 1.0]}, "lights": lights})
    s.setdefault("background", {"color": [0.06, 0.065, 0.07]})
    out = pieces[0]
    for p in pieces[1:]:
        out = out + p
    return out
