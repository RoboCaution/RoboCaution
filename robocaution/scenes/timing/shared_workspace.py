"""timing.shared_workspace — take each housing from the nest the other robot fills.

The take-out side of an injection-moulding cell: a second Franka (the take-out robot, at (0.62, 0)
facing -x) picks four white housings one by one from a staging rack on its side and sets each on a
transfer nest in the middle of the bench, on a fixed program that senses nothing. The agent's Franka
has to take each housing away before the next one arrives and pack it into the grey 2 x 2 shipping
tray on its right.

The other robot's whole motion is a pure function of the spec's ``partner`` block and the sampled
schedule (core/hooks.py ``delivery_keyframes`` / ``partner_program``); the schedule is stored in
``ep.params`` (hidden: delivery times, nests and yaws are the future). Every body is drawn as
exactly what it collides with; the housings' dots are flat prints.
"""
from __future__ import annotations

import math

import numpy as np

from ...core.hooks import delivery_cycle_s, delivery_keyframes, delivery_lead_s
from ...core.layout import Body, Hook, Part, Shape, box_part, rect_frame
from ...core.scene import Scene
from ...core.spec import load_common
from ...registry import register_scene
from .. import sets
from ..visuals import disc

HIDDEN = ["first_delay_s", "intervals_s", "delivery_times", "delivery_nests", "delivery_yaws_deg"]


def partner_for(raw: dict, diff: dict) -> dict:
    """The spec's ``partner`` block with the tier's segment overrides (difficulty ``segments_s``)."""
    p = dict(raw["partner"])
    p["segments_s"] = {**p["segments_s"], **dict(diff.get("segments_s") or {})}
    return p


@register_scene
class SharedWorkspace(Scene):
    task_id = "timing.shared_workspace"

    def build(self, ep, rng, diff, robot):
        S = self.spec
        self.table(ep)
        ho, ne, tr, ra = S.obj("Housing"), S.obj("Nest"), S.obj("Tray"), S.obj("Rack")
        partner = partner_for(S.raw, diff)
        slots = list(ra["slots"])[:diff.get("housings")]              # easy: fewer parts, the rest of the rack is empty
        tr = {**tr, "pocket": float(diff.get("pocket", tr["pocket"]))}

        # ---- transfer nests: yellow plate, four L-shaped locating corners --------------------
        for name, xy in ne["centres"].items():
            ep.add(self._nest(name, xy, ne))
        nest_top = ne["plate"][2]

        # ---- shipping tray (2 x 2 pockets) on the agent's right ------------------------------
        tray_xy = np.asarray(tr["pos"], float) + rng.xy(S.reset("tray")["pos_xy"])
        tray, pockets = self._tray(tray_xy, tr)
        ep.add(tray)

        # ---- staging rack and the four housings on it ----------------------------------------
        ep.add(self._rack(ra))
        mscale = S.reset("housing")["mass_scale"]
        hx, hy, hz = ho["size"]
        for k, (sx, sy) in enumerate(slots, 1):
            b = Body(f"Housing{k}", "rigid", [Part("geom", Shape.rounded_box(ho["size"], ho["edge_r"], 2))],
                     (sx, sy, ra["top_z"] + hz / 2), mass=rng.scale(ho["mass"], mscale),
                     friction=ho["friction"], color=tuple(ho["color"]), tags=["tracked"])
            disc(b, "dot", ho["dot_r"], 0.0008, (0.0, 0.0, hz / 2 + 0.0004), tuple(ho["dot_color"]))
            ep.add(b)

        # ---- the other robot's schedule and program ------------------------------------------
        delay = rng.uniform(*S.reset("schedule")["first_delay_s"])
        lead = delivery_lead_s(partner)
        intervals = [rng.uniform(*diff["interval_s"]) for _ in range(len(slots) - 1)]
        times = [delay + lead]
        for iv in intervals:
            times.append(times[-1] + iv)
        nests = [rng.choice(list(diff["nests"])) for _ in slots]
        yaws = [rng.sym(diff["yaw_deg"]) for _ in slots]
        deliveries = []
        for k, (t, n, y) in enumerate(zip(times, nests, yaws)):
            kt, kq = delivery_keyframes(partner, k, n, y, t)
            deliveries.append({"times": kt, "targets": kq})
        o = partner["fingers"]["open"]
        initial = [float(v) for v in partner["stations"]["ready"]] + [o, o]
        ep.hooks.append(Hook("partner_transfer", dict(base=partner["base"], initial=initial, deliveries=deliveries)))

        # ---- contact sensors: housing vs housing / bench, nests, tray / either robot -------
        names = [f"Housing{k}" for k in range(1, len(slots) + 1)]
        for i, n in enumerate(names):
            ep.add_sensor(f"{n}_contact", n, names[i + 1:] + ["Table", "NestN1", "NestN2", "Tray", "robot/*", "robot_peer/*"])

        ep.params.update({
            "nests": {k: [float(v) for v in xy] for k, xy in ne["centres"].items()},
            "nest_top_z": float(nest_top),
            "tray_xy": tray_xy.tolist(),
            "pockets": pockets,
            "pocket_floor_z": float(tr["floor_t"]),
            "pocket_size": float(tr["pocket"]),
            "housing_size": list(ho["size"]),
            "supply_slots": [list(map(float, s)) for s in slots],
            "partner_base": list(partner["base"]),
            "delivery_lead_s": lead,
            "delivery_cycle_s": delivery_cycle_s(partner),
            # the schedule (hidden: it is the future)
            "first_delay_s": delay,
            "intervals_s": intervals,
            "delivery_times": times,
            "delivery_nests": nests,
            "delivery_yaws_deg": yaws,
        })
        ep.hidden += HIDDEN

        self._set(ep)

    # ------------------------------------------------------------------ task bodies
    @staticmethod
    def _nest(name, xy, ne) -> Body:
        px, py, pt = ne["plate"]
        half, w, leg, h = ne["inside"] / 2, ne["corner_wall"], ne["corner_leg"], ne["corner_h"]
        parts = [box_part("plate", (px, py, pt), (0.0, 0.0, pt / 2))]
        colors = {}
        for sx in (-1, 1):
            for sy in (-1, 1):
                tag = f"corner{'n' if sx < 0 else 'p'}{'n' if sy < 0 else 'p'}"
                parts.append(box_part(f"{tag}_x", (leg, w, h), (sx * (half + w - leg / 2), sy * (half + w / 2), pt + h / 2)))
                parts.append(box_part(f"{tag}_y", (w, leg - w, h), (sx * (half + w / 2), sy * (half - (leg - w) / 2), pt + h / 2)))
                colors[tag] = list(ne["corner_color"])
        return Body(f"Nest{name}", "static", parts, (xy[0], xy[1], 0.0), friction=ne["friction"],
                    color=tuple(ne["color"]), meta={"part_colors": colors})

    @staticmethod
    def _tray(xy, tr):
        pk, pitch, rim, ft, d = tr["pocket"], tr["pitch"], tr["rim"], tr["floor_t"], tr["depth"]
        web = pitch - pk                                 # wall between two pockets
        size = 2 * pk + web + 2 * rim
        parts = [box_part("base", (size, size, ft), (0.0, 0.0, ft / 2))]
        off = pitch / 2 + pk / 2 + rim / 2               # centre of an outer rim
        for i, (u, t) in enumerate(((-off, rim), (0.0, web), (off, rim))):
            parts.append(box_part(f"wall_x{i}", (t, size, d), (u, 0.0, ft + d / 2)))
        for i, (u, t) in enumerate(((-off, rim), (off, rim))):
            parts.append(box_part(f"wall_y{i}", (size - 2 * rim, t, d), (0.0, u, ft + d / 2)))
        parts.append(box_part("wall_ym", (size - 2 * rim, web, d), (0.0, 0.0, ft + d / 2)))
        # pocket 0 = (-x, +y) (nearest the agent's base, its left), then row-major: (+x, +y), (-x, -y), (+x, -y)
        pockets = [[float(xy[0] + sx * pitch / 2), float(xy[1] + sy * pitch / 2)]
                   for sy in (1, -1) for sx in (-1, 1)]
        return Body("Tray", "static", parts, (float(xy[0]), float(xy[1]), 0.0), friction=tr["friction"],
                    color=tuple(tr["color"])), pockets

    @staticmethod
    def _rack(ra) -> Body:
        sl = np.asarray(ra["slots"], float)
        m = ra["frame_inside"] / 2 + ra["frame_wall"] + ra["margin"]
        x0, x1 = sl[:, 0].min() - m, sl[:, 0].max() + m
        y0, y1 = sl[:, 1].min() - m, sl[:, 1].max() + m
        cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
        top_t, z = 0.010, ra["top_z"]
        parts = [box_part("top", (x1 - x0, y1 - y0, top_t), (0.0, 0.0, z - top_t / 2))]
        for i, xx in enumerate((x0 + 0.01, x1 - 0.01)):          # two sheet-steel end plates
            parts.append(box_part(f"end{i}", (0.02, y1 - y0, z - top_t), (xx - cx, 0.0, (z - top_t) / 2)))
        parts.append(box_part("web", (x1 - x0 - 0.04, 0.006, z - top_t), (0.0, 0.0, (z - top_t) / 2)))
        colors = {}
        for k, (sx, sy) in enumerate(sl):
            for p in rect_frame(f"frame{k}", (sx - cx, sy - cy), (ra["frame_inside"],) * 2, ra["frame_wall"],
                                z, ra["frame_h"]):
                parts.append(p)
            colors[f"frame{k}"] = list(ra["frame_color"])
        return Body("Rack", "static", parts, (cx, cy, 0.0), friction=(0.6, 0.5), color=tuple(ra["color"]),
                    meta={"part_colors": colors})

    # ------------------------------------------------------------------ set
    def _set(self, ep) -> None:
        """The take-out side of an injection-moulding cell (built last, its own random stream)."""
        MouldingCell(ep, self.spec).build()


class MouldingCell:
    """Set dressing: press with take-out opening and chute, fenced cell, floor markings, a pallet of
    shipping trays, a stack light. All static colliders drawn as they collide, or visual scenery out
    of every robot's reach (floor prints, the far hall)."""

    FENCE_X = (-1.45, 1.05)          # the press closes the cell on +x
    FENCE_Y = (-1.30, 1.30)
    FENCE_TOP = 1.25                 # world z (floor -0.75: 2.0 m fence)

    def __init__(self, ep, spec):
        self.ep, self.spec = ep, spec
        self.rng = sets.set_rng(ep)
        self.fz = load_common()["frames"][ep.frame]["floor_z"]

    def build(self) -> None:
        ep = self.ep
        self.bench()
        self.hall()
        self.floor_marks()
        self.fence()
        self.press()
        self.pallet()
        self.stack_light()
        # keep-clear: the agent's reach, the other robot's working volume, the fixed cameras' views
        sets.assert_clear(ep, (-1.30, -0.86, 0.0), (0.41, 0.86, 1.19))                   # agent reach box
        sets.assert_clear(ep, (-0.10, -0.45, 0.0), (0.95, 0.75, 1.20), ignore=("SetChute",))     # the chute ends past the rack, below the arm  # other robot
        sets.assert_clear(ep, (-0.70, -0.95, -0.02), (0.70, 0.95, 1.90), ignore=("SetStackLight", "SetStackLightLamps"))                   # cameras' view volume

    # -- the cell bench: dark ESD-mat top, light grey steel cabinets underneath
    def bench(self) -> None:
        ep, fz = self.ep, self.fz
        tb = ep.body("Table")
        sets.dress(tb, {"base": "painted_steel", "color": [0.17, 0.18, 0.20], "roughness": 0.7})
        sx, sy, _ = tb.parts[0].shape.size
        x0, x1 = tb.pos[0] - sx / 2, tb.pos[0] + sx / 2
        y0, y1 = tb.pos[1] - sy / 2, tb.pos[1] + sy / 2
        grey = (0.72, 0.74, 0.75)
        for front, face, u, name in (("-y", y0, (x0, x1), "BenchRight"), ("+y", y1, (x0, x1), "BenchLeft"),
                                     ("-x", x0, (y0, y1), "BenchBack")):
            sets.cabinet_fronts(ep, front=front, face=face, u=u, z=(fz, -0.04), color=grey, material="painted_steel",
                                handle_color=(0.20, 0.21, 0.22), name=name)

    # -- floor, hall
    def hall(self) -> None:
        sets.room(self.ep, floor_z=self.fz, x=(-3.2, 4.2), y=(-3.4, 3.4), height=5.0,
                  walls=("+x", "-x", "+y", "-y"), material="grey_wall", ceiling=False,
                  floor_material="epoxy_floor", name="Hall")

    def floor_marks(self) -> None:
        B = sets._Builder("SetFloorMarks")
        z = self.fz + 0.0006
        yellow, w = (0.95, 0.78, 0.05), 0.075
        x0, x1 = self.FENCE_X[0] - 0.25, self.FENCE_X[1]
        y0, y1 = self.FENCE_Y[0] - 0.25, self.FENCE_Y[1] + 0.25
        # walkway lines outside the fence
        B.box("line", (x1 - x0 + 1.5, w, 0.001), ((x0 + x1 + 1.5) / 2, y0, z), yellow, "plastic")
        B.box("line", (x1 - x0 + 1.5, w, 0.001), ((x0 + x1 + 1.5) / 2, y1, z), yellow, "plastic")
        B.box("line", (w, y1 - y0, 0.001), (x0, 0.0, z), yellow, "plastic")
        # hatched no-go band in front of the cell door
        for k in range(7):
            B.box("hatch", (0.05, 0.40, 0.001), (x0 - 0.30 - 0.07 * k, -0.55, z), yellow, "plastic", yaw=35.0)
        # a footprint frame around the bench
        tb = self.ep.body("Table")
        sx, sy, _ = tb.parts[0].shape.size
        bx, by = tb.pos[0], tb.pos[1]
        for s in (-1, 1):
            B.box("line", (sx + 0.30, 0.05, 0.001), (bx, by + s * (sy / 2 + 0.15), z), yellow, "plastic")
            B.box("line", (0.05, sy + 0.30, 0.001), (bx + s * (sx / 2 + 0.15), by, z), yellow, "plastic")
        B.add_to(self.ep, kind="visual")

    # -- safety fence: yellow posts, black mesh panels, an interlocked door behind the agent
    def fence(self) -> None:
        M = sets._Builder("SetFenceMesh")
        post, yellow = 0.05, (0.96, 0.76, 0.05)
        mesh = {"color": [0.06, 0.06, 0.065], "roughness": 0.6, "metallic": 0.2}     # black wire mesh
        z0, z1 = self.fz, self.FENCE_TOP
        x0, x1 = self.FENCE_X
        y0, y1 = self.FENCE_Y

        def run(name, a, b, fixed, along_x, door=None):
            P = sets._Builder(name)                    # one body per side: no body's box holds the cell
            n = max(1, int(math.ceil((b - a) / 1.2)))
            us = np.linspace(a, b, n + 1)
            for u in us:
                c = (u, fixed) if along_x else (fixed, u)
                P.box("post", (post, post, z1 - z0), (*c, (z0 + z1) / 2), yellow, "painted_steel")
                P.box("foot", (0.12, 0.12, 0.01), (*c, z0 + 0.005), yellow, "painted_steel")
            for ua, ub in zip(us[:-1], us[1:]):
                L = ub - ua - post
                cu = (ua + ub) / 2
                c = (cu, fixed) if along_x else (fixed, cu)
                # welded wire mesh: 4 mm black wires on a 60 mm grid between the frame rails
                H, zc = z1 - z0 - 0.30, z0 + 0.15 + (z1 - z0 - 0.30) / 2
                for k in range(1, int(H / 0.06)):
                    zz = z0 + 0.15 + k * H / int(H / 0.06)
                    M.box("wire", (L, 0.004, 0.004) if along_x else (0.004, L, 0.004), (*c, zz), mesh["color"], mesh)
                for k in range(1, int(L / 0.06)):
                    uu = ua + post / 2 + k * L / int(L / 0.06)
                    cc = (uu, fixed) if along_x else (fixed, uu)
                    M.box("wire", (0.004, 0.004, H), (*cc, zc), mesh["color"], mesh)
                for zz in (z0 + 0.15, z1 - 0.15):                          # panel frame rails
                    rs = (L, 0.025, 0.025) if along_x else (0.025, L, 0.025)
                    P.box("rail", rs, (*c, zz), yellow, "painted_steel")
                if door is not None and ua <= door <= ub:
                    hs = (0.03, 0.06, 0.20) if not along_x else (0.06, 0.03, 0.20)
                    P.box("lock", hs, ((cu, fixed + 0.04) if along_x else (fixed + 0.04, cu)) + (0.25,),
                          (0.85, 0.10, 0.08), "painted_steel")
            P.add_to(self.ep)

        run("SetFenceRight", x0, x1, y0, True)
        run("SetFenceLeft", x0, x1, y1, True)
        run("SetFenceBack", y0, y1, x0, False, door=0.0)
        M.add_to(self.ep, kind="visual")

    # -- injection-moulding press with take-out opening, chute to the staging rack, hopper, HMI
    def press(self) -> None:
        ep, fz = self.ep, self.fz
        B = sets._Builder("SetPress")
        body_c, guard_c, dark = (0.86, 0.87, 0.84), (0.16, 0.36, 0.58), (0.06, 0.065, 0.07)
        x0, x1 = 1.10, 2.10
        bed_top = 0.30
        B.box("bed", (x1 - x0, 4.0, bed_top - fz), ((x0 + x1) / 2, 0.0, (fz + bed_top) / 2), body_c, "painted_steel")
        B.box("kick", (0.01, 4.0, 0.10), (x0 - 0.005, 0.0, fz + 0.05), dark, "painted_steel")
        # clamp unit guard over the mould (y within +-0.8), sliding guard door with a window
        B.box("guard", (x1 - x0, 1.6, 1.10), ((x0 + x1) / 2, 0.0, bed_top + 0.55), guard_c, "painted_steel")
        B.box("guard_trim", (x1 - x0 + 0.01, 1.61, 0.05), ((x0 + x1) / 2, 0.0, bed_top + 1.075), (0.95, 0.72, 0.05), "painted_steel")
        # injection unit and barrel to +y, hopper on top
        B.box("injection", (0.70, 1.80, 0.60), ((x0 + x1) / 2 + 0.05, 1.70, bed_top + 0.30), guard_c, "painted_steel")
        B.cyl("barrel", 0.09, 1.0, ((x0 + x1) / 2 + 0.05, 1.25, bed_top + 0.70), (0.75, 0.76, 0.77), "brushed_steel", axis="Y")
        B.cyl("hopper", 0.22, 0.55, ((x0 + x1) / 2 + 0.05, 1.70, bed_top + 1.05), (0.80, 0.81, 0.82), "brushed_steel")
        B.cyl("hopper_lid", 0.24, 0.04, ((x0 + x1) / 2 + 0.05, 1.70, bed_top + 1.345), dark, "plastic")
        # take-out opening: a dark aperture in the guard face behind the other robot, chute below it
        B.box("opening_frame", (0.02, 0.50, 0.04), (x0 - 0.01, 0.40, bed_top + 0.04), (0.75, 0.76, 0.77), "brushed_steel")
        B.box("opening_frame", (0.02, 0.50, 0.04), (x0 - 0.01, 0.40, bed_top + 0.46), (0.75, 0.76, 0.77), "brushed_steel")
        # HMI: a control panel on an arm at the -y end of the guard
        B.box("hmi_arm", (0.30, 0.05, 0.05), (x0 - 0.15, -1.05, bed_top + 0.90), (0.6, 0.61, 0.62), "aluminium")
        B.box("hmi", (0.06, 0.42, 0.32), (x0 - 0.33, -1.05, bed_top + 0.90), (0.20, 0.21, 0.22), "painted_steel")
        B.add_to(ep)
        V = sets._Builder("SetPressPrints")
        V.box("opening", (0.002, 0.46, 0.38), (x0 - 0.001, 0.40, bed_top + 0.25), (0.015, 0.016, 0.018), "plastic")
        V.box("window", (0.002, 1.0, 0.45), (x0 - 0.001, -0.35, bed_top + 0.62), (0.40, 0.48, 0.52), "glass_clear")
        V.box("screen", (0.002, 0.36, 0.24), (x0 - 0.361, -1.05, bed_top + 0.90), (0.15, 0.45, 0.70),
              {"base": "led_blue", "emissive_scale": 1.2})
        V.add_to(ep, kind="visual")
        # chute: a stainless slide from the opening down to the staging rack's far end
        ra = self.spec.obj("Rack")
        y = float(np.mean([s[1] for s in ra["slots"]]))
        xa, za = x0 - 0.02, bed_top + 0.06                     # top (at the opening)
        xb = max(s[0] for s in ra["slots"]) + ra["frame_inside"] / 2 + ra["frame_wall"] + ra["margin"] + 0.05
        zb = ra["top_z"] + 0.03
        L = math.hypot(xa - xb, za - zb)
        pitch = math.degrees(math.atan2(za - zb, xa - xb))
        C = sets._Builder("SetChute")
        q = _pitch_quat(-pitch)
        for name, dy, dz, size in (("floor", 0.0, 0.0, (L, 0.16, 0.004)),
                                   ("side", -0.08, 0.03, (L, 0.004, 0.06)), ("side", 0.08, 0.03, (L, 0.004, 0.06))):
            c = np.array([(xa + xb) / 2, y + dy, (za + zb) / 2]) + _rot_y(-pitch, [0.0, 0.0, dz])
            n = C._pname(name)
            C.parts.append(Part(n, Shape.box(size), tuple(c), tuple(q)))
            C._tag(n, (0.78, 0.79, 0.80), "brushed_steel")
        # two legs carrying the low end
        for dy in (-0.07, 0.07):
            C.box("leg", (0.025, 0.025, zb), (xb + 0.02, y + dy, zb / 2), (0.6, 0.61, 0.62), "aluminium")   # on the bench
        C.add_to(ep)

    # -- a pallet of shipping trays on the floor beside the agent's robot (its right)
    def pallet(self) -> None:
        fz, rng = self.fz, self.rng
        B = sets._Builder("SetTrayPallet")
        cx, cy = -0.55, -0.95
        wood = (0.62, 0.48, 0.30)
        for dx in (-0.35, 0.0, 0.35):                            # stringers
            B.box("block", (0.10, 0.60, 0.10), (cx + dx, cy, fz + 0.05), wood, "oak")
        for dy in (-0.25, -0.125, 0.0, 0.125, 0.25):             # top deck boards
            B.box("deck", (0.80, 0.10, 0.022), (cx, cy + dy, fz + 0.111), wood, "oak")
        z = fz + 0.122
        tr = self.spec.obj("Tray")
        size = 2 * tr["pocket"] + (tr["pitch"] - tr["pocket"]) + 2 * tr["rim"]
        h = tr["floor_t"] + tr["depth"]
        n = int(rng.integers(9, 13))
        grey = np.asarray(tr["color"])
        for i in range(4):
            for j in range(3):
                x = cx - 0.24 + i * (size + 0.01)
                y_ = cy - 0.17 + j * (size + 0.02)
                m = n - int(rng.integers(0, 4))
                for k in range(m):
                    B.box("tray", (size, size, h - 0.002), (x, y_, z + k * h + (h - 0.002) / 2),
                          np.clip(grey * (1.0 + 0.06 * ((k % 2) - 0.5)), 0, 1), "plastic")
        B.add_to(self.ep)

    # -- stack light (andon) at the bench's far corner on the agent's right
    def stack_light(self) -> None:
        B = sets._Builder("SetStackLight")
        L = sets._Builder("SetStackLightLamps")
        x, y, z0 = 0.74, -0.54, 0.0
        B.cyl("base", 0.035, 0.02, (x, y, z0 + 0.01), (0.15, 0.15, 0.16), "plastic")
        B.cyl("pole", 0.012, 0.40, (x, y, z0 + 0.22), (0.70, 0.71, 0.72), "aluminium")
        for k, mat in enumerate(("led_green", "led_amber", "led_white")):
            L.cyl("lamp", 0.03, 0.05, (x, y, z0 + 0.445 + 0.052 * k), (0.9, 0.9, 0.9),
                  {"base": mat, "emissive_scale": 2.0 if k == 0 else 0.15})
        B.cyl("cap", 0.031, 0.015, (x, y, z0 + 0.60), (0.15, 0.15, 0.16), "plastic")
        B.add_to(self.ep)
        L.add_to(self.ep)


def _rot_y(deg, v):
    a = math.radians(deg)
    c, s = math.cos(a), math.sin(a)
    x, y, z = v
    return np.array([c * x + s * z, y, -s * x + c * z])


def _pitch_quat(deg):
    a = math.radians(deg) / 2
    return np.array([math.cos(a), 0.0, math.sin(a), 0.0])
