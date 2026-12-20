"""keepout.film_box — swap a cartridge through the port of a film-sealed carton.

Every body is drawn as exactly what it collides with: the carton walls and floor, the octagonal
holder, the tray with its pocket rings and the two cartridge cylinders. The film is a visual sheet
without collision; contact with it is graded geometrically (graders/keepout/film_box.py).
"""
from __future__ import annotations

import math

import numpy as np

from ...core.geometry import quat_rotate
from ...core.layout import Body, Part, Shape, open_box, plate_with_round_pockets, ring8
from ...core.scene import Scene
from ...core.spec import load_common
from ...registry import register_scene
from .. import sets
from ..visuals import GREEN, INK

FILM_RING_MIN = 0.015          # film left between the port and a carton wall (m)
CARTON = (.34, .17, .067)
FILM = (.16, .46, .62)
RED = (.83, .008, .008)


@register_scene
class FilmBox(Scene):
    task_id = "keepout.film_box"

    def build(self, ep, rng, diff, robot):
        S = self.spec
        self.table(ep)

        # ---- carton pose, port, holder (port / holder coordinates in the carton frame) -------
        bo = S.obj("Box")
        inner = np.asarray(bo["inner"], float)
        half = inner[:2] / 2
        rb = S.reset("box")
        box_xy = np.asarray(bo["pos"][:2]) + rng.xy(rb["pos_xy"])
        box_yaw, box_q = rng.yaw_quat(rb["yaw_deg"])
        box_pos = np.array([box_xy[0], box_xy[1], 0.0])

        R_open = diff["k_open"] * robot.ee.D_ee / 2.0
        hole_c = rng.xy(S.reset("hole_center")["pos_xy"])
        h = bo["holder"]
        holder_xy = self._offset_point(rng, hole_c, diff["holder_offset"], half, h["outer_d"] / 2)

        parts = open_box("", inner, bo["wall"], bo["floor_t"])
        parts += ring8("holder", holder_xy, h["inner_d"] / 2, h["outer_d"] / 2, h["bottom_z"], h["height"])
        ep.add(Body("Box", "rigid", parts, box_pos, box_q, mass=bo["mass"], friction=bo["friction"],
                    color=CARTON, meta={"part_colors": {"holder": INK}}, tags=["tracked"]))

        film = S.obj("Film")
        ep.add(Body("Film", "visual", [Part("geom", Shape.box((*inner[:2], 0.001)))],
                    pos=box_pos + quat_rotate(box_q, [0, 0, film["plane_z"]]), quat=box_q,
                    opacity=film["opacity"], color=FILM,
                    meta={"parent": "Box", "local_pos": [0.0, 0.0, film["plane_z"]],
                          "visual_mesh": {"type": "plate_with_holes", "half_xy": half.tolist(),
                                          "holes": [[float(hole_c[0]), float(hole_c[1]), R_open]]}}))

        # ---- cartridges and tray ------------------------------------------------------------
        mscale = S.reset("cartridge_mass")["scale"]
        co = S.obj("CartridgeOld")
        old_local = [holder_xy[0], holder_xy[1], co["bottom_z"] + co["height"] / 2]
        ep.add(self.body_from_spec("CartridgeOld", pos=box_pos + quat_rotate(box_q, old_local), quat=box_q,
                                   mass=rng.scale(co["mass"], mscale), tags=["tracked"]))

        tr = S.obj("Tray")
        tray_off = rng.xy(S.reset("tray")["pos_xy"])
        tray_pos = np.asarray(tr["pos"], float) + [tray_off[0], tray_off[1], 0.0]
        pockets = {k: (tray_pos[:2] + v).tolist() for k, v in tr["pockets_local"].items()}
        pocket_floor_z = tray_pos[2] + tr["size"][2] / 2 - tr["pocket_depth"]
        ep.add(Body("Tray", "static",
                    plate_with_round_pockets(tr["size"], list(tr["pockets_local"].values()), tr["pocket_d"],
                                             tr["pocket_depth"], tr["pocket_wall"]),
                    tray_pos, color=INK, meta={"part_colors": {"pocket0": RED, "pocket1": GREEN}}))

        cn = S.obj("CartridgeNew")
        pb = pockets[cn["pocket"]]
        ep.add(self.body_from_spec("CartridgeNew", pos=[pb[0], pb[1], pocket_floor_z + cn["height"] / 2],
                                   mass=rng.scale(cn["mass"], mscale), tags=["tracked"]))

        ep.params.update({
            "R_open": R_open, "holes_box": [list(map(float, hole_c))],
            "holder_box": list(map(float, holder_xy)), "holder_bottom_z": h["bottom_z"],
            "plane_z": film["plane_z"], "inner_half_xy": half.tolist(),
            "box_yaw_deg": box_yaw, "pockets": pockets, "pocket_floor_z": pocket_floor_z,
            "cartridge_height": co["height"],
        })
        ep.hidden += ["R_open", "holes_box", "holder_box"]   # visible to cameras, not as numbers
        if (np.abs(hole_c) + R_open > half - FILM_RING_MIN).any():
            ep.params["spec_warning"] = "the port reaches the carton wall"
        self._dress_set(ep)                      # last: the set has its own random stream

    # ------------------------------------------------------------------ set
    @staticmethod
    def _dress_set(ep) -> None:
        """Analyser consumable bay in a laboratory: phenolic lab
        bench on a light steel frame, the analyser housing behind the carton (beyond the arm's
        reach), a wall shelf with reagent boxes, a waste bin on the floor, a lab room. Nothing on the
        bench within 0.25 m of the carton or the tray, nothing in a fixed camera's line of sight."""
        floor_z = load_common()["frames"][ep.frame]["floor_z"]
        rng = sets.set_rng(ep)
        table = ep.body("Table")
        (cx, cy, cz), (hx, hy, hz) = table.pos, table.parts[0].shape.half_extents()
        x0, x1, y0, y1 = cx - hx, cx + hx, cy - hy, cy + hy
        top = cz + hz
        sets.dress(table, {"base": "laminate_light", "color": [0.70, 0.72, 0.72]})
        sets.bench_frame(ep, x=(x0, x1), y=(y0, y1), under_z=top - 0.03, floor_z=floor_z, style="lab",
                         name="LabBenchFrame")

        # the analyser: a housing at the back of the bench with a status screen and a loading door
        A = sets._Builder("SetAnalyser")
        ax0, ax1, ay = 0.55, 0.78, 0.0
        A.box("body", (ax1 - ax0, 0.62, 0.52), ((ax0 + ax1) / 2, ay, top + 0.26), (0.86, 0.87, 0.86), "painted_steel")
        A.box("plinth", (ax1 - ax0 + 0.01, 0.63, 0.03), ((ax0 + ax1) / 2, ay, top + 0.015), (0.25, 0.27, 0.29), "painted_steel")
        A.box("door", (0.004, 0.24, 0.16), (ax0 - 0.002, ay + 0.13, top + 0.22), (0.70, 0.72, 0.74), "painted_steel")
        A.box("handle", (0.02, 0.10, 0.015), (ax0 - 0.012, ay + 0.13, top + 0.31), (0.20, 0.20, 0.22), "plastic")
        A.box("bezel", (0.006, 0.26, 0.17), (ax0 - 0.003, ay - 0.15, top + 0.40), (0.10, 0.10, 0.11), "plastic")
        A.add_to(ep)
        V = sets._Builder("SetAnalyserScreen")
        V.box("screen", (0.001, 0.22, 0.13), (ax0 - 0.0065, ay - 0.15, top + 0.40), (0.35, 0.55, 0.70),
              {"color": [0.35, 0.55, 0.70], "emissive": [0.30, 0.50, 0.65], "emissive_scale": 1.1, "roughness": 0.2})
        V.box("led", (0.001, 0.012, 0.012), (ax0 - 0.0065, ay + 0.27, top + 0.46), (0.1, 0.9, 0.2), "led_green")
        V.add_to(ep, kind="visual")

        # wall shelf above the back of the bench with reagent boxes
        W = sets._Builder("SetWallShelf")
        wx = x1 + 0.02
        for z in (top + 0.85, top + 1.20):
            W.box("board", (0.26, 1.00, 0.02), (wx - 0.13, -0.05, z), (0.82, 0.83, 0.84), "painted_steel")
            for k in range(5):
                h = float(rng.uniform(0.10, 0.18))
                W.box("reagent", (0.16, 0.13, h), (wx - 0.12, -0.45 + 0.20 * k + float(rng.uniform(-0.02, 0.02)),
                                                   z + 0.01 + h / 2),
                      ((0.92, 0.92, 0.90), (0.20, 0.40, 0.70), (0.85, 0.30, 0.20))[k % 3], "cardboard")
        W.add_to(ep)

        # spare film rolls and a sharps box at the far ends of the bench (out of the work area)
        sets.box_prop(ep, (0.62, y1 - 0.14, top), (0.18, 0.16, 0.10), material="cardboard", name="FilmRolls")
        sets.box_prop(ep, (0.62, y0 + 0.12, top), (0.14, 0.12, 0.16), material="plastic",
                      color=(0.85, 0.75, 0.10), name="SharpsBox")
        sets.pedal_bin(ep, (x0 + 0.35, y0 - 0.30), floor_z, name="WasteBin")
        sets.room(ep, floor_z=floor_z, x=(x0 - 2.0, x1 + 0.02), y=(y0 - 1.2, y1 + 1.2), height=2.9,
                  walls=("+x", "+y", "-y"), material="plaster_wall",
                  doors=[{"wall": "+y", "u": x0 - 1.0, "w": 0.95}])

        # keep the work area (carton, tray, the arm's reach) and the cameras' sight lines free
        sets.assert_clear(ep, (-0.62, -0.50, top + 0.002), (0.45, 0.45, 1.2))
        for cam in ep.cameras:
            if cam.get("kind") != "fixed":
                continue
            e, t = np.asarray(cam["eye"]), np.asarray(cam["target"])
            for a in np.linspace(0.0, 0.9, 10):
                p = e + a * (t - e)
                sets.assert_clear(ep, p - 0.02, p + 0.02)

    # ------------------------------------------------------------------ layout helpers
    @staticmethod
    def _offset_point(rng, center, dist_range, half, radius, tries: int = 64) -> np.ndarray:
        """A point at distance ~U(dist_range) from ``center`` in a random direction that keeps a
        disc of ``radius`` inside the carton (rejection sampling over the direction)."""
        dist = rng.uniform(*dist_range)
        for _ in range(tries):
            ang = rng.uniform(0.0, 2 * math.pi)
            p = np.asarray(center) + dist * np.array([math.cos(ang), math.sin(ang)])
            if (np.abs(p) + radius <= half - 0.005).all():
                return p
        raise RuntimeError("no holder position fits inside the carton")
