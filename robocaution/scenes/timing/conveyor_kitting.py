"""timing.conveyor_kitting — pick jars from a moving line into moving trays.

Counter frame (z = 0: the robot's machine frame top, floor at -0.75).

Two conveyors run along y. On the far one (x = FarConveyor.x) a train of carriers (pucks with a 3 mm
locating recess) moves toward -y at v_in; some carry a jar. On the near one (x = NearConveyor.x) two
gift trays move toward +y at v_out. Carriers and trays are driven (kinematic) bodies whose pose is a
pure function of time (core/hooks.py ``train_position``, engine hook ``train``); carriers are grouped
into a few bodies ``CarrierTrain<i>`` of ``stream.carriers_per_body`` pucks each. Jars are free rigid
bodies standing in the recesses. Nothing is teleported: carriers and trays that have not arrived
exist behind the cell wall, and the lines are long enough that nothing runs off an end within the
time limit.

The stream (which carrier holds which jar, the ring colours, the speeds and offsets) is sampled so
that every pocket can be filled in time (``reference_schedule``). Everything here is pure NumPy so the
grader and the tests can reproduce it.

Every body is drawn as what it collides with: pucks are a disc plus a ring
of boxes, the trays are convex pieces around 16-sided pockets with a coloured floor inlay and ring,
jars are two cylinders.
"""
from __future__ import annotations

import math

import numpy as np

from ...core.layout import Body, Hook, Part, Shape, box_part
from ...core.scene import Scene
from ...core.spec import load_common
from ...registry import register_scene

N_POCKET = 16            # sides of the pocket polygons
N_RIM = 12               # boxes in a carrier rim
LINE_KEYS = ("x", "belt_z")


# ============================================================================ the stream (pure)
def jar_window(y0: float, v_in: float, reach) -> tuple[float, float]:
    """Times (a, b) during which a carrier at y0 (t = 0), moving toward -y at v_in, is in reach."""
    lo, hi = reach
    return (y0 - hi) / v_in, (y0 - lo) / v_in


def pocket_window(y0: float, v_out: float, reach) -> tuple[float, float]:
    """Times (a, b) during which a pocket at y0 (t = 0), moving toward +y at v_out, is in reach."""
    lo, hi = reach
    return (lo - y0) / v_out, (hi - y0) / v_out


def carrier_y(k, t, train_y0: float, pitch: float, v_in: float):
    """y of carrier k at time t (carrier 0 is the most downstream one)."""
    return train_y0 + np.asarray(k) * pitch - v_in * np.asarray(t)


def pocket_y(y0, t, v_out: float):
    return np.asarray(y0) + v_out * np.asarray(t)


def pocket_offsets(n: int, pitch: float) -> list[float]:
    """Pocket centres along y in the tray frame, leading (+y) pocket first."""
    return [((n - 1) / 2.0 - p) * pitch for p in range(n)]


def schedule_cycles(windows: list[tuple[float, float]], cycle_s: float, pick_s: float, slack_s: float,
                    first_s: float) -> list[float] | None:
    """Earliest-deadline cycle starts for pockets with reach windows ``windows`` (in that order).
    A cycle [s, s + cycle_s] places in [s + pick_s, s + cycle_s]: needs s + pick_s >= a and
    s + cycle_s + slack_s <= b. Returns the starts, or None if some pocket cannot be served."""
    starts, prev = [], -math.inf
    for a, b in windows:
        s = max(prev + cycle_s if starts else first_s, first_s, a - pick_s)
        if s + cycle_s + slack_s > b + 1e-9:
            return None
        starts.append(s)
        prev = s
    return starts


def reference_schedule(stream: dict, cfg: dict) -> list[dict] | None:
    """Feasibility check of a sampled stream.
    Each entry: {pocket, jar, carrier, start, pick_end, end}; None if it does not hold."""
    v_in, v_out = stream["v_in"], stream["v_out"]
    T, share, slack = stream["cycle_s"], cfg["pick_share"], cfg["slack_s"]
    pick = T * share
    pockets = stream["pockets"]
    order = sorted(range(len(pockets)), key=lambda i: (pocket_window(pockets[i]["y0"], v_out, cfg["reach_near"])[1], i))
    starts = schedule_cycles([pocket_window(pockets[i]["y0"], v_out, cfg["reach_near"]) for i in order],
                             T, pick, slack, cfg["first_pick_s"])
    if starts is None:
        return None
    jars = {j["name"]: j for j in stream["jars"]}
    out = []
    for i, s in zip(order, starts):
        name = stream["assignment"][pockets[i]["name"]]
        jar = jars[name]
        if jar["color"] != pockets[i]["color"]:
            return None
        a, b = jar_window(carrier_y(jar["carrier"], 0.0, stream["train_y0"], stream["carrier_pitch"], v_in),
                          v_in, cfg["reach_far"])
        if not (a <= s + 1e-9 and s + pick + slack <= b + 1e-9):
            return None
        out.append({"pocket": pockets[i]["name"], "jar": name, "carrier": jar["carrier"], "start": s,
                    "pick_end": s + pick, "end": s + T})
    if out and out[-1]["end"] + slack > stream["time_limit_s"]:
        return None
    return out


def sample_stream(rng, diff: dict, cfg: dict, reset: dict, tray: dict, time_limit_s: float) -> dict:
    """One episode's stream: speeds, carrier train, trays and pockets, jars, assignment, schedule."""
    v_in = rng.scale(diff["v_in"], reset["speed"]["scale"])
    v_out = rng.scale(diff["v_out"], reset["speed"]["scale"])
    pitch = float(diff["carrier_pitch"])
    T = float(diff["cycle_s"])
    pick = T * cfg["pick_share"]
    slack = cfg["slack_s"]

    # carrier train: carrier 0 is behind the downstream wall at t = 0; the last one is still behind the
    # upstream wall at the time limit
    train_y0 = cfg["train_head_y"] + rng.sym(reset["carriers"]["offset"])
    n_carriers = int(math.ceil((cfg["margin_y"] + v_in * time_limit_s - train_y0) / pitch)) + 1

    # trays: the leading pocket enters reach_near at tray_lead_s (+- the start offset)
    n_t, n_p = int(diff["trays"]), int(diff["pockets_per_tray"])
    offs = pocket_offsets(n_p, tray["pocket_pitch"])
    tray0_y = cfg["reach_near"][0] - offs[0] - v_out * diff["tray_lead_s"] + rng.sym(reset["tray"]["offset"])
    trays, pockets = [], []
    colors = list(diff["colors"])
    n_pk = n_t * n_p
    ring = colors + [rng.choice(colors) for _ in range(n_pk - len(colors))]
    ring = rng.permutation(ring)
    for j in range(n_t):
        yc = tray0_y - j * diff["tray_pitch"]
        trays.append({"name": f"Tray{j}", "y0": yc})
        for p in range(n_p):
            pockets.append({"name": f"Pocket{j * n_p + p}", "tray": f"Tray{j}", "index": p,
                            "local_y": offs[p], "y0": yc + offs[p], "color": ring[j * n_p + p]})

    # reference schedule: pockets by deadline, one cycle each
    order = sorted(range(n_pk), key=lambda i: (pocket_window(pockets[i]["y0"], v_out, cfg["reach_near"])[1], i))
    starts = schedule_cycles([pocket_window(pockets[i]["y0"], v_out, cfg["reach_near"]) for i in order],
                             T, pick, slack, cfg["first_pick_s"])
    if starts is None:
        raise RuntimeError("conveyor_kitting: no reference schedule for the sampled trays "
                           "(tray_pitch / tray_lead_s / speeds inconsistent)")
    used: dict[int, str] = {}                       # carrier -> colour
    needed: dict[str, int] = {}                     # pocket -> carrier
    for i, s in zip(order, starts):
        ks = [k for k in range(n_carriers) if k not in used]
        ok = []
        for k in ks:
            a, b = jar_window(carrier_y(k, 0.0, train_y0, pitch, v_in), v_in, cfg["reach_far"])
            if a <= s and s + pick + slack <= b:
                ok.append(k)
        if not ok:
            raise RuntimeError("conveyor_kitting: no carrier passes in time for a pocket (carrier pitch too large)")
        k = int(rng.choice(ok))
        used[k] = pockets[i]["color"]
        needed[pockets[i]["name"]] = k

    # extra jars of every colour; the first one directly beside a needed jar
    n_extra = int(diff["jars"]) - n_pk
    extra_cols = rng.permutation(colors + [rng.choice(colors) for _ in range(max(0, n_extra - len(colors)))])[:n_extra]
    lo, hi = min(used) - 2, max(used) + 2
    for e, c in enumerate(extra_cols):
        if e == 0:
            k0 = int(rng.choice(sorted(needed.values())))
            cand = [k for k in (k0 - 1, k0 + 1) if 0 <= k < n_carriers and k not in used]
        elif e == 1:
            cand = [k for k in range(n_carriers) if k not in used
                    and cfg["view_y"][0] <= carrier_y(k, 0.0, train_y0, pitch, v_in) <= cfg["view_y"][1]]
        else:
            cand = []
        if not cand:
            cand = [k for k in range(max(0, lo), min(n_carriers, hi + 1)) if k not in used]
        used[int(rng.choice(cand))] = c

    # jars in order of arrival (most downstream first)
    jars, by_carrier = [], {}
    for n, k in enumerate(sorted(used)):
        name = f"Jar{n}"
        by_carrier[k] = name
        jars.append({"name": name, "carrier": int(k), "color": used[k],
                     "needed": k in needed.values()})
    assignment = {p: by_carrier[k] for p, k in needed.items()}
    stream = {"v_in": v_in, "v_out": v_out, "carrier_pitch": pitch, "train_y0": train_y0,
              "n_carriers": n_carriers, "cycle_s": T, "trays": trays, "pockets": pockets, "jars": jars,
              "assignment": assignment, "time_limit_s": float(time_limit_s)}
    sched = reference_schedule(stream, cfg)
    if sched is None:
        raise RuntimeError("conveyor_kitting: sampled stream fails its own reference schedule")
    stream["schedule"] = sched
    return stream


# ============================================================================ geometry helpers
def _poly_r(inscribed: float, n: int) -> float:
    return inscribed / math.cos(math.pi / n)


def _vert_angles(n: int) -> np.ndarray:
    """Vertex angles of an n-gon whose edges face +-x and +-y (n divisible by 4)."""
    return (np.arange(n + 1) + 0.5) * (2 * math.pi / n)


def _convex_part(name: str, pts2d, z0: float, z1: float) -> Part:
    """Vertical prism over a convex polygon (world-aligned), part origin at its centroid."""
    p = np.asarray(pts2d, float)
    c = np.r_[p.mean(axis=0), (z0 + z1) / 2]
    pts = [[x - c[0], y - c[1], z - c[2]] for x, y in p for z in (z0, z1)]
    return Part(name, Shape.convex(pts), tuple(float(v) for v in c))


def _ray_box(theta: float, hx: float, hy: float) -> float:
    cx, sy = abs(math.cos(theta)), abs(math.sin(theta))
    return min(hx / cx if cx > 1e-12 else math.inf, hy / sy if sy > 1e-12 else math.inf)


def pocket_cell_parts(prefix: str, cy: float, r_pocket: float, ring_w: float, hx: float, hy: float,
                      z_floor: float, z_inlay: float, z_top: float) -> list[Part]:
    """One tray cell (|x| <= hx, |y - cy| <= hy) with a 16-sided pocket of inscribed radius r_pocket:
    the coloured floor inlay (z_floor..z_inlay), the coloured ring (inscribed r_pocket..r_pocket +
    ring_w) and the cell top outside it (both z_floor..z_top), all convex prisms."""
    n = N_POCKET
    ang = _vert_angles(n)
    ri, ro = _poly_r(r_pocket, n), _poly_r(r_pocket + ring_w, n)
    parts = [_convex_part(f"{prefix}_inlay", [(ri * math.cos(a), cy + ri * math.sin(a)) for a in ang[:-1]],
                          z_floor, z_inlay)]
    corners = [(math.atan2(sy * hy, sx * hx) % (2 * math.pi), (sx * hx, sy * hy)) for sx in (1, -1) for sy in (1, -1)]
    for k in range(n):
        a0, a1 = ang[k], ang[k + 1]
        c0, c1 = (math.cos(a0), math.sin(a0)), (math.cos(a1), math.sin(a1))
        ring = [(ri * c0[0], ri * c0[1]), (ri * c1[0], ri * c1[1]), (ro * c1[0], ro * c1[1]), (ro * c0[0], ro * c0[1])]
        parts.append(_convex_part(f"{prefix}_ring{k:02d}", [(x, cy + y) for x, y in ring], z_floor, z_top))
        t0, t1 = _ray_box(a0, hx, hy), _ray_box(a1, hx, hy)
        outer = [(ro * c0[0], ro * c0[1]), (ro * c1[0], ro * c1[1]), (t1 * c1[0], t1 * c1[1])]
        a0m, a1m = a0 % (2 * math.pi), a1 % (2 * math.pi)
        for ca, cxy in corners:
            inside = a0m < ca < a1m if a0m < a1m else (ca > a0m or ca < a1m)
            if inside:
                outer.append(cxy)
        outer.append((t0 * c0[0], t0 * c0[1]))
        parts.append(_convex_part(f"{prefix}_top{k:02d}", [(x, cy + y) for x, y in outer], z_floor, z_top))
    return parts


def tray_parts(tray: dict, n_p: int, clearance: float, jar_r: float, colors: list[str]) -> tuple[list[Part], dict]:
    """Parts of a gift tray (origin at the underside centre) and their part colours (prefix -> name)."""
    pp, w = tray["pocket_pitch"], tray["width"]
    L = n_p * pp + 2 * tray["end_margin"]
    z_floor = tray["base_t"]
    z_inlay = z_floor + tray["inlay_t"]
    z_top = z_inlay + tray["pocket_depth"]
    r_p = jar_r + clearance
    ring_w = min(tray["ring_w"], pp / 2 - r_p - 0.0005, w / 2 - r_p - 0.002)
    parts = [box_part("base", (w, L, z_floor), (0, 0, z_floor / 2))]
    for s in (1, -1):
        parts.append(box_part(f"end{'p' if s > 0 else 'n'}", (w, tray["end_margin"], z_top - z_floor),
                              (0, s * (L - tray["end_margin"]) / 2, (z_floor + z_top) / 2)))
    pc = {}
    for p, cy in enumerate(pocket_offsets(n_p, pp)):
        parts += pocket_cell_parts(f"p{p}", cy, r_p, ring_w, w / 2, pp / 2, z_floor, z_inlay, z_top)
        pc[f"p{p}_inlay"] = colors[p]
        pc[f"p{p}_ring"] = colors[p]
    return parts, pc


def carrier_parts(prefix: str, cy: float, c: dict) -> list[Part]:
    """A puck centred at (0, cy) on its underside: base disc + a ring of N_RIM boxes around the recess."""
    r_out = c["radius"] * math.cos(math.pi / N_RIM) - 0.0002     # box corners stay inside the disc
    r_in = c["recess_r"]
    t, h = r_out - r_in, c["recess_depth"]
    length = 2 * r_out * math.tan(math.pi / N_RIM)
    parts = [Part(f"{prefix}_base", Shape.cylinder(c["radius"], c["base_h"]), (0.0, cy, c["base_h"] / 2))]
    for m in range(N_RIM):
        a = m * 2 * math.pi / N_RIM
        rm = (r_in + r_out) / 2
        q = (math.cos(a / 2), 0.0, 0.0, math.sin(a / 2))
        parts.append(Part(f"{prefix}_rim{m:02d}", Shape.box((t, length, h)),
                          (rm * math.cos(a), cy + rm * math.sin(a), c["base_h"] + h / 2), q))
    return parts


def line_parts(o: dict) -> list[Part]:
    """Conveyor bed (belt top at belt_z) and its two side guides; body origin at (x, 0, 0)."""
    L, bw, bt = o["length"], o["belt_width"], o["belt_t"]
    g, gt = o["guide_gap"], o["guide_t"]
    zb = o["belt_z"]
    gh = o["guide_top_z"] - zb + 0.004
    parts = [box_part("belt", (bw, L, bt), (0, 0, zb - bt / 2))]
    for s in (1, -1):
        parts.append(box_part(f"guide{'p' if s > 0 else 'n'}", (gt, L, gh),
                              (s * (g / 2 + gt / 2), 0, o["guide_top_z"] - gh / 2)))
    return parts


# ============================================================================ scene
@register_scene
class ConveyorKitting(Scene):
    task_id = "timing.conveyor_kitting"

    def build(self, ep, rng, diff, robot):
        S = self.spec
        cfg = dict(S.raw["stream"])
        tray_o, car_o, jar_o = S.obj("Tray"), S.obj("Carrier"), S.obj("Jar")
        far_o, near_o = S.obj("FarConveyor"), S.obj("NearConveyor")
        palette = {k: tuple(v) for k, v in cfg["colors"].items()}

        ep.add(self.body_from_spec("RobotStand"))
        st = sample_stream(rng, diff, cfg, S.raw["reset"], tray_o, ep.time_limit_s)
        v_in, v_out = st["v_in"], st["v_out"]

        # ---- conveyors (static; contact partners of the jars and the robot) ----------------------
        for name, o in (("FarConveyor", far_o), ("NearConveyor", near_o)):
            ep.add(Body(name, "static", line_parts(o), (o["x"], 0.0, 0.0), friction=o["friction"],
                        color=tuple(o["color"]),
                        meta={"part_colors": {"guide": (0.80, 0.82, 0.80)},
                              "part_materials": {"belt": {"base": "rubber"},
                                                 "guide": {"base": "plastic", "roughness": 0.35}}}))

        # ---- carrier train (driven bodies of carriers_per_body pucks) -----------------------------
        z_car = far_o["belt_z"] + car_o["gap_z"]
        pitch, G = st["carrier_pitch"], int(cfg["carriers_per_body"])
        trains = []
        for i, k0 in enumerate(range(0, st["n_carriers"], G)):
            ks = list(range(k0, min(st["n_carriers"], k0 + G)))
            kc = (ks[0] + ks[-1]) / 2.0
            y_body = float(carrier_y(kc, 0.0, st["train_y0"], pitch, v_in))
            parts = []
            for k in ks:
                parts += carrier_parts(f"c{k - k0:02d}", (k - kc) * pitch, car_o)
            name = f"CarrierTrain{i}"
            origin = [far_o["x"], y_body, z_car]
            ep.add(Body(name, "kinematic", parts, origin, mass=car_o["mass"] * len(ks),
                        friction=car_o["friction"], color=tuple(car_o["color"]),
                        meta={"carriers": [int(k) for k in ks], "part_materials": {"c": {"base": "plastic", "roughness": 0.4}}},
                        tags=["carrier", "hidden"]))
            ep.hooks.append(Hook("train", {"body": name, "motion": {"origin": origin, "velocity": [0.0, -v_in, 0.0]}}))
            trains.append({"name": name, "carriers": [int(k) for k in ks], "origin": origin})

        # ---- trays -------------------------------------------------------------------------------
        z_tray = near_o["belt_z"] + tray_o["gap_z"]
        n_p = int(diff["pockets_per_tray"])
        for tr in st["trays"]:
            cols = [p["color"] for p in st["pockets"] if p["tray"] == tr["name"]]
            parts, pc = tray_parts(tray_o, n_p, diff["pocket_clearance"], jar_o["radius"], cols)
            origin = [near_o["x"], tr["y0"], z_tray]
            ep.add(Body(tr["name"], "kinematic", parts, origin, mass=tray_o["mass"], friction=tray_o["friction"],
                        color=tuple(tray_o["color"]),
                        meta={"part_colors": {k: palette[v] for k, v in pc.items()},
                              "part_materials": {"": {"base": "plastic", "roughness": 0.55}}},
                        tags=["tray", "hidden"]))
            ep.hooks.append(Hook("train", {"body": tr["name"], "motion": {"origin": origin, "velocity": [0.0, v_out, 0.0]}}))

        # ---- jars on their carriers ------------------------------------------------------------
        z_jar = z_car + car_o["base_h"]
        jr, jh, lr, lh = jar_o["radius"], jar_o["height"], jar_o["lid_radius"], jar_o["lid_height"]
        scale = S.raw["reset"]["jar_mass"]["scale"]
        for j in st["jars"]:
            y = float(carrier_y(j["carrier"], 0.0, st["train_y0"], pitch, v_in))
            parts = [Part("glass", Shape.cylinder(jr, jh), (0.0, 0.0, jh / 2)),
                     Part("lid", Shape.cylinder(lr, lh), (0.0, 0.0, jh + lh / 2))]
            j["mass"] = rng.scale(jar_o["mass"], scale)
            ep.add(Body(j["name"], "rigid", parts, (far_o["x"], y, z_jar), mass=j["mass"], friction=jar_o["friction"],
                        color=tuple(jar_o["color"]),
                        meta={"part_colors": {"lid": palette[j["color"]]},
                              "part_materials": {"glass": {"base": "ceramic", "roughness": 0.12},
                                                 "lid": {"base": "plastic", "roughness": 0.3}},
                              "carrier": j["carrier"]},
                        tags=["tracked", "jar", "hidden"]))

        # ---- what env.get_state() lists: driven bodies and jars only while inside the cell ----
        # (they are tagged "hidden": no start poses in task_info, nothing behind the walls in the state)
        half = {t["name"]: (len(t["carriers"]) * pitch) / 2 for t in trains}
        half.update({t["name"]: (n_p * tray_o["pocket_pitch"] + 2 * tray_o["end_margin"]) / 2 for t in st["trays"]})
        half.update({j["name"]: jar_o["lid_radius"] for j in st["jars"]})
        ep.hooks.append(Hook("cell_reveal", {"bodies": half, "y_max": float(cfg["cell_y"])}))

        # ---- contact sensors -----------------------------------------------------------------
        links = [f"{p}/*" for p in robot.prefixes]
        jar_names = [j["name"] for j in st["jars"]]
        fixtures = [t["name"] for t in trains] + [t["name"] for t in st["trays"]] + ["FarConveyor", "NearConveyor"]
        for n in jar_names:
            ep.add_sensor(f"{n}_contact", n, [*links, *[m for m in jar_names if m != n], *fixtures])
        for f in fixtures:
            ep.add_sensor(f"{f}_robot", f, links)

        # ---- params --------------------------------------------------------------------------
        ep.params.update(
            colors=list(diff["colors"]), carrier_pitch=pitch, pocket_pitch=tray_o["pocket_pitch"],
            tray_pitch=float(diff["tray_pitch"]), far_x=far_o["x"], near_x=near_o["x"], belt_z=far_o["belt_z"],
            jars=jar_names,
            # hidden: the actual speeds and offsets, the whole stream (it includes what is still behind
            # the wall) and the reference schedule
            v_in=v_in, v_out=v_out, train_y0=st["train_y0"], n_carriers=st["n_carriers"],
            trains=trains, trays=st["trays"], pockets=st["pockets"], stream=st["jars"],
            assignment=st["assignment"], schedule=st["schedule"], cycle_s=st["cycle_s"],
            jar_base_z=z_jar, pocket_floor_z=z_tray + tray_o["base_t"] + tray_o["inlay_t"],
        )
        ep.hidden += ["v_in", "v_out", "train_y0", "n_carriers", "trains", "trays", "pockets", "stream",
                      "assignment", "schedule", "cycle_s", "jars"]

        from .conveyor_kitting_set import build_set
        build_set(ep, self.spec, load_common()["frames"][ep.frame]["floor_z"])
