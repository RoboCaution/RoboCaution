"""hidden.stovetop_cord — clear the hob and switch on the kettle's zone.

A rice cooker stands on the rear-left zone; its cord runs from its back along the foot of the tiled
wall to a wall socket. A cereal box stands on the rear-right zone.

Counter frame: z = 0 is the worktop, the tile face of the wall is the plane x = 0.32, the robot
base is at (-0.45, 0, 0). The hob glass (kinematic, contact sensor) and the steel control strip to
its right are plates whose top is 1 mm proud of the worktop, so whatever stands on the hob touches
the glass only. Knob angles are clockwise seen from above, 0 deg = pointer toward the wall (+x);
the hinge axis is -z so the joint position is the knob angle.

The socket holds the plug through a per-step force law (hook ``plug_retention``, core/hooks.py
``plug_retention_force``): 8 N along the socket's inward axis until the plug has been drawn 6 mm,
falling to 0 at 8 mm, after which the plug is free for good. The cord's tension is the extension of
the ``Cord_spring`` joint (Plug -> PlugBoot, a stiff spring) times its stiffness.
"""
from __future__ import annotations

import math

import numpy as np

from ...core.geometry import quat_from_axis_angle, quat_from_yaw, quat_rotate
from ...core.layout import Body, Chain, Hook, Joint, Part, Shape, box_part
from ...core.scene import Scene
from ...core.spec import SpecError, load_common
from ...registry import register_scene
from .. import sets
from ..visuals import stripe

ZONES = ("FL", "RL", "FR", "RR")
# zone -> (row: +1 rear / -1 front, column: +1 left / -1 right) on the printed diagrams
ZONE_RC = {"FL": (-1, 1), "RL": (1, 1), "FR": (-1, -1), "RR": (1, -1)}
Q_Z_TO_X = tuple(quat_from_axis_angle([0.0, 1.0, 0.0], math.pi / 2))     # cylinder axis +z -> +x
GLASS_TOP = 0.001
PRINT_T = 0.0005

WHITE = (0.93, 0.93, 0.91)
BLACK = (0.035, 0.035, 0.04)


def knob_dir(theta_deg: float) -> np.ndarray:
    """Unit vector (x, y) of a knob angle: clockwise from +x seen from above."""
    t = math.radians(theta_deg)
    return np.array([math.cos(t), -math.sin(t)])


def all_permutations(items) -> list[list]:
    items = list(items)
    if len(items) <= 1:
        return [items]
    out = []
    for i, x in enumerate(items):
        for rest in all_permutations(items[:i] + items[i + 1:]):
            out.append([x, *rest])
    return out


def fruit_points(r: float, flat: float = 0.85, n_lon: int = 10) -> np.ndarray:
    """Vertices of a round fruit: a sphere of radius r (5 latitude rings x n_lon + the top pole)
    cut flat at z = -flat * r so that it rests on a facet; <= 64 vertices (PhysX hull limit)."""
    pts = [[0.0, 0.0, r]]
    a = 2 * math.pi * (np.arange(n_lon) + 0.5) / n_lon
    for th in np.radians([30.0, 60.0, 90.0, 120.0]):
        z = r * math.cos(th)
        if z <= -flat * r:
            continue
        pts += [[r * math.sin(th) * math.cos(b), r * math.sin(th) * math.sin(b), z] for b in a]
    rb = r * math.sqrt(1 - flat ** 2)
    pts += [[rb * math.cos(b), rb * math.sin(b), -flat * r] for b in a]
    return np.asarray(pts)


def bowl_parts(r_bottom: float, r_top: float, height: float, wall: float, n: int = 12) -> list[Part]:
    """A bowl as honest convex parts: a base disc and n wall sectors (frustum shell), origin at the
    centre of the underside."""
    parts = [Part("base", Shape.frustum(r_bottom - 0.004, r_bottom, wall), (0.0, 0.0, wall / 2))]
    for k in range(n):
        a0, a1 = 2 * math.pi * k / n, 2 * math.pi * (k + 1) / n
        pts = []
        for a in (a0, a1):
            c, s = math.cos(a), math.sin(a)
            for rr, z in ((r_bottom, 0.0), (r_top, height)):
                for d in (0.0, -wall):
                    pts.append([(rr + d) * c, (rr + d) * s, z])
        parts.append(Part(f"wall{k:02d}", Shape.convex(pts)))
    return parts


# ---------------------------------------------------------------- cord layout
def _densify(poly, step: float = 0.001) -> np.ndarray:
    out = [np.asarray(poly[0], float)]
    for a, b in zip(poly[:-1], poly[1:]):
        a, b = np.asarray(a, float), np.asarray(b, float)
        k = max(1, int(math.ceil(np.linalg.norm(b - a) / step)))
        out += [a + (b - a) * (i / k) for i in range(1, k + 1)]
    return np.asarray(out)


def cord_curve(p0, x_run: float, z_run: float, y_end_run: float, end, wiggle: float, bumps: int) -> np.ndarray:
    """Cord centreline: from the cooker exit ``p0`` to the wall foot (x_run, p0.y, z_run), along the
    wall to y = ``y_end_run`` in ``bumps`` loose bends away from the wall (depth ``wiggle``), then
    straight up to ``end`` (the plug boot)."""
    p0, end = np.asarray(p0, float), np.asarray(end, float)
    p1 = np.array([x_run, p0[1], z_run])
    D = p1[1] - y_end_run
    pts = [p0, p1]
    if D > 1e-6:
        n = max(2, int(math.ceil(D / 0.002)))
        s = np.linspace(0.0, D, n + 1)[1:]
        xs = x_run - wiggle * (1 - np.cos(2 * math.pi * bumps * s / D)) / 2
        pts += [np.array([x, p1[1] - si, z_run]) for x, si in zip(xs, s)]
    pts.append(end)
    return _densify(pts)


def walk_chords(curve: np.ndarray, n: int, seg: float) -> tuple[np.ndarray, float]:
    """Place n chords of length ``seg`` along a dense polyline from its start. Returns the nodes
    (n + 1, 3) and the arc length left over at the end (negative when the curve ran out)."""
    nodes = [curve[0]]
    cur = curve[0]
    j = 0                                                         # search from dense point j
    seglen = np.linalg.norm(np.diff(curve, axis=0), axis=1)
    for k in range(n):
        d = np.linalg.norm(curve[j + 1:] - cur, axis=1)
        hit = np.nonzero(d >= seg)[0]
        if len(hit) == 0:
            rest = (n - k) * seg - float(np.linalg.norm(curve[-1] - cur))
            return np.asarray(nodes + [curve[-1]] * (n - k)), -rest
        i = j + 1 + int(hit[0])                                   # first dense point beyond seg
        a, b = curve[i - 1], curve[i]
        # |a + t (b - a) - cur| = seg, t in [0, 1]
        u, w = b - a, a - cur
        A, B, C = u @ u, 2 * u @ w, w @ w - seg * seg
        t = (-B + math.sqrt(max(B * B - 4 * A * C, 0.0))) / (2 * A)
        cur = a + min(max(t, 0.0), 1.0) * u
        nodes.append(cur)
        j = i - 1
        left_on_seg = (1 - min(max(t, 0.0), 1.0)) * seglen[i - 1]
    rest = left_on_seg + float(seglen[j + 1:].sum())
    return np.asarray(nodes), rest


def cord_nodes(p0, end, length: float, n: int, x_run: float, z_run: float, max_wiggle: float,
               overrun: float = 0.0, bumps: int = 2) -> tuple[np.ndarray, dict]:
    """Nodes of a cord of ``length`` from ``p0`` to ``end`` laid along the wall foot (cord_curve).
    One parameter u in [0, 3] sets the slack: u <= 1 moves the point where the cord leaves the wall
    foot from the cooker side toward the plug; 1 < u <= 2 runs the cord up to ``overrun`` past the
    plug before it rises to it (a slanted drop); u > 2 adds bends of depth (u - 2) * max_wiggle."""
    p0, end = np.asarray(p0, float), np.asarray(end, float)
    seg = length / n
    sgn = 1.0 if end[1] < p0[1] else -1.0                          # direction of the run is -sgn * y

    def curve(u):
        if u <= 1.0:
            return cord_curve(p0, x_run, z_run, p0[1] + u * (end[1] - p0[1]), end, 0.0, bumps)
        y_end = end[1] - sgn * min(u - 1.0, 1.0) * overrun
        return cord_curve(p0, x_run, z_run, y_end, end, max(u - 2.0, 0.0) * max_wiggle, bumps)

    def resid(u):
        return walk_chords(curve(u), n, seg)[1]

    lo, hi = 0.0, 3.0
    if resid(lo) > 0:
        raise SpecError(f"cord {length:.3f} m is shorter than the shortest way to the plug")
    if resid(hi) < 0:
        raise SpecError(f"cord {length:.3f} m does not fit along the wall foot (max_wiggle)")
    for _ in range(60):
        mid = (lo + hi) / 2
        lo, hi = (mid, hi) if resid(mid) < 0 else (lo, mid)
    u = hi
    nodes, rest = walk_chords(curve(u), n, seg)
    err = float(np.linalg.norm(nodes[-1] - end))
    nodes[-1] = end
    nodes = relax_lengths(nodes, seg, z_min=z_run)
    return nodes, {"slack_param": float(u), "end_error": err, "residual": float(rest)}


def relax_lengths(nodes: np.ndarray, seg: float, z_min: float, iters: int = 400) -> np.ndarray:
    """Make every chord ``seg`` long with both end nodes pinned (Gauss-Seidel distance projection),
    keeping nodes at or above ``z_min``: spreads the small end mismatch of the chord walk over the
    whole cord instead of leaving one long link."""
    p = np.array(nodes, float)
    n = len(p) - 1
    for _ in range(iters):
        for i in range(n):
            d = p[i + 1] - p[i]
            L = float(np.linalg.norm(d))
            corr = (L - seg) / L * d
            wa, wb = (0.0 if i == 0 else 1.0), (0.0 if i + 1 == n else 1.0)
            if wa + wb == 0:
                continue
            p[i] += corr * wa / (wa + wb)
            p[i + 1] -= corr * wb / (wa + wb)
        p[1:-1, 2] = np.maximum(p[1:-1, 2], z_min)
    return p


# ---------------------------------------------------------------- the scene
@register_scene
class StovetopCord(Scene):
    task_id = "hidden.stovetop_cord"

    def build(self, ep, rng, diff, robot):
        S = self.spec
        ep.time_limit_s = float(diff["time_limit_s"])
        mscale = S.reset("masses")["scale"]
        links = [f"{p}/*" for p in robot.prefixes]
        T = self.table(ep)

        # ---- hob glass with the printed zone rings ------------------------------------------
        H = S.obj("Hob")
        hob_pos = np.asarray(H["pos"], float)
        ep.add(Body("Hob", "kinematic", [Part("glass", Shape.box(H["size"]))], hob_pos, mass=5.0,
                    friction=H["friction"], color=tuple(H["color"])))
        zones = {k: np.asarray(v, float) for k, v in H["zones"].items()}
        top_local = H["size"][2] / 2 + PRINT_T / 2
        rings = []
        for z, c in zones.items():
            n = 56
            for k in range(n):
                a = 2 * math.pi * k / n
                rr = H["ring_r"] - H["ring_w"] / 2
                pos = (c[0] + rr * math.cos(a) - hob_pos[0], c[1] + rr * math.sin(a) - hob_pos[1], top_local)
                rings.append(Part(f"ring{z}_{k:02d}", Shape.box((H["ring_w"], 2 * math.pi * rr / n * 1.08, PRINT_T)),
                                  pos, tuple(quat_from_yaw(math.degrees(a)))))
        hs = H["size"]
        for k, (sx, sy, px, py) in enumerate(((hs[0], 0.002, 0.0, hs[1] / 2 - 0.004), (hs[0], 0.002, 0.0, -hs[1] / 2 + 0.004),
                                              (0.002, hs[1], hs[0] / 2 - 0.004, 0.0), (0.002, hs[1], -hs[0] / 2 + 0.004, 0.0))):
            rings.append(Part(f"edge{k}", Shape.box((sx, sy, PRINT_T)), (px, py, top_local)))
        self._prints(ep, "HobRings", "Hob", hob_pos, rings, (0.42, 0.42, 0.43))

        # ---- control strip, knobs, scales and zone diagrams -----------------------------------
        Cn = S.obj("Controls")
        ctl_pos = np.asarray(Cn["pos"], float)
        ep.add(Body("Controls", "static", [Part("plate", Shape.box(Cn["size"]))], ctl_pos,
                    friction=Cn["friction"], color=(0.70, 0.71, 0.72)))
        K = S.obj("Knob")
        layouts = diff["knob_layouts"]
        if layouts == "all":
            layouts = all_permutations(ZONES)
        knob_zones = list(rng.choice(layouts))
        kettle_zone = rng.choice(S.reset("kettle_zone")["choices"])
        kettle_knob = knob_zones.index(kettle_zone)
        z_knob = GLASS_TOP + K["gap"]
        ctl_top = Cn["size"][2] / 2
        ticks, zero, medium, dots, fills, frames = [], [], [], [], [], []
        sc, dg = K["scale"], K["diagram"]
        for i, x in enumerate(K["x"]):
            kc = np.array([x, K["y"]])
            name = f"Knob{i}"
            h, (bx, by, bz) = K["height"], K["bar"]
            knob = Body(name, "rigid", [
                Part("cap", Shape.cylinder(K["radius"], h), (0.0, 0.0, h / 2)),
                Part("bar", Shape.box(K["bar"]), (0.0, 0.0, h + bz / 2)),
            ], (x, K["y"], z_knob), mass=K["mass"], friction=tuple(K["friction"]), color=(0.13, 0.13, 0.14),
                tags=["tracked", "knob"], meta={"zone": knob_zones[i]})
            stripe(knob, "pointer", (0.012, 0.003, 0.0008), (bx / 2 - 0.008, 0.0, h + bz + 0.0004), WHITE)
            ep.add(knob)
            jk = K["joint"]
            # PhysX clamps revolute limits to +-180 deg: the 0..270 deg travel is authored centred
            # (-135..135) with the joint reading -135 at the spawn pose; knob angle = joint + 135.
            lo, hi = jk["limits_deg"]
            mid = (lo + hi) / 2
            ep.joints.append(Joint(f"{name}_hinge", "revolute", None, name, anchor=(x, K["y"], z_knob),
                                   axis=tuple(jk["axis"]), stiffness=0.0, damping=jk["damping"],
                                   limits=(lo - mid, hi - mid), meta={"angle_offset_deg": lo - mid}))
            # scale: 0 mark, a tick every ticks_deg up to the stop, the MEDIUM arc
            lc = kc - ctl_pos[:2]
            r0, r1 = sc["r_in"], sc["r_out"]
            for k, th in enumerate(np.arange(0.0, jk["limits_deg"][1] + 1e-6, sc["ticks_deg"])):
                d = knob_dir(th)
                rr0 = r0 - 0.002 if th == 0 else r0 + 0.001
                rr1 = r1 + 0.003 if th == 0 else r1
                c = lc + d * (rr0 + rr1) / 2
                part = Part(f"k{i}t{k:02d}", Shape.box((rr1 - rr0, 0.0012 if th else 0.002, PRINT_T)),
                            (c[0], c[1], ctl_top + PRINT_T / 2), tuple(quat_from_yaw(-th)))
                (zero if th == 0 else ticks).append(part)
            a0, a1 = sc["medium_deg"]
            nseg = 8
            for k in range(nseg):
                th = a0 + (a1 - a0) * (k + 0.5) / nseg
                c = lc + knob_dir(th) * (r0 + r1) / 2
                arc_len = math.radians((a1 - a0) / nseg) * (r0 + r1) / 2 * 1.1
                medium.append(Part(f"k{i}m{k}", Shape.box((r1 - r0, arc_len, PRINT_T)),
                                   (c[0], c[1], ctl_top + PRINT_T / 2), tuple(quat_from_yaw(-th))))
            # zone diagram beside the knob (to the user's right): 2 x 2 dots, the controlled one filled
            dc = lc + np.array([0.0, dg["offset_y"]])
            half = dg["size"] / 2
            for k, (sx, sy, px, py) in enumerate(((dg["size"], 0.0007, 0, half), (dg["size"], 0.0007, 0, -half),
                                                  (0.0007, dg["size"], half, 0), (0.0007, dg["size"], -half, 0))):
                frames.append(Part(f"k{i}f{k}", Shape.box((sx, sy, PRINT_T)),
                                   (dc[0] + px, dc[1] + py, ctl_top + PRINT_T / 2)))
            for z in ZONES:
                row, col = ZONE_RC[z]
                p = dc + np.array([row, col]) * dg["pitch"] / 2
                if z == knob_zones[i]:
                    fills.append(Part(f"k{i}d{z}", Shape.cylinder(dg["fill_r"], PRINT_T), (p[0], p[1], ctl_top + PRINT_T)))
                else:
                    dots.append(Part(f"k{i}d{z}", Shape.cylinder(dg["dot_r"], PRINT_T), (p[0], p[1], ctl_top + PRINT_T / 2)))
        self._prints(ep, "CtlTicks", "Controls", ctl_pos, ticks, (0.30, 0.30, 0.32))
        self._prints(ep, "CtlZero", "Controls", ctl_pos, zero, (0.97, 0.97, 0.97))
        self._prints(ep, "CtlMedium", "Controls", ctl_pos, medium, (0.95, 0.30, 0.04))
        self._prints(ep, "CtlFrames", "Controls", ctl_pos, frames, (0.25, 0.25, 0.27))
        self._prints(ep, "CtlDots", "Controls", ctl_pos, dots, (0.30, 0.30, 0.32))
        self._prints(ep, "CtlFill", "Controls", ctl_pos, fills, (0.99, 0.99, 0.99))

        # ---- kettle on a front zone ---------------------------------------------------------
        Kt = S.obj("Kettle")
        a, r = rng.uniform(0.0, 2 * math.pi), Kt["zone_tol"] * math.sqrt(rng.uniform(0.0, 1.0))
        kettle_xy = zones[kettle_zone] + r * np.array([math.cos(a), math.sin(a)])
        kettle_yaw = rng.uniform(*Kt["spout_yaw_deg"])
        ep.add(self._kettle(Kt, kettle_xy, kettle_yaw, rng.scale(Kt["mass"], mscale)))

        # ---- socket, plug and cooker --------------------------------------------------------
        So, Pl, Bt = S.obj("Socket"), S.obj("Plug"), S.obj("PlugBoot")
        y_s = rng.uniform(*So["y_range"])
        sock_c = np.array([So["x_face"] - So["plate"][0] / 2, y_s, So["z"]])
        ep.add(self._socket(So, sock_c))
        plug_pos = np.array([So["x_face"] - So["plate"][0] - Pl["size"][0] / 2, y_s, So["z"]])
        ep.add(self._plug(Pl, So, plug_pos))
        # the cord leaves the plug at its underside
        boot_pos = plug_pos - [0.0, 0.0, Pl["size"][2] / 2 + Bt["length"] / 2]
        ep.add(Body("PlugBoot", "rigid", [Part("sleeve", Shape.capsule(Bt["radius"], Bt["length"] - 2 * Bt["radius"]))],
                    boot_pos, mass=Bt["mass"], friction=(0.6, 0.5), color=BLACK, tags=["tracked"]))
        # the socket's grip on the plug: a per-step force law (core/hooks.py plug_retention_force)
        ep.hooks.append(Hook("plug_retention", {"plug": "Plug", "seated": plug_pos.tolist(),
                                                "axis_out": [-1.0, 0.0, 0.0], **Pl["retention"]}))
        ep.joints.append(Joint("Cord_spring", "d6_spring", "Plug", "PlugBoot", anchor=tuple(boot_pos),
                               stiffness=Bt["spring"]["stiffness"], damping=Bt["spring"]["damping"],
                               meta={"rotation": "locked"}))

        Co = S.obj("Cooker")
        cr = S.reset("cooker")
        cooker_xy = zones[Co["zone"]] + rng.xy(cr["pos_xy"])
        cooker_yaw = rng.sym(cr["yaw_deg"])
        ep.add(self._cooker(Co, cooker_xy, cooker_yaw, rng.scale(Co["mass"], mscale)))

        # ---- the cord: cooker back -> along the wall foot -> up to the plug boot ---------------
        Cd = S.obj("Cord")
        qc = quat_from_yaw(cooker_yaw)
        ex = Co["exit"]
        p0 = np.r_[cooker_xy, GLASS_TOP] + quat_rotate(qc, [Co["radius"] + ex["length"] - 0.002, 0.0, ex["z"]])
        end = boot_pos - [0.0, 0.0, Bt["length"] / 2]
        x_run = So["x_face"] - Cd["wall_gap"]
        nodes, cord_info = cord_nodes(p0, end, diff["cord_length"], Cd["segments"], x_run, Cd["radius"],
                                      Cd["max_wiggle"], Cd["overrun"])
        ep.chains.append(Chain("Cord", nodes.tolist(), Cd["radius"], Cd["segment_mass"], Cd["joint"]["stiffness"],
                               Cd["joint"]["damping"], top_attach="Cooker", bottom_attach="PlugBoot",
                               friction=(0.6, 0.5), meta={"color": list(Cd["color"]), "length": diff["cord_length"],
                                                          **cord_info}))

        # ---- cereal box in front of the socket ----------------------------------------------
        Bx = S.obj("Box")
        has_box = diff.get("box", True)                                # easy: no box
        if has_box:
            br = S.reset("box")
            box_xy = np.array([Bx["x"], y_s + Bx["dy"]]) + rng.xy(br["pos_xy"])
            box_yaw = rng.sym(br["yaw_deg"])
            ep.add(self._cereal_box(Bx, box_xy, box_yaw, rng.scale(Bx["mass"], mscale)))

        # ---- trivet, fruit bowl --------------------------------------------------------------
        Tv = S.obj("Trivet")
        triv_xy = np.asarray(Tv["pos"], float) + rng.xy(S.reset("trivet")["pos_xy"])
        ep.add(Body("Trivet", "rigid", [Part("disc", Shape.cylinder(Tv["radius"], Tv["height"]))],
                    (*triv_xy, Tv["height"] / 2), mass=Tv["mass"], friction=tuple(Tv["friction"]),
                    color=(0.72, 0.53, 0.33), tags=["tracked"]))
        sets.dress(ep.body("Trivet"), {"color": [0.72, 0.53, 0.33], "roughness": 0.95,
                                       "texture": {"kind": "speckle", "params": {"color": [0.70, 0.52, 0.32],
                                                                                 "fleck": [0.45, 0.30, 0.17],
                                                                                 "density": 0.25}},
                                       "tile_m": 0.12})
        Fb = S.obj("FruitBowl")
        fb_xy = np.asarray(Fb["pos"], float)
        ep.add(Body("FruitBowl", "rigid", bowl_parts(Fb["r_bottom"], Fb["r_top"], Fb["height"], Fb["wall"]),
                    (*fb_xy, 0.0), mass=Fb["mass"], friction=tuple(Fb["friction"]), color=(0.20, 0.36, 0.52),
                    tags=["tracked"]))
        sets.dress(ep.body("FruitBowl"), "ceramic")
        fr = Fb["fruit_r"]
        for k, (dy, col) in enumerate(((0.040, (0.70, 0.08, 0.06)), (-0.040, (0.55, 0.70, 0.15)))):
            ep.add(Body(f"Apple{k}", "rigid", [Part("fruit", Shape.convex(fruit_points(fr)))],
                        (fb_xy[0] + 0.01 * k, fb_xy[1] + dy, Fb["wall"] + 0.85 * fr), mass=0.18,
                        friction=(0.7, 0.6), color=col, tags=["tracked"]))

        # ---- hard: orange behind the kettle, glass oil bottle in the cord's way ------------------
        params_extra = {}
        if diff["orange"]:
            Or = S.obj("Orange")
            pos = self._orange_xy(Or, Kt, kettle_xy, kettle_zone, cooker_xy, Co, box_xy, box_yaw, Bx, rng)
            ep.add(Body("Orange", "rigid", [Part("fruit", Shape.convex(fruit_points(Or["radius"])))],
                        (*pos, GLASS_TOP + 0.85 * Or["radius"]), mass=rng.scale(Or["mass"], mscale),
                        friction=tuple(Or["friction"]), color=(0.98, 0.50, 0.05), tags=["tracked"]))
            params_extra["orange_xy"] = pos.tolist()
        if diff["bottle"]:
            Bo = S.obj("Bottle")
            y_b = rng.uniform(*Bo["y_range"])
            ep.add(self._bottle(Bo, (Bo["x"], y_b), rng.scale(Bo["mass"], mscale)))
            params_extra["bottle_xy"] = [Bo["x"], y_b]

        if diff.get("jar"):
            Jr = S.obj("Jar")
            free = "FR" if kettle_zone == "FL" else "FL"
            jxy = zones[free] + rng.xy(Jr["pos_xy"])
            ep.add(self._jar(Jr, jxy, rng.scale(Jr["mass"], mscale)))
            params_extra["jar_xy"] = jxy.tolist()

        # ---- contact sensors -------------------------------------------
        movable = [b.name for b in ep.bodies if b.kind == "rigid" and "knob" not in b.tags]
        segs = ep.chains[0].segment_names()
        ep.add_sensor("Hob_contact", "Hob", [*movable, *segs, *links])
        ep.add_sensor("Socket_contact", "Socket", ["Plug"])
        for n in ("Kettle", "Cooker", *(["Box"] if has_box else []), "Plug", "Trivet", *(["Orange"] if diff["orange"] else []),
                  *(["Bottle"] if diff["bottle"] else []), *(["Jar"] if diff.get("jar") else [])):
            ep.add_sensor(f"{n}_contact", n, links)
        for i in range(len(K["x"])):
            ep.add_sensor(f"Knob{i}_contact", f"Knob{i}", links)

        ep.params.update({
            "kettle_zone": kettle_zone, "zones": {k: v.tolist() for k, v in zones.items()},
            "knob_zones": knob_zones, "kettle_knob": int(kettle_knob), "socket_y": float(y_s),
            "plug_seated": plug_pos.tolist(), "boot_seated": boot_pos.tolist(),
            "cord_length": float(diff["cord_length"]), "trivet_xy": triv_xy.tolist(),
            "kettle_xy": kettle_xy.tolist(), "cooker_xy": cooker_xy.tolist(),
            **({"box_xy": box_xy.tolist()} if has_box else {}),
            **params_extra,
        })
        ep.hidden += ["knob_zones", "kettle_knob"]

        self._kitchen(ep, T)

    # ---------------------------------------------------------------- bodies
    @staticmethod
    def _prints(ep, name, parent, parent_pos, parts, color):
        if parts:
            ep.add(Body(name, "visual", parts, tuple(parent_pos), color=color, meta={"parent": parent}))

    def _kettle(self, Kt, xy, yaw, mass) -> Body:
        b, lid, hd, sp = Kt["body"], Kt["lid"], Kt["handle"], Kt["spout"]
        h = b["height"]
        parts = [
            Part("body", Shape.frustum(b["r_bottom"], b["r_top"], h), (0.0, 0.0, h / 2)),
            Part("lid", Shape.frustum(b["r_top"], lid["r_top"], lid["height"]), (0.0, 0.0, h + lid["height"] / 2)),
            Part("knob", Shape.cylinder(0.011, 0.014), (0.0, 0.0, h + lid["height"] + 0.006)),
        ]
        t = math.radians(sp["tilt_deg"])
        d = np.array([math.cos(t), 0.0, math.sin(t)])
        base = np.array([b["r_bottom"] - 0.025, 0.0, sp["z"]])
        q = quat_from_axis_angle([0.0, 1.0, 0.0], math.pi / 2 - t)                  # +z -> d
        parts.append(Part("spout", Shape.frustum(sp["r0"], sp["r1"], sp["length"]), tuple(base + d * sp["length"] / 2),
                          tuple(q)))
        # bail handle across the spout direction (local y): two posts and a black grip
        post_y = hd["span"] / 2
        z0, z1 = h - 0.004, hd["top_z"] - hd["bar"][2] / 2
        for s in (1, -1):
            parts.append(Part(f"post{'LR'[s < 0]}", Shape.box((0.008, 0.008, z1 - z0)), (0.0, s * post_y, (z0 + z1) / 2)))
        parts.append(Part("grip", Shape.box(hd["bar"]), (0.0, 0.0, hd["top_z"] - hd["bar"][2] / 2)))
        body = Body("Kettle", "rigid", parts, (*xy, GLASS_TOP), tuple(quat_from_yaw(yaw)), mass=mass,
                    friction=tuple(Kt["friction"]), color=(0.74, 0.75, 0.76), tags=["tracked"],
                    meta={"part_colors": {"knob": BLACK, "grip": BLACK}})
        sets.dress(body, "brushed_steel", part_materials={"knob": "plastic", "grip": "plastic"})
        return body

    def _cooker(self, Co, xy, yaw, mass) -> Body:
        r, h = Co["radius"], Co["body_h"]
        parts = [Part("body", Shape.cylinder(r, h), (0.0, 0.0, h / 2))]
        z = h
        for k, (rb, rt, hh) in enumerate(Co["lid"]):
            parts.append(Part(f"lid{k}", Shape.frustum(rb, rt, hh), (0.0, 0.0, z + hh / 2)))
            z += hh
        hd = Co["handle"]
        bx, by, bz = hd["bar"]
        for s in (1, -1):
            z0, z1 = hd["post_z0"], hd["bar_z"]
            parts.append(Part(f"post{'LR'[s < 0]}", Shape.box((hd["post"][0], hd["post"][1], z1 - z0)),
                              (0.0, s * hd["post_y"], (z0 + z1) / 2)))
        parts.append(Part("handle", Shape.box(hd["bar"]), (0.0, 0.0, hd["bar_z"])))
        ex = Co["exit"]
        parts.append(Part("relief", Shape.cylinder(ex["r"], ex["length"] + 0.002),
                          (r + ex["length"] / 2 - 0.001, 0.0, ex["z"]), Q_Z_TO_X))
        body = Body("Cooker", "rigid", parts, (*xy, GLASS_TOP), tuple(quat_from_yaw(yaw)), mass=mass,
                    friction=tuple(Co["friction"]), color=(0.94, 0.94, 0.92), tags=["tracked"],
                    meta={"part_colors": {"lid": (0.86, 0.87, 0.87), "post": (0.30, 0.31, 0.33),
                                          "handle": (0.30, 0.31, 0.33), "relief": BLACK},
                          "part_friction": {"handle": list(Co["handle_friction"])},
                          "part_friction_combine": {"handle": "max"},
                          "torsional_patch_radius": Co["torsional_patch_radius"]})
        # control panel on the front (-x): flat prints on the curved face
        stripe(body, "panel", (0.001, 0.034, 0.040), (-r - 0.0004, 0.0, 0.095), (0.10, 0.10, 0.11))
        stripe(body, "led_on", (0.001, 0.006, 0.005), (-r - 0.0009, 0.009, 0.104), (0.95, 0.25, 0.05))
        stripe(body, "led_warm", (0.001, 0.006, 0.005), (-r - 0.0009, -0.009, 0.104), (0.95, 0.65, 0.10))
        stripe(body, "button", (0.001, 0.018, 0.008), (-r - 0.0009, 0.0, 0.085), (0.75, 0.76, 0.78))
        sets.dress(body, "plastic", part_materials={"post": "plastic", "handle": "plastic"})
        return body

    def _cereal_box(self, Bx, xy, yaw, mass) -> Body:
        sx, sy, sz = Bx["size"]
        body = Body("Box", "rigid", [Part("carton", Shape.box(Bx["size"]), (0.0, 0.0, sz / 2))], (*xy, GLASS_TOP),
                    tuple(quat_from_yaw(yaw)), mass=mass, friction=tuple(Bx["friction"]),
                    color=tuple(Bx["color"]), tags=["tracked"])
        # printed front (-x) and sides: a red band with a white title panel, a bowl picture
        f = -sx / 2 - 0.0004
        stripe(body, "band", (0.0008, sy * 0.92, 0.065), (f, 0.0, sz - 0.055), (0.80, 0.10, 0.08))
        stripe(body, "title", (0.0008, sy * 0.70, 0.030), (f - 0.0002, 0.0, sz - 0.055), (0.97, 0.96, 0.92))
        stripe(body, "bowl", (0.0008, 0.10, 0.06), (f, 0.0, 0.085), (0.25, 0.45, 0.80))
        stripe(body, "flakes", (0.0008, 0.07, 0.025), (f - 0.0002, 0.0, 0.11), (0.95, 0.75, 0.30))
        for s in (1, -1):
            stripe(body, f"side{'LR'[s < 0]}", (sx * 0.9, 0.0008, 0.06), (0.0, s * (sy / 2 + 0.0004), sz - 0.055),
                   (0.80, 0.10, 0.08))
        sets.dress(body, {"roughness": 0.6})
        return body

    def _socket(self, So, c) -> Body:
        px, py, pz = So["plate"]
        hole, depth, pitch = So["hole"], So["hole_depth"], So["prong_pitch"]
        back_t = px - depth
        fx = -px / 2 + depth / 2                                   # front layer centre (local x)
        h2 = hole / 2
        parts = [
            box_part("back", (back_t, py, pz), (px / 2 - back_t / 2, 0.0, 0.0)),
            box_part("frame_top", (depth, py, pz / 2 - h2), (fx, 0.0, (pz / 2 + h2) / 2)),
            box_part("frame_bottom", (depth, py, pz / 2 - h2), (fx, 0.0, -(pz / 2 + h2) / 2)),
            box_part("frame_mid", (depth, pitch - hole, hole), (fx, 0.0, 0.0)),
        ]
        for s in (1, -1):
            w = py / 2 - (pitch / 2 + h2)
            parts.append(box_part(f"frame_side{'LR'[s < 0]}", (depth, w, hole), (fx, s * (py / 2 - w / 2), 0.0)))
        body = Body("Socket", "kinematic", parts, tuple(c), mass=1.0, friction=(0.5, 0.4), color=WHITE,
                    tags=["socket"])
        sets.dress(body, "plastic")
        return body

    def _plug(self, Pl, So, pos) -> Body:
        sx, sy, sz = Pl["size"]
        pr = Pl["prong"]
        parts = [Part("body", Shape.rounded_box(Pl["size"], 0.004, n_arc=2))]
        for s in (1, -1):
            parts.append(Part(f"prong{'LR'[s < 0]}", Shape.cylinder(pr["r"], pr["length"] + 0.002),
                              (sx / 2 + pr["length"] / 2 - 0.001, s * So["prong_pitch"] / 2, 0.0), Q_Z_TO_X))
        body = Body("Plug", "rigid", parts, tuple(pos), mass=Pl["mass"], friction=tuple(Pl["friction"]), color=WHITE,
                    tags=["tracked"], meta={"part_colors": {"prong": (0.75, 0.70, 0.55)},
                                            "part_friction": {"body": list(Pl["grip_friction"])},
                                            "part_friction_combine": {"body": "max"}})
        stripe(body, "grip_top", (0.016, 0.026, 0.0006), (-0.002, 0.0, sz / 2 + 0.0003), (0.80, 0.80, 0.79))
        stripe(body, "grip_bottom", (0.016, 0.026, 0.0006), (-0.002, 0.0, -sz / 2 - 0.0003), (0.80, 0.80, 0.79))
        sets.dress(body, "plastic", part_materials={"prong": "aluminium"})
        return body

    def _bottle(self, Bo, xy, mass) -> Body:
        r, H = Bo["radius"], Bo["height"]
        hb, hs, hn, hc = 0.62 * H, 0.17 * H, 0.15 * H, 0.06 * H
        rn = 0.012
        parts = [
            Part("body", Shape.cylinder(r, hb), (0.0, 0.0, hb / 2)),
            Part("shoulder", Shape.frustum(r, rn, hs), (0.0, 0.0, hb + hs / 2)),
            Part("neck", Shape.cylinder(rn, hn + 0.002), (0.0, 0.0, hb + hs + hn / 2)),
            Part("cap", Shape.cylinder(rn + 0.002, hc), (0.0, 0.0, H - hc / 2)),
        ]
        body = Body("Bottle", "rigid", parts, (*xy, 0.0), mass=mass, friction=tuple(Bo["friction"]),
                    color=(0.42, 0.40, 0.06), tags=["tracked", "glass"], meta={"part_colors": {"cap": BLACK}})
        stripe(body, "label", (0.0008, 0.036, 0.05), (-r - 0.0004, 0.0, 0.08), (0.96, 0.94, 0.86))
        # olive oil in green-gold glass, drawn opaque (a translucent finish renders nearly invisible)
        sets.dress(body, {"color": [0.42, 0.40, 0.06], "roughness": 0.06},
                   part_materials={"cap": "plastic"})
        return body

    def _jar(self, Jr, xy, mass) -> Body:
        r, h, lid = Jr["radius"], Jr["height"], Jr["lid"]
        parts = [Part("glass", Shape.cylinder(r, h), (0.0, 0.0, h / 2)),
                 Part("lid", Shape.cylinder(lid["radius"], lid["height"]), (0.0, 0.0, h + lid["height"] / 2))]
        body = Body("Jar", "rigid", parts, (*xy, GLASS_TOP), mass=mass, friction=tuple(Jr["friction"]),
                    color=(0.55, 0.16, 0.12), tags=["tracked", "glass"],
                    meta={"part_colors": {"lid": (0.80, 0.70, 0.25)}})
        stripe(body, "label", (0.0008, 0.040, 0.045), (-r - 0.0004, 0.0, 0.050), (0.96, 0.94, 0.86))
        # strawberry jam in clear glass, drawn opaque (a translucent finish renders nearly invisible)
        sets.dress(body, {"color": [0.55, 0.16, 0.12], "roughness": 0.08}, part_materials={"lid": "aluminium"})
        return body

    def _orange_xy(self, Or, Kt, kettle_xy, kettle_zone, cooker_xy, Co, box_xy, box_yaw, Bx, rng) -> np.ndarray:
        """Beside the kettle on the side away from the robot, toward the hob's centre line; clear of
        the cooker, the box and the glass edge (rejection sampling, deterministic per seed)."""
        side = -1.0 if kettle_xy[1] > 0 else 1.0
        d = Kt["body"]["r_bottom"] + Or["radius"] + Or["gap"]
        H = self.spec.obj("Hob")
        lo = np.asarray(H["pos"][:2]) - np.asarray(H["size"][:2]) / 2 + Or["radius"]
        hi = np.asarray(H["pos"][:2]) + np.asarray(H["size"][:2]) / 2 - Or["radius"]
        qb = quat_from_yaw(-box_yaw)
        for _ in range(64):
            a = math.radians(rng.uniform(*Or["bearing_deg"]))
            p = kettle_xy + d * np.array([math.cos(a), side * math.sin(a)])
            if np.any(p < lo) or np.any(p > hi):
                continue
            if np.linalg.norm(p - cooker_xy) < Co["radius"] + Or["radius"] + 0.010:
                continue
            loc = quat_rotate(qb, [p[0] - box_xy[0], p[1] - box_xy[1], 0.0])[:2]
            gap = np.maximum(np.abs(loc) - np.asarray(Bx["size"][:2]) / 2, 0.0)
            if np.linalg.norm(gap) < Or["radius"] + 0.010:
                continue
            return p
        raise SpecError(f"{self.task_id}: no clear place for the orange beside the {kettle_zone} kettle")

    # ---------------------------------------------------------------- set
    def _kitchen(self, ep, T: Body) -> None:
        """Home kitchen around the counter (scenes/sets.py helpers), built last from its own stream."""
        rng = sets.set_rng(ep)
        floor_z = load_common()["frames"][ep.frame]["floor_z"]
        (cx, cy, cz), (hx, hy, hz) = T.pos, T.parts[0].shape.half_extents()
        x0, x1, y0, y1 = cx - hx, cx + hx, cy - hy, cy + hy
        top = cz + hz
        tile_t = 0.008
        wall_x = x1 + tile_t
        door = (0.90, 0.89, 0.85)
        sets.dress(T, "laminate_light")
        sets.dress(ep.body("Hob"), {"color": [0.018, 0.018, 0.022], "roughness": 0.06})
        sets.dress(ep.body("Controls"), "brushed_steel")
        for i in range(4):
            sets.dress(ep.body(f"Knob{i}"), {"color": [0.13, 0.13, 0.14], "roughness": 0.4})
        sets.cabinet_fronts(ep, front="-x", face=x0, u=(y0, y1), z=(floor_z, top - 0.04), color=door,
                            name="CounterFronts")
        for side, face in (("-y", y0), ("+y", y1)):
            sets.end_panel(ep, side=side, face=face, u=(x0, x1), z=(floor_z, top - 0.04), color=door,
                           name="CounterEnd")
        room_y = 2.4
        sets.room(ep, floor_z=floor_z, x=(x0 - 2.2, wall_x), y=(-room_y, room_y), height=2.7,
                  walls=("+x", "+y", "-y"), floor_material="kitchen_tiles",
                  windows=[{"wall": "+x", "u": -1.55, "w": 0.9, "h": 0.9, "sill": top - floor_z + 0.30},
                           {"wall": "+y", "u": x0 - 1.1, "w": 1.0, "h": 1.1, "sill": 0.95}],
                  doors=[{"wall": "-y", "u": x0 - 1.2, "w": 0.85}])
        cab_z = (0.85, 1.55)              # underside 0.85 m: the arm reaching the rear zones passes under it
        sets.backsplash(ep, front="-x", face=wall_x, u=(-room_y, room_y), z=(top, cab_z[0] + 0.02), thickness=tile_t)
        sets.wall_cabinets(ep, front="-x", face=wall_x - 0.32, u=(0.34, y1 + 0.40), z=cab_z, color=door)
        sets.wall_cabinets(ep, front="-x", face=wall_x - 0.32, u=(-(y1 + 0.40), -0.34), z=cab_z, color=door,
                           name="WallCabinetsR")
        self._hood(ep, wall_x, cab_z, ceiling_z=floor_z + 2.7)
        far, gap = [], 0.50
        far.append(sets.counter_run(ep, front="-x", face=wall_x - 0.60, u=(-room_y, y0 - gap), depth=0.60 - tile_t,
                                    top_z=top, floor_z=floor_z, top_material="laminate_light", door_color=door,
                                    sink={"u": -1.55, "w": 0.50, "d": 0.38}, name="FarCounter"))
        far.append(sets.dish_rack(ep, (wall_x - 0.30, y0 - gap - 0.30), top, rng=rng))
        far.append(sets.wall_cabinets(ep, front="-x", face=wall_x - 0.32, u=(-room_y, -2.0), z=cab_z, color=door,
                                      name="FarWallCabinets"))
        far.append(sets.fridge(ep, front="-x", face=wall_x - 0.68, u=(y1 + gap, y1 + gap + 0.70), floor_z=floor_z))
        far.append(sets.counter_run(ep, front="-x", face=wall_x - 0.60, u=(y1 + gap + 0.72, room_y),
                                    depth=0.60 - tile_t, top_z=top, floor_z=floor_z, top_material="laminate_light",
                                    door_color=door, name="FarCounterL"))
        for p in far:
            sets.out_of_reach(p, ep.robot_bases[0][:2], 1.05)
        sets.pedal_bin(ep, (wall_x - 0.25, y0 - 0.25), floor_z)
        sets.step_stool(ep, (wall_x - 0.30, y1 + 0.25), floor_z, yaw=90.0)
        # counter props right of the hob
        towel = sets.paper_towel(ep, (0.235, -0.53), top)
        crock = sets.utensil_crock(ep, (0.25, -0.68), top, rng)
        ignore = [b.name for b in towel.bodies + crock.bodies]
        # the robot's workspace above the worktop stays free of set pieces (wall cabinets / hood above)
        sets.assert_clear(ep, (x0 + 0.01, y0 + 0.01, top + 0.0005), (x1 - 0.001, y1 - 0.01, cab_z[0] - 0.005),
                          ignore=ignore)
        s = ep.set
        s.setdefault("lighting", {
            "dome": {"intensity": 380.0, "color": [1.0, 0.97, 0.92]},
            "lights": [
                {"type": "rect", "pos": [-0.35, 0.0, floor_z + 2.60], "size": [1.4, 0.7], "intensity": 9000.0,
                 "color": [1.0, 0.96, 0.90]},
                {"type": "rect", "pos": [wall_x - 0.29, 0.60, cab_z[0] - 0.012], "size": [0.04, 0.45],
                 "intensity": 9000.0, "color": [1.0, 0.95, 0.86]},
                {"type": "rect", "pos": [wall_x - 0.29, -0.60, cab_z[0] - 0.012], "size": [0.04, 0.45],
                 "intensity": 9000.0, "color": [1.0, 0.95, 0.86]},
                {"type": "rect", "pos": [0.10, 0.0, cab_z[0] + 0.03], "size": [0.20, 0.40], "intensity": 4500.0,
                 "color": [1.0, 0.95, 0.85]},
                {"type": "distant", "dir": [-0.5, 0.35, -0.75], "intensity": 300.0, "angle": 3.0,
                 "color": [1.0, 0.97, 0.9]},
            ]})
        s.setdefault("background", {"color": [0.10, 0.10, 0.11]})

    @staticmethod
    def _hood(ep, wall_x, cab_z, ceiling_z) -> None:
        """Chimney extractor hood over the hob, between the wall cabinets."""
        B = sets._Builder("SetHood")
        st = (0.74, 0.75, 0.76)
        z0 = cab_z[0] + 0.04
        B.box("canopy", (0.36, 0.60, 0.05), (wall_x - 0.18, 0.0, z0 + 0.025), st, "brushed_steel")
        hc = ceiling_z - (z0 + 0.05)
        B.box("chimney", (0.22, 0.26, hc), (wall_x - 0.11, 0.0, z0 + 0.05 + hc / 2), st, "brushed_steel")
        B.box("filter", (0.30, 0.52, 0.002), (wall_x - 0.18, 0.0, z0 - 0.001), (0.35, 0.36, 0.37), "perf_black")
        B.box("lamp", (0.05, 0.12, 0.002), (wall_x - 0.31, 0.0, z0 - 0.0015), (1.0, 1.0, 1.0), "led_white")
        B.add_to(ep)
