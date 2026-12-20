"""force.connector_insert — mate a harness connector and set its lock tab.

The final assembly station of an engine control unit: the board is clamped in a fixture on a
vertical spring (board flexure), the harness pigtail runs from a cable gland on the fixture's side
to the black plug parked in a grey nest.

Bodies (every look is its collider; board markings are flat prints):
  Fixture    static: base block, four posts under the board corners, two toggle clamps whose pads
             hover 1.5 mm over the board edges, the cable gland on the -y face.
  Board      rigid on a prismatic spring to the world: plate, socket shroud (chamfered walls, real
             cavity) and its components (MCU, SOICs, inductor, crystal, header) as colliders.
  Capacitor0/1  rigid, fixed to the board, placed for the tier's fingertip gap g_cap.
  Plug       rigid, 30 x 14 x 22 mm with a pocket in its top for the lock tab.
  LockTab    rigid, 8 x 6 mm, on a prismatic joint in the plug's pocket (3 mm travel, 4 mm proud).
  CableBoot  rigid strain relief on the plug's +x end face, joined to the plug by a stiff d6
             spring: the cable's pull is the spring's extension x stiffness.
  Cable      10-link chain from the boot to the gland (world anchor).
  Nest       static block with the plug's pocket.

Laws (one hook, core/hooks.py mating_step / lock_tab_force): monotone insertion resistance rising to
F_seat at 6 mm, times the jam factor 1 + (tilt / tilt_ref)^2; seated at 6 mm, at the bottom of the
socket (the resistance then relaxes with time; held against pulling out by a few newtons); the lock
tab (blocked while the plug is not seated, detent F_lock once seated, set for good past 2.5 mm).
"""
from __future__ import annotations

import numpy as np

from ...core.geometry import quat_from_yaw, quat_rotate
from ...core.layout import Body, Chain, Hook, Joint, Part, Shape, box_part, plate_with_rect_pocket
from ...core.scene import Scene
from ...core.spec import load_common
from ...registry import register_scene
from .. import sets
from ..visuals import disc, stripe

PCB = (0.02, 0.24, 0.09)
SOCKET_WHITE = (0.90, 0.89, 0.84)
CAP_BLUE = (0.05, 0.16, 0.62)
FIXTURE = (0.16, 0.17, 0.19)
CHROME = (0.70, 0.72, 0.74)
GRIP = (0.05, 0.05, 0.055)
NYLON = (0.08, 0.08, 0.085)
GOLD = (0.83, 0.64, 0.22)
SILK = (0.93, 0.93, 0.90)
TRACE = (0.06, 0.36, 0.15)


# ------------------------------------------------------------------ geometry helpers (pure)
def chamfered_bar(size, chamfer: float, inner: str) -> Shape:
    """Box of full extents ``size`` (centred) whose top edge on the ``inner`` side ("+x", "-x",
    "+y", "-y": the side facing the cavity) is cut at 45 deg by ``chamfer``: the socket's lead-in."""
    hx, hy, hz = (float(v) / 2 for v in size)
    ax = 0 if inner[1] == "x" else 1
    s = 1.0 if inner[0] == "+" else -1.0
    pts = []
    for x in (-hx, hx):
        for y in (-hy, hy):
            for z in (-hz, hz):
                p = np.array([x, y, z])
                if z > 0 and np.sign(p[ax]) == s:          # top edge on the inner side: cut it
                    a = p.copy()
                    a[ax] -= s * chamfer
                    b = p.copy()
                    b[2] -= chamfer
                    pts += [a, b]
                else:
                    pts.append(p)
    return Shape.convex(pts)


def bezier_cable(p0, t0, p3, t3, length: float, z_floor: float, n_seg: int, n_dense: int = 300) -> np.ndarray:
    """Nodes (n_seg + 1, 3) of a cable of length ``length`` lying on the bench from ``p0`` (leaving
    along the horizontal unit vector ``t0``) to ``p3`` (arriving along ``t3``).

    Horizontal course: two cubic Bezier halves meeting at the chord's midpoint pushed sideways by h
    (toward the side ``t0`` leaves to), tangent there parallel to the chord: a smooth bow without
    loops; h is found by bisection so the cable has the length. Height: z0 at the start falling to
    ``z_floor`` over the first 20 %, rising to z3 over the last 15 %. Nodes are spaced evenly along
    the curve; the chords between them (the chain's links) add up to ``length``."""
    p0, p3 = np.asarray(p0, float), np.asarray(p3, float)
    t0, t3 = np.asarray(t0, float)[:2], np.asarray(t3, float)[:2]
    c = p3[:2] - p0[:2]
    cl = float(np.linalg.norm(c))
    tc = c / cl
    n = np.array([-tc[1], tc[0]])
    n = n if n @ t0 >= 0 else -n
    u = np.linspace(0.0, 1.0, n_dense)
    uu = np.concatenate([u / 2, 0.5 + u[1:] / 2])
    z = (z_floor + (p0[2] - z_floor) * np.clip(1 - uu / 0.20, 0, 1) ** 2
         + (p3[2] - z_floor) * np.clip((uu - 0.85) / 0.15, 0, 1) ** 2)

    def bez(a, b, c_, d):
        return (((1 - u) ** 3)[:, None] * a + (3 * (1 - u) ** 2 * u)[:, None] * b
                + (3 * (1 - u) * u ** 2)[:, None] * c_ + (u ** 3)[:, None] * d)

    def curve(h, k):
        m = (p0[:2] + p3[:2]) / 2 + h * n
        a = k * cl
        first = bez(p0[:2], p0[:2] + a * t0, m - a * tc, m)
        second = bez(m, m + a * tc, p3[:2] - a * t3, p3[:2])
        return np.column_stack([np.concatenate([first, second[1:]]), z])

    def arc(pts):
        return float(np.linalg.norm(np.diff(pts, axis=0), axis=1).sum())

    def nodes_for(arc_len):
        k = 0.25
        while arc(curve(0.0, k)) > arc_len:
            k *= 0.7
            if k < 0.01:
                raise ValueError(f"a cable of {arc_len:.3f} m cannot reach {cl:.3f} m")
        lo, hi = 0.0, 1.0
        for _ in range(60):
            mid = (lo + hi) / 2
            lo, hi = (mid, hi) if arc(curve(mid, k)) < arc_len else (lo, mid)
        pts = curve((lo + hi) / 2, k)
        s = np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(pts, axis=0), axis=1))])
        targets = np.linspace(0.0, s[-1], n_seg + 1)
        return np.column_stack([np.interp(targets, s, pts[:, j]) for j in range(3)])

    arc_len = length
    for _ in range(8):
        nodes = nodes_for(arc_len)
        arc_len *= length / float(np.linalg.norm(np.diff(nodes, axis=0), axis=1).sum())
    return nodes


def finger_thickness_beside(co: dict, plug_h: float, latch_s: float, rim_h: float) -> float:
    """Largest finger thickness (outer face from the inner pad, m) over the part of the finger that is
    below the capacitor's top beside the seated plug (heights above the board)."""
    plug_top = rim_h - latch_s + plug_h
    tip = plug_top - co["ref_grasp_below_top"] - co["tcp_above_tip"]
    overlap = co["height"] - tip
    prof = np.asarray(co["finger_profile"], float)
    if overlap <= 0:
        return float(prof[0, 1])
    h = np.concatenate([prof[prof[:, 0] < overlap, 0], [overlap]])
    return float(np.interp(h, prof[:, 0], prof[:, 1]).max())


def required_cable_length(anchor, exit_local, path_centres, yaws_deg) -> float:
    """Longest straight distance from the cable's anchor to its plug end, over the plug centres
    ``path_centres`` (K, 3) and every plug yaw in ``yaws_deg``."""
    out = 0.0
    for yaw in yaws_deg:
        q = quat_from_yaw(yaw)
        ex = np.asarray(path_centres, float) + quat_rotate(q, np.asarray(exit_local, float))
        out = max(out, float(np.linalg.norm(ex - np.asarray(anchor, float), axis=1).max()))
    return out


def carry_path(start, end, z_carry: float, n: int = 40) -> np.ndarray:
    """Plug centres on the path used for the cable's length: up from ``start`` to z_carry, across, down to ``end``."""
    start, end = np.asarray(start, float), np.asarray(end, float)
    a, b = np.array([*start[:2], z_carry]), np.array([*end[:2], z_carry])
    lin = np.linspace(0, 1, n)[:, None]
    return np.concatenate([start + lin * (a - start), a + lin * (b - a), b + lin * (end - b)])


# ------------------------------------------------------------------ scene
@register_scene
class ConnectorInsert(Scene):
    task_id = "force.connector_insert"

    def build(self, ep, rng, diff, robot):
        S = self.spec
        table = self.table(ep)

        # ---- fixture pose ------------------------------------------------------------------
        fo = S.obj("Fixture")
        rf = S.reset("fixture")
        fpos = np.asarray(fo["pos"], float) + [*rng.xy(rf["pos_xy"]), 0.0]
        fyaw, fq = rng.yaw_quat(diff[rf["yaw_from"]])

        def F(local):                                    # fixture-local -> world
            return fpos + quat_rotate(fq, np.asarray(local, float))

        bo, so = S.obj("Board"), S.obj("Socket")
        board_pos = F(np.asarray(bo["pos"]) - fo["pos"])
        bh = bo["size"][2] / 2
        sx, sy = so["board_local_xy"]
        sh_x, sh_y, sh_h = so["shroud_outer"]
        cav_x, cav_y, cav_d = so["cavity"]

        # ---- cable gland position (drawn as part of the fixture) ------------------------------
        cb = S.obj("Cable")
        gl = cb["gland"]
        gx = gl["x"] + rng.sym(S.reset("cable_clip")["pos"])
        fz0 = fo["pos"][2]                               # fixture frame origin height
        gland_local = np.array([gx, -fo["size"][1] / 2 - gl["depth"] / 2, gl["z"] - fz0])
        anchor = F(gland_local)

        ep.add(Body("Fixture", "static", self._fixture_parts(fo, bo, gland_local, gl), fpos, fq,
                    friction=(0.6, 0.5), color=FIXTURE,
                    meta={"part_colors": {"post": CHROME, "clamp_grip": GRIP, "clamp": CHROME, "gland": NYLON}}))

        # ---- spring-mounted board ------------------------------------------------------------
        ep.add(Body("Board", "rigid", self._board_parts(bo, so, sx, sy, bh), board_pos, fq, mass=bo["mass"],
                    friction=tuple(bo["friction"]), color=PCB, tags=["tracked"],
                    meta={"friction_combine": bo["friction_combine"], "part_colors": {"socket_floor": (0.20, 0.20, 0.20), "socket": SOCKET_WHITE,
                                          "ic": (0.04, 0.04, 0.045), "inductor": (0.30, 0.30, 0.31),
                                          "crystal": CHROME, "header": (0.04, 0.04, 0.045)}}))
        self._board_prints(ep.body("Board"), bo, so, sx, sy, bh)
        jt = bo["joint_to_fixture"]
        k_board = rng.scale(jt["stiffness"], S.reset("board_stiffness")["scale"])
        ep.joints.append(Joint("board_spring", "prismatic", None, "Board", anchor=board_pos, axis=(0, 0, 1),
                               stiffness=k_board, damping=jt["damping"], limits=tuple(jt["limits"])))
        rim_local = [sx, sy, bh + sh_h]

        # ---- capacitors on the two long sides of the socket, at opposite ends ----------------
        co, po = S.obj("Capacitor"), S.obj("Plug")
        half_w = po["size"][1] / 2
        seat = S.raw["seat"]
        latch_s = seat["seat_s"]                         # depth of the seated plug
        t_eff = finger_thickness_beside(co, po["size"][2], latch_s, sh_h)
        Y = half_w + t_eff + diff["g_cap"] + co["radius"]
        caps = []
        for i, sgn in enumerate((1.0, -1.0)):
            local = np.array([sx + sgn * co["socket_local_x"], sy + sgn * Y, bh + co["height"] / 2])
            p = board_pos + quat_rotate(fq, local)
            name = f"Capacitor{i}"
            ep.add(Body(name, "rigid", [Part("geom", Shape.cylinder(co["radius"], co["height"]))],
                        p, fq, mass=co["mass"], friction=(0.5, 0.4), color=CAP_BLUE, tags=["tracked"]))
            disc(ep.body(name), "top", co["radius"] - 0.0006, 0.0002, (0, 0, co["height"] / 2 + 0.0001), CHROME)
            disc(ep.body(name), "vent", co["radius"] * 0.45, 0.0002, (0, 0, co["height"] / 2 + 0.0002), (0.5, 0.5, 0.52))
            ep.joints.append(Joint(f"cap{i}_fix", "fixed", "Board", name, anchor=p))
            caps.append(name)

        # ---- nest and plug ---------------------------------------------------------------------
        no = S.obj("Nest")
        rn = S.reset("nest")
        npos = np.asarray(no["pos"], float) + [*rng.xy(rn["pos_xy"]), 0.0]
        nyaw, nq = rng.yaw_quat(rn["yaw_deg"])
        cl = no["pocket_clearance"]
        ep.add(Body("Nest", "static",
                    plate_with_rect_pocket(no["size"], (po["size"][0] + 2 * cl, po["size"][1] + 2 * cl),
                                           no["pocket_depth"]), npos, nq, friction=(0.5, 0.4), color=no["color"]))
        nest = ep.body("Nest")
        nz = no["size"][2] / 2
        for k, dx in enumerate((-1, 1)):                 # screw heads in the rim: flat prints
            disc(nest, f"screw{k}", 0.0025, 0.0003, (dx * 0.024, 0.0, nz + 0.00015), CHROME)
        stripe(nest, "label", (0.010, 0.003, 0.0002), (0.0, -0.0145, nz + 0.0001), (0.95, 0.80, 0.10))

        ph = po["size"][2] / 2
        plug_z = npos[2] + nz - no["pocket_depth"] + ph
        plug_pos = np.array([npos[0], npos[1], plug_z])
        tp = po["tab_pocket"]
        gr = po["grip"]
        nose_h = po["size"][2] - gr["height"]
        grip_parts = plate_with_rect_pocket((*po["size"][:2], gr["height"]), tp[:2], tp[2], prefix="grip_")
        for gp in grip_parts:                            # the grip section sits on the nose
            gp.pos = (gp.pos[0], gp.pos[1], gp.pos[2] + ph - gr["height"] / 2)
        cw, chh = po["collar"]["width"], po["collar"]["height"]
        parts = [box_part("nose", (*po["size"][:2], nose_h), (0, 0, -ph + nose_h / 2)), *grip_parts,
                 box_part("collar", (po["size"][0], cw, chh), (0, 0, -ph + nose_h + chh / 2))]
        # nose: smooth housing (low friction against the socket, combine "min"); grip section: ribbed,
        # high friction against the finger pads (combine "max", which wins over the pads' own mode)
        ep.add(Body("Plug", "rigid", parts, plug_pos, nq, mass=po["mass"], friction=tuple(po["friction"]),
                    color=tuple(po["color"]), tags=["tracked"],
                    meta={"friction_combine": po["friction_combine"],
                          "part_friction": {"grip_": list(gr["friction"])},
                          "part_friction_combine": {"grip_": gr["friction_combine"]},
                          "torsional_patch_radius": po["torsional_patch_radius"]}))
        plug = ep.body("Plug")
        stripe(plug, "pin1", (0.003, 0.003, 0.0002), (-0.0125, -0.0045, ph + 0.0001), SILK)
        for k, sgn in enumerate((1, -1)):                # grip ribs on the long faces: flat prints
            for j in range(5):
                stripe(plug, f"rib{k}_{j}", (0.0012, 0.0002, gr["height"] - 0.004),
                       (-0.006 + 0.003 * j, sgn * (half_w + 0.0001), ph - gr["height"] / 2), (0.12, 0.12, 0.13))
            stripe(plug, f"latch{k}", (0.010, 0.0002, 0.0025), (0.0, sgn * (half_w + 0.0001), -ph + nose_h - 0.0035),
                   (0.20, 0.20, 0.22))

        # lock tab: in the pocket, standing `proud` above the top face, prismatic along the plug's z
        lt = S.obj("LockTab")
        tab_local = np.array([0.0, 0.0, ph + lt["proud"] - lt["size"][2] / 2])
        tab_pos = plug_pos + quat_rotate(nq, tab_local)
        ep.add(Body("LockTab", "rigid", [Part("geom", Shape.box(lt["size"]))], tab_pos, nq, mass=lt["mass"],
                    friction=(0.8, 0.6), color=tuple(lt["color"]), tags=["tracked"]))
        for k in range(3):                               # grip ribs: flat prints
            stripe(ep.body("LockTab"), f"rib{k}", (0.0006, 0.005, 0.0002),
                   (-0.002 + 0.002 * k, 0.0, lt["size"][2] / 2 + 0.0001), (0.55, 0.03, 0.03))
        # slide without a spring (the detent / stop law is the mating_force hook's, core/hooks.py)
        ep.joints.append(Joint("lock_tab_slide", "prismatic", "Plug", "LockTab", anchor=tab_pos, axis=(0, 0, 1),
                               stiffness=0.0, damping=lt["law"]["damping"], limits=(-lt["travel"], 0.0)))

        # cable boot on the +x end face, joined to the plug by a stiff spring
        bt = S.obj("CableBoot")
        boot_face_local = np.array([po["size"][0] / 2, 0.0, -ph + bt["axis_z"]])
        boot_local = boot_face_local + [bt["length"] / 2, 0, 0]
        boot_pos = plug_pos + quat_rotate(nq, boot_local)
        boot_shape = Shape.cylinder(bt["radius"], bt["length"])
        boot_shape.axis = "X"
        ep.add(Body("CableBoot", "rigid", [Part("geom", boot_shape)], boot_pos, nq, mass=bt["mass"],
                    friction=(0.6, 0.5), color=(0.10, 0.10, 0.11), tags=["tracked"]))
        ep.joints.append(Joint("boot_spring", "d6_spring", "Plug", "CableBoot",
                               anchor=plug_pos + quat_rotate(nq, boot_face_local),
                               stiffness=bt["spring"]["stiffness"], damping=bt["spring"]["damping"]))

        # ---- cable: length from the slack over the nest-to-socket carry --------------------------
        exit_local = boot_face_local + [bt["length"], 0, 0]
        rim_w = board_pos + quat_rotate(fq, rim_local)
        socket_centre = rim_w + [0, 0, ph - latch_s]
        path = carry_path(plug_pos, socket_centre, rim_w[2] + cb["carry_clearance"] + ph)
        L_req = required_cable_length(anchor, exit_local, path, (nyaw, fyaw, fyaw + 180.0))
        cab = diff["cable"]
        L = cab["slack"] * L_req
        p0 = plug_pos + quat_rotate(nq, exit_local)
        t0 = quat_rotate(nq, [1.0, 0, 0])
        t3 = quat_rotate(fq, [0, 1.0, 0])                # into the gland (toward the fixture face)
        nodes = bezier_cable(p0, t0, anchor, t3, L, cb["radius"] + 0.0005, cb["segments"])
        seg_len = np.linalg.norm(np.diff(nodes, axis=0), axis=1)
        L_built = float(seg_len.sum())
        ep.chains.append(Chain("Cable", nodes.tolist(), cb["radius"], cb["linear_density"] * L_built / cb["segments"],
                               cab["bend_k"], cab["bend_c"], top_attach="CableBoot", bottom_attach=None,
                               friction=tuple(cb["friction"]),
                               meta={"color": list(cb["color"]), "length": L_built, "slack": cab["slack"]}))

        # ---- insertion resistance (engines/isaaclab/hooks.py MatingForceHook) -------------------
        f_seat = rng.scale(diff["F_seat"], S.reset("F_seat")["scale"])
        ep.hooks.append(Hook("mating_force", {
            "plug": "Plug", "board": "Board", "socket_local": rim_local, "plug_half_h": ph,
            "curve": S.raw["mating_force"], "F_seat": f_seat, **seat,

            "capture_tol": S.raw["mating_capture"]["lateral_tol"],
            "tilt_ref_deg": diff["tilt_ref_deg"], "jam_s": S.raw["mating_capture"]["jam_s"],
            "lock_tab": {"tab": "LockTab", "rest_z": float(tab_local[2]), "F_lock": diff["F_lock"],
                         "set_travel": S.success_term("locked")["travel_min"], "hold_down": lt["law"]["hold_down"],
                         "block": lt["law"]["block"]}}))

        # ---- contact sensors -------------------------------------------------------------------
        gripper = ep.robot_links["hand"] + ep.robot_links["fingers"]
        arm_all = [f"{p}/*" for p in robot.prefixes]
        ep.add_sensor("Plug_contact", "Plug", [*gripper, *arm_all, "Board"])
        for c in caps:
            ep.add_sensor(f"{c}_contact", c, [*gripper, "Plug"])
        ep.add_sensor("LockTab_contact", "LockTab", [*gripper, *arm_all])
        cable_bodies = ["CableBoot", *ep.chains[0].segment_names()]
        for link in gripper:
            ep.add_sensor(f"Cable_{link.split('/')[-1]}", link, cable_bodies)

        ep.params.update({
            "fixture_yaw_deg": fyaw, "F_seat": f_seat, "board_stiffness": k_board,
            "board_rest": board_pos.tolist(), "socket_local": rim_local, "plug_half_h": ph,
            "cavity": [cav_x, cav_y, cav_d],
            "plug_rest": plug_pos.tolist(), "nest_yaw_deg": nyaw, "capacitors": caps,
            "cap_y_socket": float(Y), "g_cap": diff["g_cap"], "finger_t_beside_cap": float(t_eff),
            "lock_tab": {"rest_local": tab_local.tolist(), "travel": lt["travel"]},
            "boot": {"rest_local": boot_local.tolist(), "stiffness": bt["spring"]["stiffness"]},
            "cable": {"anchor": anchor.tolist(), "length": L_built, "required": L_req, "slack": cab["slack"],
                      "segments": cb["segments"]},
        })
        ep.hidden += ["F_seat", "board_stiffness"]

        # ---- set: an electronics assembly cell (scenes/sets.py), built last ------------------------
        self._dress_set(ep, table)

    # ------------------------------------------------------------------ fixture
    @staticmethod
    def _fixture_parts(fo, bo, gland_local, gl) -> list[Part]:
        fx, fy, fz = fo["size"]
        top = fz / 2                                     # fixture-local z of the block's top
        board_under = bo["pos"][2] - bo["size"][2] / 2 - fo["pos"][2]
        board_top = board_under + bo["size"][2]
        parts = [box_part("block", fo["size"], (0, 0, 0))]
        ps = fo["posts"]
        h = board_under - ps["top_gap"] - top
        for i, (dx, dy) in enumerate(((-1, -1), (-1, 1), (1, -1), (1, 1))):
            parts.append(box_part(f"post{i}", (*ps["size"], h), (dx * ps["xy"][0], dy * ps["xy"][1], top + h / 2)))
        # horizontal toggle clamps on the +-x ends (u: outward along x, v: across): base, cheeks, arm
        # over the board's end, spindle + pad hovering pad_gap above the board, link and handle lying
        # outward, rubber grip. On the ends they stay clear of the nest and the gripper's sweep.
        cy = fo["clamps"]["y"]
        pad_z0 = board_top + fo["clamps"]["pad_gap"]
        edge = bo["size"][0] / 2
        for k, s in enumerate((1.0, -1.0)):
            def P(u, dv=0.0):
                return (s * u, cy + dv)

            def B(name, su, sv, sz, u, z, dv=0.0):
                return box_part(name, (su, sv, sz), (*P(u, dv), z))
            parts += [
                B(f"clamp{k}_base", 0.014, 0.030, 0.003, 0.092, top + 0.0015),
                B(f"clamp{k}_cheekA", 0.012, 0.003, 0.016, 0.093, top + 0.003 + 0.008, -0.0065),
                B(f"clamp{k}_cheekB", 0.012, 0.003, 0.016, 0.093, top + 0.003 + 0.008, 0.0065),
                B(f"clamp{k}_arm", 0.032, 0.008, 0.004, 0.084, pad_z0 + 0.0035 + 0.002),
                Part(f"clamp{k}_spindle", Shape.cylinder(0.002, 0.002), (*P(edge - 0.006), pad_z0 + 0.0025)),
                Part(f"clamp{k}_pad", Shape.cylinder(0.005, 0.0015), (*P(edge - 0.006), pad_z0 + 0.00075)),
                B(f"clamp{k}_link", 0.012, 0.006, 0.008, 0.102, pad_z0 + 0.008),
                B(f"clamp{k}_handle", 0.040, 0.006, 0.005, 0.126, pad_z0 + 0.0115),
            ]
            grip = Shape.cylinder(0.0055, 0.030)
            grip.axis = "X"
            parts.append(Part(f"clamp_grip{k}", grip, (*P(0.158), pad_z0 + 0.0115)))
        # cable gland: a square bush around the cable's end on the -y face (bore > cable diameter)
        gxl, gyl, gzl = gland_local
        b, w, d = gl["bore"], 0.003, gl["depth"]
        parts += [
            box_part("gland_top", (b + 2 * w, d, w), (gxl, gyl, gzl + (b + w) / 2)),
            box_part("gland_bot", (b + 2 * w, d, w), (gxl, gyl, gzl - (b + w) / 2)),
            box_part("gland_l", (w, d, b), (gxl - (b + w) / 2, gyl, gzl)),
            box_part("gland_r", (w, d, b), (gxl + (b + w) / 2, gyl, gzl)),
        ]
        return parts

    # ------------------------------------------------------------------ board
    @staticmethod
    def _board_parts(bo, so, sx, sy, bh) -> list[Part]:
        sh_x, sh_y, sh_h = so["shroud_outer"]
        cav_x, cav_y, cav_d = so["cavity"]
        wx, wy = (sh_x - cav_x) / 2, (sh_y - cav_y) / 2
        floor_t = sh_h - cav_d
        ch = so["lead_in_chamfer"]
        zc = bh + floor_t + cav_d / 2
        parts = [box_part("plate", bo["size"], (0, 0, 0)),
                 box_part("socket_floor", (sh_x, sh_y, floor_t), (sx, sy, bh + floor_t / 2)),
                 Part("socket_xp", chamfered_bar((wx, cav_y, cav_d), ch, "-x"), (sx + (cav_x + wx) / 2, sy, zc)),
                 Part("socket_xn", chamfered_bar((wx, cav_y, cav_d), ch, "+x"), (sx - (cav_x + wx) / 2, sy, zc)),
                 Part("socket_yp", chamfered_bar((sh_x, wy, cav_d), ch, "-y"), (sx, sy + (cav_y + wy) / 2, zc)),
                 Part("socket_yn", chamfered_bar((sh_x, wy, cav_d), ch, "+y"), (sx, sy - (cav_y + wy) / 2, zc))]

        def comp(name, size, x, y):
            return box_part(name, size, (x, y, bh + size[2] / 2))
        parts += [
            comp("ic_mcu", (0.014, 0.014, 0.0014), -0.026, 0.016),
            comp("ic_soic0", (0.005, 0.004, 0.0015), -0.054, -0.024),
            comp("ic_soic1", (0.006, 0.004, 0.0015), -0.030, -0.030),
            comp("inductor", (0.010, 0.010, 0.0045), -0.058, 0.026),
            comp("crystal", (0.011, 0.0045, 0.0035), -0.006, -0.031),
            comp("header", (0.005, 0.0127, 0.0085), -0.072, -0.002),
        ]
        return parts

    @staticmethod
    def _board_prints(board: Body, bo, so, sx, sy, bh) -> None:
        z = bh + 0.0001
        sh_x, sh_y, _ = so["shroud_outer"]
        # silkscreen outline around the socket (1 mm out) and a pin-1 mark
        ox, oy = sh_x / 2 + 0.001, sh_y / 2 + 0.001
        for k, (size, pos) in enumerate((((2 * ox, 0.0004), (sx, sy + oy)), ((2 * ox, 0.0004), (sx, sy - oy)),
                                         ((0.0004, 2 * oy), (sx + ox, sy)), ((0.0004, 2 * oy), (sx - ox, sy)))):
            stripe(board, f"silk{k}", (*size, 0.0002), (*pos, z), SILK)
        # MCU pins and outline, tracks from the socket toward the MCU, test pads, mounting holes
        for k in range(10):
            off = -0.0063 + 0.0014 * k
            for j, (dx, dy, sz) in enumerate(((-0.0078, off, (0.0016, 0.0004)), (0.0078, off, (0.0016, 0.0004)),
                                              (off, -0.0078, (0.0004, 0.0016)), (off, 0.0078, (0.0004, 0.0016)))):
                stripe(board, f"mcu_pin{k}_{j}", (*sz, 0.0003), (-0.026 + dx, 0.016 + dy, bh + 0.00015), CHROME)
        for k in range(6):
            y = sy - 0.006 + 0.0024 * k
            stripe(board, f"trace{k}", (0.026, 0.0005, 0.0002), (sx - 0.018 - 0.013 - 0.0, y, z), TRACE)
            stripe(board, f"pad{k}", (0.0012, 0.0012, 0.0003), (sx - 0.018 - 0.026 - 0.0005, y, bh + 0.00015), GOLD)
        for k in range(5):
            stripe(board, f"bus{k}", (0.0005, 0.030, 0.0002), (-0.046 + 0.004 * k, -0.012, z), TRACE)
        for k, (dx, dy) in enumerate(((-1, -1), (-1, 1), (1, -1), (1, 1))):
            p = (0.072 * dx, 0.042 * dy)
            disc(board, f"hole{k}", 0.0032, 0.0002, (*p, z), GOLD)
            disc(board, f"hole{k}_bore", 0.0016, 0.0003, (*p, bh + 0.00015), (0.02, 0.02, 0.02))
        for k, (x, y) in enumerate(((0.002, 0.036), (0.010, 0.036), (0.062, -0.030), (0.062, -0.022))):
            disc(board, f"tp{k}", 0.0011, 0.0003, (x, y, bh + 0.00015), GOLD)
        # socket pins visible in the cavity floor
        fz = bh + so["shroud_outer"][2] - so["cavity"][2] + 0.00015
        for k in range(6):
            for j, sgn in enumerate((-1, 1)):
                stripe(board, f"pin{k}_{j}", (0.0008, 0.0008, 0.0003), (sx - 0.0100 + 0.004 * k, sy + sgn * 0.0035, fz), GOLD)

    # ------------------------------------------------------------------ set
    @staticmethod
    def _dress_set(ep, table: Body) -> None:
        """Electronics assembly cell: ESD workbench (mat, drawer fronts, frame), louvered back panel with
        parts bins, a torque driver on its balancer rail, a work-instruction screen, a harness
        formboard on the bench to the right, workshop room. Nothing within the robot's reach."""
        floor_z = load_common()["frames"][ep.frame]["floor_z"]
        rng = sets.set_rng(ep)
        (cx, cy, cz), (hx, hy, hz) = table.pos, table.parts[0].shape.half_extents()
        x0, x1, y0, y1 = cx - hx, cx + hx, cy - hy, cy + hy
        top = cz + hz
        sets.dress(table, {"base": "laminate_light", "color": [0.72, 0.73, 0.72]})
        # matte solder mask / housings: a glossy board mirrors the ceiling light into the wrist camera
        sets.dress(ep.body("Board"), {"roughness": 0.8})
        sets.dress(ep.body("Plug"), {"roughness": 0.7})
        sets.cabinet_fronts(ep, front="-x", face=x0, u=(y0, y1), z=(floor_z, top - 0.04), doors=3,
                            color=(0.56, 0.60, 0.63), material="painted_steel", name="BenchDrawers")
        for side, face in (("-y", y0), ("+y", y1)):
            sets.end_panel(ep, side=side, face=face, u=(x0, x1), z=(floor_z, top - 0.04), color=(0.56, 0.60, 0.63),
                           name="BenchEnd")

        # ESD mat (flat print on the bench top) with its ground snap and cord
        M = sets._Builder("SetEsdMat")
        M.box("mat", (0.98, 0.86, 0.0006), (0.17, -0.02, top + 0.0003), (0.17, 0.33, 0.31), "rubber")
        M.box("snap", (0.014, 0.014, 0.0008), (0.62, -0.42, top + 0.0007), CHROME, "chrome")
        M.box("cord", (0.006, 0.17, 0.0008), (0.62, -0.51, top + 0.0007), (0.05, 0.05, 0.05), "rubber")
        M.add_to(ep, kind="visual")

        # louvered back panel with hanging parts bins
        P = sets._Builder("SetLouverPanel")
        px = x1 - 0.03
        P.box("panel", (0.02, y1 - y0, 0.95), (px, 0.0, top + 0.475 + 0.08), (0.50, 0.53, 0.56), "painted_steel")
        P.box("rail", (0.06, y1 - y0, 0.06), (px - 0.02, 0.0, top + 0.03), (0.35, 0.37, 0.39), "painted_steel")
        bin_cols = [(0.95, 0.78, 0.12), (0.12, 0.12, 0.13), (0.62, 0.64, 0.66)]
        for r, z in enumerate((top + 0.30, top + 0.47, top + 0.64)):
            n = 7 if r < 2 else 5
            w = 0.135 if r < 2 else 0.19
            for k in range(n):
                y = y0 + 0.08 + (k + 0.5) * (y1 - y0 - 0.16) / n
                col = bin_cols[(r + k) % 3] if r == 0 else bin_cols[r % 3]
                d, h = 0.16, 0.08
                bx = px - 0.01 - d / 2
                P.box("bin_floor", (d, w - 0.008, 0.004), (bx, y, z + 0.002), col, "plastic")
                P.box("bin_back", (0.004, w - 0.008, h + 0.02), (px - 0.012, y, z + (h + 0.02) / 2), col, "plastic")
                for s in (-1, 1):
                    P.box("bin_side", (d, 0.004, h), (bx, y + s * (w / 2 - 0.006), z + h / 2), col, "plastic")
                P.box("bin_lip", (0.004, w - 0.008, h * 0.45), (bx - d / 2 + 0.002, y, z + h * 0.225), col, "plastic")
                P.box("bin_label", (0.001, 0.05, 0.02), (bx - d / 2 - 0.0005, y, z + h * 0.22), (0.95, 0.95, 0.93), "plastic")
                fill = int(rng.integers(3, 7))
                for f in range(fill):          # loose parts in the bin
                    P.box("bin_part", (0.012, 0.012, 0.010), (bx + float(rng.uniform(-0.05, 0.05)),
                                                              y + float(rng.uniform(-w / 2 + 0.02, w / 2 - 0.02)), z + 0.009),
                          (0.15, 0.15, 0.16) if f % 2 else (0.75, 0.76, 0.78), "plastic")
        P.add_to(ep)

        # torque driver on a spring balancer hanging from an overhead rail (out of reach at the back)
        T = sets._Builder("SetTorqueDriver")
        rx = x1 - 0.245
        T.box("rail", (0.04, 1.10, 0.04), (rx, 0.0, top + 1.05), (0.74, 0.75, 0.77), "aluminium")
        for s in (-1, 1):
            T.box("upright", (0.04, 0.04, 1.05), (rx, s * 0.53, top + 0.525), (0.74, 0.75, 0.77), "aluminium")
        dy = 0.32
        T.box("trolley", (0.05, 0.06, 0.03), (rx, dy, top + 1.015), (0.20, 0.20, 0.22), "plastic")
        T.box("balancer", (0.06, 0.07, 0.10), (rx, dy, top + 0.95), (0.85, 0.35, 0.10), "painted_steel")
        T.cyl("wire", 0.0015, 0.20, (rx, dy, top + 0.80), (0.2, 0.2, 0.2), "chrome")
        T.cyl("driver", 0.022, 0.20, (rx, dy, top + 0.60), (0.15, 0.40, 0.70), "plastic")
        T.cyl("driver_collar", 0.024, 0.03, (rx, dy, top + 0.505), (0.12, 0.12, 0.13), "rubber")
        T.cyl("bit", 0.003, 0.05, (rx, dy, top + 0.465), CHROME, "chrome")
        # work-instruction screen on a post, back-left
        sy_ = -0.28                                      # screen on an arm above the top row of bins
        T.box("screen_arm", (0.10, 0.03, 0.03), (px - 0.06, sy_, top + 0.90), (0.2, 0.2, 0.22), "painted_steel")
        T.box("screen", (0.025, 0.40, 0.26), (px - 0.12, sy_, top + 0.90), (0.05, 0.05, 0.055), "plastic")
        T.add_to(ep)
        S = sets._Builder("SetScreenImage")
        S.box("image", (0.001, 0.37, 0.23), (px - 0.1330, sy_, top + 0.90), (0.55, 0.70, 0.80),
              {"color": [0.55, 0.70, 0.80], "emissive": [0.45, 0.60, 0.75], "emissive_scale": 1.2, "roughness": 0.2})
        S.box("bar", (0.001, 0.34, 0.03), (px - 0.1335, sy_, top + 0.98), (0.1, 0.3, 0.2),
              {"color": [0.1, 0.5, 0.2], "emissive": [0.1, 0.6, 0.25], "emissive_scale": 1.5})
        S.add_to(ep, kind="visual")

        # harness formboard on the bench to the right
        rb_y = (y0 - 0.95, y0 - 0.15)
        sets.bench(ep, x=(x0 + 0.25, x1), y=rb_y, top_z=top, floor_z=floor_z, style="workshop", name="HarnessBench")
        H = sets._Builder("SetFormboard")
        fx = x1 - 0.12
        H.box("board", (0.025, rb_y[1] - rb_y[0] - 0.06, 0.62), (fx, (rb_y[0] + rb_y[1]) / 2, top + 0.36),
              (0.86, 0.80, 0.66), "oak")
        for s in (-1, 1):
            H.box("stand", (0.20, 0.03, 0.05), (fx + 0.05, (rb_y[0] + rb_y[1]) / 2 + s * 0.30, top + 0.025),
                  (0.25, 0.26, 0.28), "painted_steel")
        yc = (rb_y[0] + rb_y[1]) / 2
        trunk_z = top + 0.42
        H.cyl("trunk", 0.012, rb_y[1] - rb_y[0] - 0.16, (fx - 0.025, yc, trunk_z), (0.07, 0.07, 0.075), "rubber", axis="Y")
        for k, (yy, dz) in enumerate(((-0.25, -0.18), (-0.05, 0.15), (0.12, -0.20), (0.26, 0.13))):
            H.cyl("branch", 0.006, abs(dz), (fx - 0.022, yc + yy, trunk_z + dz / 2), (0.07, 0.07, 0.075), "rubber")
            H.box("connector", (0.02, 0.03, 0.022), (fx - 0.025, yc + yy, trunk_z + dz + np.sign(dz) * 0.011),
                  ((0.05, 0.05, 0.05), (0.85, 0.85, 0.82), (0.95, 0.75, 0.10), (0.05, 0.05, 0.05))[k], "plastic")
        for k in range(9):
            yy = yc - 0.32 + 0.08 * k
            H.cyl("peg", 0.003, 0.05, (fx - 0.035, yy, trunk_z + 0.018), CHROME, "chrome", axis="X")
            H.cyl("peg", 0.003, 0.05, (fx - 0.035, yy, trunk_z - 0.018), CHROME, "chrome", axis="X")
        for k in range(3):
            H.box("tag", (0.001, 0.06, 0.03), (fx - 0.0130, yc - 0.20 + 0.20 * k, top + 0.62), (0.95, 0.95, 0.93), "plastic")
        H.add_to(ep)
        # spare plugs in a tray and a reel of tape on the harness bench
        sets.box_prop(ep, (x0 + 0.55, y0 - 0.45, top), (0.24, 0.16, 0.04), material="plastic",
                      color=(0.12, 0.12, 0.13), name="SpareTray")

        # room: walls behind and beside the cells, epoxy floor, a door
        sets.room(ep, floor_z=floor_z, x=(x0 - 2.0, x1 + 0.02), y=(y0 - 1.45, y1 + 1.0), height=2.9,
                  walls=("+x", "+y", "-y"), material="grey_wall",
                  doors=[{"wall": "+y", "u": x0 - 1.0, "w": 0.95}])

        # keep the robot's workspace and the cameras' sight lines free of set pieces
        sets.assert_clear(ep, (-0.62, -0.58, top + 0.002), (0.50, 0.58, 1.0))
        for cam in ep.cameras:
            if cam.get("kind") != "fixed":
                continue
            e, t = np.asarray(cam["eye"]), np.asarray(cam["target"])
            for a in np.linspace(0.0, 0.9, 10):
                p = e + a * (t - e)
                sets.assert_clear(ep, p - 0.02, p + 0.02)
