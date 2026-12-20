"""Engine-independent scene logic that runs every physics step.

The Isaac Lab hooks (``engines/isaaclab/hooks.py``) read poses from the sim, call these pure
functions, and write the resulting forces / teleports back.  Keeping the logic here makes the
behaviour testable without the simulator and lets the grader reproduce it.
"""
from __future__ import annotations

import math
from bisect import bisect_right
from dataclasses import dataclass, field

import numpy as np

from .geometry import inverse_transform_points, quat_to_mat


# ---------------------------------------------------------------- force.connector_insert
def mating_force_curve(s: float, curve: list[dict], f_seat: float) -> float:
    """Insertion resistance (N, + resists insertion) at depth s on the way in (piecewise: zero /
    ramp segments; values "F_seat" or numbers). Beyond the last segment it stays at its end value."""
    def val(v):
        return f_seat if v in ("F_seat", "F_peak") else float(v)
    out = 0.0
    for seg in curve:
        lo, hi = seg["s"]
        if seg["kind"] == "zero":
            v0 = v1 = 0.0
        else:
            v0, v1 = val(seg["from"]), val(seg["to"])
        if lo <= s < hi:
            return v0 + (v1 - v0) * (s - lo) / (hi - lo)
        if s >= hi:
            out = v1
    return out


@dataclass
class MatingState:
    seated: bool = False
    t_seat: float = 0.0
    f_relax: float = 0.0          # resistance when the plug seated; it relaxes from there with time


def axis_tilt_deg(quat_a, quat_b) -> float:
    """Angle (deg) between the z axes of two orientations (plug axis vs socket axis)."""
    c = float(quat_to_mat(np.asarray(quat_a, float))[:, 2] @ quat_to_mat(np.asarray(quat_b, float))[:, 2])
    return math.degrees(math.acos(max(-1.0, min(1.0, c))))


def jam_factor(s: float, tilt_deg: float, p: dict) -> float:
    """force.connector_insert jam law: between jam_s[0] and jam_s[1] of depth the resistance is
    multiplied by 1 + (tilt / tilt_ref)^2."""
    lo, hi = p.get("jam_s", (0.001, 0.006))
    ref = p.get("tilt_ref_deg")
    if not ref or not (lo <= s < hi):
        return 1.0
    return 1.0 + (tilt_deg / float(ref)) ** 2


def insertion_resistance(s: float, tilt_deg: float, p: dict, f_seat: float) -> float:
    """Resistance at depth s on the way in (N, + outward): the curve (0 to F_seat over 1-6 mm)
    x the jam factor, its slope capped at k_max (N/m, from the start of the ramp) so that the
    explicit law stays well inside its stability limit (k dt^2 / m_plug < 4)."""
    F = mating_force_curve(s, p["curve"], f_seat) * jam_factor(s, tilt_deg, p)
    lo = p["curve"][0]["s"][1]
    return min(F, float(p["k_max"]) * max(0.0, s - lo))


def mating_step(state: MatingState, plug_pos, plug_quat, board_pos, board_quat, p: dict,
                f_seat: float, t: float = 0.0, v_out: float = 0.0) -> tuple[float, np.ndarray, float]:
    """Returns (s, axis_world, F): apply +F·axis to the plug and -F·axis to the board, where axis is
    the socket's outward normal; F > 0 pushes the plug out. ``v_out``: the plug's velocity relative
    to the board along the axis (+ outward), m/s; ``t``: time, s.

    On the way in the resistance is insertion_resistance() (monotone in depth: no region of negative
    stiffness, every commanded position has a quasi-static equilibrium) plus a little damping. At
    seat_s the plug is seated, at the bottom of the socket (its floor is floor_s, 0.1 mm deeper):
    the resistance then relaxes with time (relax_s), never with position, so the push in the arm
    passes into the board through the floor without moving the plug, and a seated plug is not
    pushed back out. A seated plug is held against pulling out by a force that only acts against
    outward motion (viscous, capped at `retain`); it never pushes the plug in. Pulled back to
    unseat_s it is unseated."""
    sock = np.asarray(p["socket_local"], float)                 # board-frame rim center
    rel = inverse_transform_points(np.asarray(plug_pos, float)[None], board_pos, board_quat)[0] - sock
    axis = quat_to_mat(board_quat)[:, 2]
    s = -(rel[2] - p["plug_half_h"])                           # plug bottom depth below the rim
    lateral = math.hypot(rel[0], rel[1])
    if s < p["unseat_s"]:
        state.seated = False
    if lateral > p["capture_tol"] or s <= 0.0:
        return s, axis, 0.0
    if state.seated:
        F = state.f_relax * math.exp(-(t - state.t_seat) / float(p["relax_s"]))
        if v_out > 0.0:
            F -= min(float(p["retain"]), float(p["retain_damping"]) * v_out)
        return s, axis, F
    F = insertion_resistance(s, axis_tilt_deg(plug_quat, board_quat), p, f_seat)
    if s >= p["seat_s"]:
        state.seated, state.t_seat, state.f_relax = True, t, F
        return s, axis, F
    if s > p["curve"][0]["s"][1]:
        F -= float(p["damping"]) * v_out                       # resists the plug's axial motion
    return s, axis, F


@dataclass
class LockTabState:
    """force.connector_insert lock tab: ``set`` once pushed in past set_travel (stays set)."""
    set: bool = False


def lock_tab_force(state: LockTabState, seated: bool, travel: float, p: dict) -> float:
    """Force (N) on the lock tab along the plug's +z axis for this step (the opposite force goes to
    the plug: an internal pair). ``travel`` = how far the tab is pushed in (m).

    Plug seated: a detent of F_lock holds the tab up until it is pushed in past set_travel; then it
    is set for good and hold_down keeps it in. Not seated: a stop of ``block`` N (more than the tab's
    force limit) holds it against its top end, so it cannot be pushed in."""
    if seated and travel >= p["set_travel"]:
        state.set = True
    if state.set:
        return -float(p["hold_down"])
    return float(p["F_lock"]) if seated else float(p["block"])


def insertion_depth(plug_pos, board_pos, board_quat, socket_local, plug_half_h) -> np.ndarray:
    """Vectorised s over time for the grader (T,)."""
    rel = inverse_transform_points(np.asarray(plug_pos, float)[:, None, :], board_pos, board_quat)[:, 0] \
        - np.asarray(socket_local, float)
    return -(rel[:, 2] - plug_half_h), rel


# ---------------------------------------------------------------- timing.shared_workspace
# The other robot's program: per delivery a list of timed joint-space keyframes (Panda joints 1-7
# and both finger joints). Pure functions of the spec's `partner` block and the sampled schedule,
# so a grader can rebuild the whole motion; the engine hook only interpolates (transfer_fraction).
DELIVERY_SEGMENTS = ("to_slot", "descend", "close", "hold", "lift", "to_carry", "to_nest", "lower",
                     "settle", "open", "rise", "to_ready")


def delivery_lead_s(partner: dict) -> float:
    """Time from leaving the ready pose to the set-down (end of the `lower` segment)."""
    seg = partner["segments_s"]
    return float(sum(seg[k] for k in DELIVERY_SEGMENTS[:DELIVERY_SEGMENTS.index("lower") + 1]))


def delivery_cycle_s(partner: dict) -> float:
    """Time from leaving the ready pose to being back at it."""
    return float(sum(partner["segments_s"][k] for k in DELIVERY_SEGMENTS))


def delivery_keyframes(partner: dict, slot: int, nest: str, yaw_deg: float, t_setdown: float):
    """One delivery: pick the housing in supply ``slot``, set it on ``nest`` turned by ``yaw_deg``
    (world, counter-clockwise) at ``t_setdown``, open, go back to ready. -> (times, targets), the
    first keyframe being the ready pose at the moment the delivery starts."""
    st, seg = partner["stations"], partner["segments_s"]
    o, c = partner["fingers"]["open"], partner["fingers"]["closed"]
    s, n = st["slots"][slot], st["nests"][nest]

    def turned(q):                     # hand straight down: joint 7 turns the hand about the TCP axis
        q = [float(v) for v in q]
        q[6] -= math.radians(yaw_deg)
        return q

    poses = {"to_slot": (s["above"], o), "descend": (s["pick"], o), "close": (s["pick"], c),
             "hold": (s["pick"], c), "lift": (s["above"], c), "to_carry": (st["carry"], c),
             "to_nest": (turned(n["above"]), c), "lower": (turned(n["place"]), c),
             "settle": (turned(n["place"]), c), "open": (turned(n["place"]), o),
             "rise": (turned(n["above"]), o), "to_ready": (st["ready"], o)}
    times = [float(t_setdown) - delivery_lead_s(partner)]
    targets = [[float(v) for v in st["ready"]] + [o, o]]
    for key in DELIVERY_SEGMENTS:
        q, f = poses[key]
        times.append(times[-1] + float(seg[key]))
        targets.append([float(v) for v in q] + [f, f])
    return times, targets


def partner_program(initial, deliveries):
    """Flatten per-delivery keyframe lists ``[(times, targets), ...]`` into one timeline that starts
    at ``initial`` (t = 0) and holds each delivery's first pose until that delivery starts."""
    times, targets = [0.0], [list(initial)]
    for dt, dq in deliveries:
        if dt[0] < times[-1] - 1e-9:
            raise ValueError(f"delivery starting at {dt[0]:.3f} s overlaps the previous one ({times[-1]:.3f} s)")
        if dt[0] > times[-1] + 1e-9:
            times.append(float(dt[0]))
            targets.append(list(dq[0]))
        times += [float(t) for t in dt[1:]]
        targets += [list(q) for q in dq[1:]]
    return times, targets


def transfer_fraction(t, times):
    """Segment and smooth interpolation weight, clamped after the last frame."""
    i, w, _ = transfer_rate(t, times)
    return i, w


def transfer_rate(t, times):
    """Segment i, smoothstep weight w and its time derivative dw/dt (for velocity feed-forward)."""
    i = min(len(times) - 2, max(0, bisect_right(times, t) - 1))
    T = times[i + 1] - times[i]
    u = min(1.0, max(0.0, (t - times[i]) / T))
    return i, u * u * (3 - 2 * u), 6.0 * u * (1.0 - u) / T


# ---------------------------------------------------------------- timing.conveyor_kitting
def train_position(t, *, origin, velocity):
    """Constant-velocity driven body (conveyor carrier train, tray): world position at time t.
    ``origin`` = position at t = 0 (the spawn pose), ``velocity`` (3,) in m/s. Exact for any t."""
    return np.asarray(origin, float) + np.asarray(velocity, float) * float(t)


# ---------------------------------------------------------------- precision.live_panel
@dataclass
class LampLatch:
    """The relay's lamp: red until the button has been in by at least ``depth`` for a continuous
    ``hold_s``, green from then on (latched)."""
    depth: float
    hold_s: float
    since: float | None = None
    t_green: float | None = None

    @property
    def green(self) -> bool:
        return self.t_green is not None

    def update(self, t: float, depth: float) -> bool:
        """Call every physics step with the button's depth; True at the step the lamp turns green."""
        if self.green:
            return False
        if depth >= self.depth:
            if self.since is None:
                self.since = t
            if t - self.since >= self.hold_s - 1e-9:
                self.t_green = t
                return True
        else:
            self.since = None
        return False


def lamp_green_time(t, depth, depth_min: float, hold_s: float) -> float | None:
    """Offline replay of LampLatch over a log: the time the lamp turned green, or None."""
    latch = LampLatch(depth_min, hold_s)
    for ti, di in zip(np.asarray(t, float), np.asarray(depth, float)):
        if latch.update(float(ti), float(di)):
            return float(ti)
    return None


# ---------------------------------------------------------------- load.grocery_bag (scanner shuttle)
def min_jerk(u: float) -> float:
    """Smooth 0 -> 1 profile with zero velocity and acceleration at both ends."""
    u = min(1.0, max(0.0, u))
    return u * u * u * (10.0 + u * (-15.0 + 6.0 * u))


@dataclass
class ShuttleFeeder:
    """load.grocery_bag hard tier: items come out of the scanner tunnel one at a time on a shuttle
    (the black pickup pad) that moves along world y between ``load_y`` (under the hood) and
    ``pad_y``.

    Timeline, a pure function of the times at which the pad is clear (no fed item's centre within
    ``leave_radius`` of the pad centre, horizontally):
      present  shuttle at the pad with order[idx]. The pad becomes clear at t_c ->
      retract  empty shuttle back under the hood, t_c .. t_c + retract_s;
      load     at t_c + load_s the next item is put onto the shuttle under the hood (the one
               engine-sanctioned move, logged as a feeder spawn);
      out      from t_c + delay_s, or later at the first moment the pad is clear again, the shuttle
               carries it out over travel_s and stops at the pad -> present.
    After the last item the shuttle stays at the pad.
    """
    order: list[str]
    pad_xy: tuple[float, float]
    load_y: float
    leave_radius: float
    delay_s: float
    retract_s: float
    load_s: float
    travel_s: float
    idx: int = 0
    phase: str = "present"
    t0: float = 0.0                       # start of the current phase
    t_clear: float = 0.0
    spawn_log: list[tuple[float, str]] = field(default_factory=list)    # (t, item) put on the shuttle
    clear_log: list[float] = field(default_factory=list)                # pad clear -> cycle starts
    out_log: list[float] = field(default_factory=list)                  # shuttle starts out
    arrive_log: list[tuple[float, str]] = field(default_factory=list)   # (t, item) stopped at the pad

    def __post_init__(self):
        if not self.arrive_log:
            self.arrive_log.append((0.0, self.order[0]))
        if not self.load_s >= self.retract_s or not self.delay_s >= self.load_s:
            raise ValueError("need retract_s <= load_s <= delay_s")

    def fed(self) -> list[str]:
        """Items that have been put on the shuttle (visible, in play)."""
        n = self.idx + 1 + (1 if self.phase in ("wait", "out") else 0)
        return self.order[:min(n, len(self.order))]

    def is_clear(self, positions: dict) -> bool:
        """``positions``: {item: (x, y, ...)} of (at least) the fed items."""
        px, py = self.pad_xy
        return all(math.hypot(positions[n][0] - px, positions[n][1] - py) > self.leave_radius
                   for n in self.order[:self.idx + 1])

    def update(self, t: float, clear: bool) -> str | None:
        """Advance to time t (call after every physics step). Returns an item to put on the shuttle."""
        if self.phase == "present":
            if clear and self.idx + 1 < len(self.order):
                self.phase, self.t0, self.t_clear = "retract", t, t
                self.clear_log.append(t)
            return None
        if self.phase == "retract":
            if t - self.t_clear >= self.load_s - 1e-9:
                self.phase, self.t0 = "wait", t
                nxt = self.order[self.idx + 1]
                self.spawn_log.append((t, nxt))
                return nxt
            return None
        if self.phase == "wait":
            if t - self.t_clear >= self.delay_s - 1e-9 and clear:
                self.phase, self.t0 = "out", t
                self.out_log.append(t)
            return None
        if self.phase == "out" and t - self.t0 >= self.travel_s - 1e-9:
            self.idx += 1
            self.phase, self.t0 = "present", t
            self.arrive_log.append((t, self.order[self.idx]))
        return None

    def shuttle_y(self, t: float) -> float:
        """Shuttle centre y at time t >= the last update (the kinematic target)."""
        pad_y = self.pad_xy[1]
        if self.phase == "present":
            return pad_y
        if self.phase == "retract":
            return pad_y + (self.load_y - pad_y) * min_jerk((t - self.t0) / self.retract_s)
        if self.phase == "wait":
            return self.load_y
        return self.load_y + (pad_y - self.load_y) * min_jerk((t - self.t0) / self.travel_s)


def shuttle_timeline(feeder: ShuttleFeeder, clear_at, t_end: float, dt: float) -> ShuttleFeeder:
    """Run a fresh feeder against a pad-clear signal ``clear_at(t, fed) -> bool`` (the grader
    reproduces the log's timeline from item positions this way). Returns the advanced feeder."""
    n = int(round(t_end / dt))
    for k in range(1, n + 1):
        t = k * dt
        feeder.update(t, bool(clear_at(t, feeder)))
    return feeder


# ---------------------------------------------------------------- hidden.stovetop_cord (plug retention)
@dataclass
class PlugRetention:
    """The wall socket's grip on the plug: ``released``
    once the plug has been drawn ``release`` out of its seat; from then on it is never held again."""
    released: bool = False


def plug_draw(plug_pos, seated_pos, axis_out) -> float:
    """How far the plug has been drawn out of its seat along the socket's outward axis (m)."""
    return float((np.asarray(plug_pos, float) - np.asarray(seated_pos, float)) @ np.asarray(axis_out, float))


def plug_retention_force(state: PlugRetention, draw: float, p: dict) -> float:
    """Force (N) that holds the plug in its socket, applied to the plug along the socket's INWARD
    axis. ``p``: ``force`` (N, the straight pull that draws the plug), ``ramp_from`` and ``release``
    (m of draw): the full force up to ramp_from, falling linearly to 0 at release; at ``release``
    the plug is out for good (``state.released``), whatever happens afterwards."""
    if state.released:
        return 0.0
    if draw >= p["release"]:
        state.released = True
        return 0.0
    F = float(p["force"])
    if draw <= p["ramp_from"]:
        return F
    return F * (p["release"] - draw) / (p["release"] - p["ramp_from"])
