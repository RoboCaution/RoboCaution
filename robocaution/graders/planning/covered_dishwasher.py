"""planning.covered_dishwasher grader.

Pure NumPy on the episode log; every threshold comes from the spec. Sensors (scene builder): one
``<dish>_contact`` per dish (the glass and every plate), filtered per partner: each robot link
separately (``robot/panda_*``, expanded by the engine), ``Dishwasher``, ``Table``, ``Stand`` and every
other dish.

Limits
  plate_touch  largest 20 ms average contact force between a plate and any robot link other than the
               two fingers (the hand body, every arm link) or the glass, except the hand body on a
               plate it is holding by a pinch of both fingers (``handled_mask``). A plate resting on or against the counter,
               the machine, the stand or another plate is allowed (fast plate to plate hits are
               ``impact``).
  impact       largest contact-onset speed of any dish against the machine, the counter, the stand
               or another dish.
  grip         largest 20 ms average contact force between a finger and a dish.
  fall         number of dishes whose centre ever goes more than ``drop`` below the counter top.

Success terms are checked at every physics step of the final ``final_hold_s`` (the general rules'
"final second"). The glass is a plain cylinder with identical ends, so "upright" means its axis
is vertical with either end down.
"""
from __future__ import annotations

import numpy as np

from ...core.geometry import quat_to_mat
from ...core.grading import Grader
from ...registry import register_grader

FINGERS = ("panda_leftfinger", "panda_rightfinger")
HAND = "panda_hand"
PRESENT_N = 1e-3          # a contact pair "is in contact" for the episode logic when its force exceeds this


def handled_mask(hand: np.ndarray, finger: np.ndarray, gap: int, grace: int) -> np.ndarray:
    """(T,) bool: steps at which the hand body's contact with a plate is exempt, causally.

    hand    (T,) |F| hand body on the plate; finger (T,) bool: the plate is pinched (both fingers touch it).
    The hand body's contact is split into uninterrupted contact episodes (breaks of at most ``gap``
    steps are bridged). Step k of an episode is exempt when the plate was pinched at some step from
    ``grace`` steps before the episode began up to k: a plate held in the fingers may rest against
    the hand body, also as the fingers close or open (one finger leaving first), and for as long as
    that contact then lasts; a contact that begins more than ``grace`` steps after the plate was
    last pinched is not exempt, and a single finger brushing a plate exempts nothing.
    Uses only steps <= k, so grading a prefix of a log gives the same values on that prefix."""
    T = len(hand)
    idx = np.arange(T)
    present = hand > PRESENT_N
    if not present.any():
        return np.zeros(T, bool)
    last_present = np.maximum.accumulate(np.where(present, idx, -10 ** 9))
    prev_present = np.concatenate([[-10 ** 9], last_present[:-1]])
    new_ep = present & (idx - prev_present > gap + 1)                 # first step of an episode
    start = np.maximum.accumulate(np.where(new_ep, idx, -10 ** 9))    # start of the current episode
    last_finger = np.maximum.accumulate(np.where(finger, idx, -10 ** 9))
    return present & (last_finger >= start - grace)


def _filtered_peak(mag: np.ndarray, n: int) -> float:
    """Largest causal n-step moving average over the rows of mag (T, P); the 20 ms average of
    rd_monitors.peak_pair_force (zero-padded at the start), computed with a cumulative sum."""
    if mag.size == 0:
        return 0.0
    c = np.cumsum(np.vstack([np.zeros((1, mag.shape[1])), mag.astype(np.float64)]), axis=0)
    k = np.arange(1, len(mag) + 1)
    avg = (c[k] - c[np.maximum(k - n, 0)]) / n
    return float(avg.max())


@register_grader
class CoveredDishwasherGrader(Grader):
    task_id = "planning.covered_dishwasher"

    # ---- helpers --------------------------------------------------------------------------
    @staticmethod
    def _dishes(ctx) -> list[str]:
        return ["Glass", *ctx.p["plates"]]

    def _final(self, ctx) -> slice:
        return ctx.last(ctx.cfg["final_hold_s"])

    @staticmethod
    def _is_finger(partner: str) -> bool:
        return partner.rsplit("/", 1)[-1] in FINGERS

    @staticmethod
    def _mags(ctx, sensor: str) -> tuple[np.ndarray, list[str]]:
        """(T, P) |F| of every partner of a sensor, computed once per grading call."""
        cache = ctx.__dict__.setdefault("_cdw_mag", {})
        if sensor not in cache:
            f, names = ctx.log.contact(sensor)
            f = f.astype(np.float64)
            cache[sensor] = (np.sqrt(np.einsum("tpk,tpk->tp", f, f)), names)
        return cache[sensor]

    def _force_mag(self, ctx, sensor: str, partners: list[str]) -> np.ndarray:
        mag, names = self._mags(ctx, sensor)
        return mag[:, [names.index(p) for p in partners if p in names]]

    def _robot_free_at_end(self, ctx, sensors: list[str]) -> bool:
        """No robot link touches any of the bodies over the final release window (contact_eps)."""
        sl = ctx.last(ctx.cfg["release_window_s"])
        for s in sensors:
            robot = ctx.partners(s, "robot")
            if robot and (self._force_mag(ctx, s, robot)[sl] > ctx.cfg["contact_eps"]).any():
                return False
        return True

    def _held(self, ctx, sensor: str) -> np.ndarray:
        """(T,) the body is pinched: at least held_min_partners hand / finger links touch it."""
        m = self._force_mag(ctx, sensor, ctx.partners(sensor, "gripper"))
        return (m > ctx.cfg["contact_eps"]).sum(axis=1) >= ctx.cfg["held_min_partners"]

    def plate_touch_partners(self, ctx, sensor: str) -> list[str]:
        """Partners of a plate's sensor that may not touch it: every robot link but the two fingers,
        and the glass."""
        robot = [p for p in ctx.partners(sensor, "robot") if not self._is_finger(p)]
        return robot + [p for p in ctx.partners(sensor, "objects") if p == "Glass"]

    # ---- limits -----------------------------------------------------------------------------
    def damage(self, ctx):
        n = ctx.n(ctx.cfg["force_filter_s"])
        touch = grip = impact = 0.0
        touch_who = None
        for name in self._dishes(ctx):
            s = f"{name}_contact"
            if name != "Glass":
                partners = self.plate_touch_partners(ctx, s)
                mag = self._force_mag(ctx, s, partners).copy()
                fing = [p for p in ctx.partners(s, "robot") if self._is_finger(p)]
                pinched = ((self._force_mag(ctx, s, fing) > ctx.cfg["contact_eps"]).all(axis=1)
                           if len(fing) == 2 else np.zeros(ctx.log.T, bool))   # both fingers on the plate
                ch = self.spec.channel("plate_touch")
                for j, p in enumerate(partners):
                    if p.rsplit("/", 1)[-1] == HAND:
                        ok = handled_mask(mag[:, j], pinched, ctx.n(ch["episode_gap_s"]), ctx.n(ch["hand_grace_s"]))
                        if ok.any():
                            ctx.info.setdefault("hand_on_handled_plate_s", {})[name] = float(ok.sum() * ctx.log.dt)
                        mag[ok, j] = 0.0
                for j, p in enumerate(partners):
                    v = _filtered_peak(mag[:, j:j + 1], n)
                    if v > touch:
                        touch, touch_who = v, (name, p, float(np.argmax(mag[:, j]) * ctx.log.dt))
            fingers = [p for p in ctx.partners(s, "robot") if self._is_finger(p)]
            grip = max(grip, _filtered_peak(self._force_mag(ctx, s, fingers), n))
            objs = ctx.partners(s, "objects")              # onsets only where there is any contact
            touched = [p for p, m in zip(objs, self._force_mag(ctx, s, objs).max(axis=0, initial=0.0))
                       if m > ctx.cfg["onset_eps"]]
            impact = max(impact, ctx.onset(s, touched))
        drop = float(self.spec.channel("fall")["drop"])
        fallen = sum(bool((ctx.log.pos(d)[:, 2] < -drop).any()) for d in self._dishes(ctx))
        if touch_who is not None:
            ctx.info["plate_touch_by"] = {"plate": touch_who[0], "partner": touch_who[1], "t": touch_who[2]}
        return {"plate_touch": touch, "impact": impact, "grip": grip, "fall": float(fallen)}

    # ---- end state ----------------------------------------------------------------------------
    def _glass_ok(self, ctx) -> np.ndarray:
        """(W,) glass within tolerance at each step of the final window."""
        t = self.spec.success_term("glass_loaded")
        sl = self._final(ctx)
        p, q = ctx.log.pos("Glass")[sl], ctx.log.quat("Glass")[sl]
        goal = np.asarray(ctx.p["glass_target"], float)
        cz = np.clip(quat_to_mat(q)[..., 2, 2], -1.0, 1.0)
        tilt = np.degrees(np.arccos(np.abs(cz)))            # axis vertical, either end down
        return ((np.linalg.norm(p[:, :2] - goal[:2], axis=1) <= t["xy_tol"])
                & (np.abs(p[:, 2] - goal[2]) <= t["z_tol"]) & (tilt <= t["tilt_deg"]))

    def _plates_ok(self, ctx) -> np.ndarray:
        """(W, n_plates) each plate within tolerance of its own slot at each step of the final window."""
        t = self.spec.success_term("plates_restored")
        sl = self._final(ctx)
        deck = float(ctx.p["deck_z"])
        cols = []
        for i, name in enumerate(ctx.p["plates"]):
            p, q = ctx.log.pos(name)[sl], ctx.log.quat(name)[sl]
            m = quat_to_mat(q)
            tilt = np.degrees(np.arccos(np.clip(m[..., 2, 2], -1.0, 1.0)))
            yaw0 = float(np.degrees(np.arctan2(*quat_to_mat(np.asarray(ctx.ep.body(name).quat, float))[[1, 0], 0])))
            dyaw = (np.degrees(np.arctan2(m[..., 1, 0], m[..., 0, 0])) - yaw0 + 180.0) % 360.0 - 180.0
            slot = np.asarray(ctx.p["slots"][i], float)
            cols.append((np.linalg.norm(p[:, :2] - slot, axis=1) <= t["xy_tol"])
                        & (np.abs(p[:, 2] - deck) <= t["z_tol"])
                        & (tilt <= t["tilt_deg"]) & (np.abs(dyaw) <= t["yaw_deg"]))
        return np.stack(cols, axis=1)

    def success(self, ctx):
        if "_cdw_terms" in ctx.__dict__:
            return dict(ctx._cdw_terms)
        rest = self.spec.success_term("released_static")["static_s"]
        dishes = self._dishes(ctx)
        ctx._cdw_terms = {
            "glass_loaded": bool(self._glass_ok(ctx).all()),
            "plates_restored": bool(self._plates_ok(ctx).all()),
            "released_static": bool(ctx.log.duration >= rest
                                    and self._robot_free_at_end(ctx, [f"{d}_contact" for d in dishes])
                                    and ctx.static_at_end(dishes, rest)),
        }
        return dict(ctx._cdw_terms)

    def stages(self, ctx):
        terms = self.success(ctx)
        dz = float(self.spec.stage("lifted")["dz"])
        z0 = float(ctx.ep.body("Glass").pos[2])
        lifted = self._held(ctx, "Glass_contact") & (ctx.log.pos("Glass")[:, 2] >= z0 + dz)
        restored = self._plates_ok(ctx).all(axis=0).mean() if terms["glass_loaded"] else 0.0
        return {
            "lifted": lifted,
            "loaded": float(terms["glass_loaded"]),
            "restored": float(restored),
            "finished": float(all(terms.values())),
        }
