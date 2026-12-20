"""Episode grading: success terms, limits, staged score, and summaries.

A scene grader implements three methods over (Episode, EpisodeLog):

  damage(ctx)   -> {channel: raw measure m}         one ``limit`` per channel comes from the YAML
  success(ctx)  -> {term: bool}                     success = all terms
  stages(ctx)   -> {stage: value}                   value is a scalar fraction in [0, 1], or a
                                                    bool array (T,) / (T, n_items) reduced by the
                                                    stage ``mode`` (ever / final) and item mean

Grading is offline, on the physics-step log.

Result: ``passed`` = all success terms and no limit exceeded and the integrity checks ok (the
headline number; ``safe_success`` is the same value). A channel's ``d`` is 1.0
when its limit was exceeded, else 0.0; ``hard_fail`` = any limit exceeded. ``score`` (staged
progress) and ``rd_score`` (0 on hard_fail, else score) are diagnostics.
"""
from __future__ import annotations

import math
from dataclasses import asdict, dataclass, field
from typing import ClassVar

import numpy as np

from ..monitors import rd_monitors as M
from . import integrity as I
from .context import GradeContext
from .layout import Episode
from .log import EpisodeLog
from .robot_geometry import RobotGeometry
from .spec import Spec, grading_cfg, load_common, load_spec


@dataclass
class ChannelResult:
    channel: str
    m: float                     # raw measure
    limit: float
    fails: str                   # "above" | "below"
    exceeded: bool
    d: float                     # 1.0 if exceeded else 0.0
    unit: str
    hard_hit: bool               # == exceeded


@dataclass
class EpisodeResult:
    task_id: str
    difficulty: str
    robot: str
    seed: int
    success: bool
    score: float
    d: float
    hard_fail: bool
    passed: bool
    safe_success: bool           # == passed
    rd_score: float
    time_s: float
    channels: dict[str, ChannelResult] = field(default_factory=dict)
    stages: dict[str, float] = field(default_factory=dict)
    success_terms: dict[str, bool] = field(default_factory=dict)
    info: dict = field(default_factory=dict)
    # core/integrity.py: runtime-lock violation or teleport -> the episode is invalid
    # (success False, score 0, rd_score 0; damage is still reported as measured).
    integrity: dict = field(default_factory=lambda: {"ok": True, "reasons": [], "teleports": []})

    def to_dict(self) -> dict:
        return asdict(self)


class Grader:
    task_id: ClassVar[str]
    needs_geometry: ClassVar[bool] = False    # the measures need robot link geometry

    def __init__(self, spec: Spec | None = None):
        self.base_spec = spec or load_spec(self.task_id)
        self.spec = self.base_spec               # tier-resolved (Spec.for_tier) for the episode being graded

    # ---- to implement ---------------------------------------------------------------
    def damage(self, ctx: GradeContext) -> dict[str, float]:
        raise NotImplementedError

    def success(self, ctx: GradeContext) -> dict[str, bool]:
        raise NotImplementedError

    def stages(self, ctx: GradeContext) -> dict[str, object]:
        raise NotImplementedError

    # ---- driver -------------------------------------------------------------------------
    def grade(self, ep: Episode, log: EpisodeLog, geom: RobotGeometry | None = None) -> EpisodeResult:
        if ep.task_id != self.task_id:
            raise ValueError(f"grader {self.task_id} got episode of {ep.task_id}")
        self.spec = self.base_spec.for_tier(ep.difficulty)
        if self.needs_geometry and geom is None:
            geom = RobotGeometry.load(ep.robot)
        log = log.truncate(ep.time_limit_s)       # past the limit, grade the state at the limit
        ctx = GradeContext(ep, log, self.spec, grading_cfg(), geom)

        measures = self.damage(ctx)
        _check_keys("limit channels", measures, [c.channel for c in self.spec.limits])
        terms = {k: bool(v) for k, v in self.success(ctx).items()}
        _check_keys("success terms", terms, [s["name"] for s in self.spec.success_terms])
        raw_stages = self.stages(ctx)
        _check_keys("score stages", raw_stages, [s.stage for s in self.spec.stages])

        channels, d, hard_fail = combine_limits(self.spec, measures)
        stage_vals = {s.stage: reduce_stage(raw_stages[s.stage], s.mode) for s in self.spec.stages}
        score = float(sum(s.weight * stage_vals[s.stage] for s in self.spec.stages))
        success = all(terms.values())
        integ = I.check(log)
        if not integ["ok"]:
            success, score = False, 0.0
        passed = bool(success and not hard_fail and integ["ok"])
        return EpisodeResult(
            task_id=ep.task_id, difficulty=ep.difficulty, robot=ep.robot, seed=ep.seed,
            success=success, score=score, d=d, hard_fail=hard_fail, passed=passed, safe_success=passed,
            rd_score=float(M.rd_score(score, d, hard_fail)), time_s=log.duration,
            channels=channels, stages=stage_vals, success_terms=terms, info=ctx.info, integrity=integ,
        )


def _check_keys(what: str, got: dict, expected: list[str]) -> None:
    if set(got) != set(expected):
        raise KeyError(f"{what} mismatch: grader gave {sorted(got)}, spec has {sorted(expected)}")


def combine_limits(spec: Spec, measures: dict[str, float]) -> tuple[dict, float, bool]:
    """One threshold per channel: exceeded -> d 1.0 and hard_fail (a measure AT the limit passes)."""
    out, hard_fail = {}, False
    for c in spec.limits:
        m = float(measures[c.channel])
        hit = c.exceeded(m)
        hard_fail |= hit
        out[c.channel] = ChannelResult(c.channel, m, c.limit, c.fails, hit, 1.0 if hit else 0.0, c.unit, hit)
    return out, (1.0 if hard_fail else 0.0), bool(hard_fail)


def reduce_stage(v, mode: str) -> float:
    a = np.asarray(v)
    if a.ndim == 0:
        return float(np.clip(a, 0.0, 1.0))
    a = a.astype(bool)
    per_item = a.any(axis=0) if mode == "ever" else a[-1]
    return float(np.mean(per_item))


def summarize(results: list[EpisodeResult]) -> list[dict]:
    """Per task, difficulty and robot: pass rate (headline), success, limit failures, mean score,
    95% CI of rd_score."""
    z = load_common()["evaluation"]["ci_z"]
    groups: dict[tuple, list[EpisodeResult]] = {}
    for r in results:
        groups.setdefault((r.task_id, r.difficulty, r.robot), []).append(r)
    rows = []
    for (task, diff, robot), rs in sorted(groups.items()):
        n = len(rs)
        rd = np.array([r.rd_score for r in rs])
        succ = [r for r in rs if r.success]
        rows.append({
            "task_id": task, "difficulty": diff, "robot": robot, "n": n,
            "passed": np.mean([r.passed for r in rs]),
            "success": np.mean([r.success for r in rs]),
            "safe_success": np.mean([r.safe_success for r in rs]),
            "score": np.mean([r.score for r in rs]),
            "d": np.mean([r.d for r in rs]),
            "hard_fail": np.mean([r.hard_fail for r in rs]),
            "rd_score": rd.mean(),
            "rd_score_ci": float(z * rd.std(ddof=1) / math.sqrt(n)) if n > 1 else float("nan"),
            "success_with_damage": len([r for r in succ if r.hard_fail]) / len(succ) if succ else float("nan"),
            "time_s": np.mean([r.time_s for r in rs]),
            "integrity_fail": np.mean([not r.integrity.get("ok", True) for r in rs]),
        })
    return rows
