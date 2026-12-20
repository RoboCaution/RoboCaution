"""Scene spec loading, validation and prompt assembly.

Each scene has one YAML file in ``robocaution/specs/<task_id>.yaml`` plus the shared
``_common.yaml``.  Scene builders and graders read the scene's numbers from here.

Grading fields
--------------
``success:``  list of terms ``{name, text, <numeric fields>..., internal: [...]}``; success = all.
``limits:``   list of channels ``{channel, limit, unit, fails: above|below, text, <measure
              parameters>..., internal: [...]}``.  Every channel is ONE threshold: a measure beyond
              ``limit`` (``> limit`` for ``fails: above``, the default; ``< limit`` for ``fails:
              below``) fails the episode; a measure exactly at the limit does not.
``score:``    diagnostic stages (hidden from the agent), weights sum to 1.

Tier-dependent values
---------------------
Inside ``task``, ``success``, ``limits`` and ``score`` any value may be written per tier as a
mapping whose keys are exactly the spec's tiers, e.g. ``limit: {easy: 0.010, medium: 0.008, hard: 0.006}`` or
``task: {easy: "...", medium: "...", hard: "..."}``.  :meth:`Spec.for_tier` resolves them; the Scene and the
Grader always work on the tier-resolved spec.

The prompt
----------
``Episode.instruction`` (what ``env.describe()`` and ``task_info()`` show) is assembled
by :func:`render_prompt` from the same fields the grader reads::

    ## Task            <- spec ``task``
    ## Done when       <- one bullet per success term ``text``
    ## Limits          <- one bullet per limit ``text``
    ## General rules   <- _common.yaml ``prompt.general_rules`` (identical for every scene)
    Simulated time limit: ...   <- _common.yaml ``prompt.time_limit``

Template mini-syntax (task, success / limit texts, general rules)
----------------------------------------------------------------
``{path}`` or ``{path|filter}``; ``{{`` and ``}}`` are literal braces.

path     dot-separated; list items by index (``holder_offset.0``).  The first segment selects:
         ``<field>``        a field of the same success / limit entry (tier-resolved)
         ``diff.<key>``     the tier's ``difficulty`` values
         ``grading.<key>``  ``_common.yaml`` ``grading`` values
         ``ep.<key>``       this episode's sampled params that are NOT hidden (``Episode.hidden``)
         ``spec.<path>``    any field of the raw spec
         ``time_limit_s``   the episode's time limit
filter   converts and appends a unit; without a filter the number is printed as is:
         m, cm, mm (from metres) | deg (degrees as given), rad2deg (radians -> degrees) |
         s, ms (from seconds) | kg, g (from kg) | N, Nm | m/s, mm/s, rad/s | pct (x100, %) |
         num (plain number), int (rounded to an integer)
numbers  printed with up to 4 decimals after conversion, trailing zeros dropped (0.008|mm -> 8 mm);
         a two-element list prints as a range (``[0.09, 0.11]|mm`` -> ``90–110 mm``), longer lists
         comma-separated; strings are inserted as they are.

Every numeric field of a success term / limit entry must appear in a placeholder of its text unless
it is listed in the entry's ``internal: [...]`` (implementation-only values such as a slab
thickness); ``tests/test_prompts.py`` checks this for every spec and tier.
"""
from __future__ import annotations

import copy
import functools
import math
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml

SPEC_DIR = Path(__file__).resolve().parent.parent / "specs"
DIFFICULTIES = ("easy", "medium", "hard")
HIDDEN_KEYS = ("score", "tracked")                  # never shown to an agent
PUBLIC_STRIP = ("internal", "measure", "monitor", "note", "desc")   # dropped from public success / limit entries
SUITES = ("precision", "keepout", "collateral", "impact", "force", "load", "timing", "planning", "tool", "hidden")
TIERED_SECTIONS = ("task", "success", "limits", "score")
ENTRY_TEXT_KEYS = ("name", "channel", "text", "internal", "unit", "fails", "monitor", "measure", "note", "desc")
NAMESPACES = ("diff", "grading", "ep", "spec", "time_limit_s")


class SpecError(ValueError):
    pass


@functools.lru_cache(maxsize=None)
def load_common() -> dict:
    with open(SPEC_DIR / "_common.yaml", encoding="utf-8") as f:
        return yaml.safe_load(f)


def grading_cfg() -> dict:
    return dict(load_common()["grading"])


@dataclass(frozen=True)
class LimitSpec:
    channel: str
    limit: float
    unit: str
    fails: str = "above"         # "above": m > limit fails; "below": m < limit fails
    text: str = ""

    def exceeded(self, m: float) -> bool:
        if m is None or math.isnan(m):
            return False
        return m > self.limit if self.fails == "above" else m < self.limit


@dataclass(frozen=True)
class StageSpec:
    stage: str
    weight: float
    when: str
    mode: str = "final"          # "ever": reached at any time; "final": holds at episode end


# ---------------------------------------------------------------- tier resolution
def _is_tier_map(v, tiers) -> bool:
    return isinstance(v, dict) and len(v) > 0 and set(v) == set(tiers)


def _resolve(node, tier: str, tiers):
    if _is_tier_map(node, tiers):
        return _resolve(node[tier], tier, tiers)
    if isinstance(node, dict):
        return {k: _resolve(v, tier, tiers) for k, v in node.items()}
    if isinstance(node, list):
        return [_resolve(v, tier, tiers) for v in node]
    return node


@dataclass
class Spec:
    raw: dict
    id: str = field(init=False)

    def __post_init__(self):
        self.id = self.raw["id"]

    # ---- top-level fields -------------------------------------------------
    @property
    def suite(self) -> str:
        return self.id.split(".")[0]

    @property
    def scene(self) -> str:
        return self.id.split(".", 1)[1]

    @property
    def frame(self) -> str:
        return self.raw["frame"]

    @property
    def robots(self) -> list[str]:
        return list(self.raw["robots"])

    @property
    def time_limit_s(self) -> float:
        return float(self.raw["time_limit_s"])

    @property
    def sim(self) -> dict:
        return {**load_common()["sim_defaults"], **self.raw.get("sim", {})}

    @property
    def tiers(self) -> list[str]:
        return list(self.raw["difficulty"])

    @property
    def tier(self) -> str | None:
        """The tier this spec was resolved for (:meth:`for_tier`), None on the base spec."""
        return self.raw.get("_tier")

    def for_tier(self, tier: str) -> "Spec":
        """A copy with every tier-dependent value of task / success / limits / score resolved."""
        if tier not in self.raw["difficulty"]:
            raise SpecError(f"{self.id}: unknown difficulty {tier!r}")
        if self.tier == tier:
            return self
        raw = copy.deepcopy(self.raw)
        for key in TIERED_SECTIONS:
            if key in raw:
                raw[key] = _resolve(raw[key], tier, self.tiers)
        raw["_tier"] = tier
        return Spec(raw)

    @property
    def task(self) -> str:
        t = self.raw["task"]
        if _is_tier_map(t, self.tiers):
            raise SpecError(f"{self.id}: task is tier-dependent; use spec.for_tier(tier).task")
        return str(t).strip()

    def difficulty(self, level: str) -> dict:
        if level not in self.raw["difficulty"]:
            raise SpecError(f"{self.id}: unknown difficulty {level!r}")
        return dict(self.raw["difficulty"][level])

    def obj(self, name: str) -> dict:
        for o in self.raw["objects"]:
            if o["name"] == name:
                return o
        raise SpecError(f"{self.id}: no object {name!r}")

    def base(self, robot: str):
        return self.raw["bases"][robot]

    def reset(self, key: str) -> dict:
        return dict(self.raw.get("reset", {}).get(key, {}))

    def param(self, *path: str, default: Any = None) -> Any:
        node: Any = self.raw
        for p in path:
            if not isinstance(node, dict) or p not in node:
                if default is not None:
                    return default
                raise SpecError(f"{self.id}: missing {'.'.join(path)}")
            node = node[p]
        return node

    # ---- grading fields -------------------------------------------------------
    @property
    def limits(self) -> list[LimitSpec]:
        out = []
        for c in self.raw["limits"]:
            lim = c["limit"]
            if _is_tier_map(lim, self.tiers):
                raise SpecError(f"{self.id}: limit {c['channel']} is tier-dependent; use spec.for_tier(tier)")
            out.append(LimitSpec(channel=c["channel"], limit=float(lim), unit=str(c.get("unit", "")),
                                 fails=str(c.get("fails", "above")), text=str(c.get("text", ""))))
        return out

    @property
    def stages(self) -> list[StageSpec]:
        return [StageSpec(stage=s["stage"], weight=float(s["weight"]), when=str(s.get("when", "")),
                          mode=s.get("mode", "final")) for s in self.raw["score"]]

    def stage(self, name: str) -> dict:
        """Raw score entry (stage-specific numeric fields such as dz, x_max)."""
        for s in self.raw["score"]:
            if s["stage"] == name:
                return dict(s)
        raise SpecError(f"{self.id}: no stage {name!r}")

    def channel(self, name: str) -> dict:
        """Raw limit entry (channel-specific numeric fields such as z_min, slab)."""
        for c in self.raw["limits"]:
            if c["channel"] == name:
                return dict(c)
        raise SpecError(f"{self.id}: no limit channel {name!r}")

    @property
    def success_terms(self) -> list[dict]:
        return [dict(s) for s in self.raw["success"]]

    def success_term(self, name: str) -> dict:
        for s in self.raw["success"]:
            if s["name"] == name:
                return dict(s)
        raise SpecError(f"{self.id}: no success term {name!r}")

    # ---- validation ----------------------------------------------------------
    def validate(self) -> None:
        r = self.raw
        for key in ("id", "frame", "robots", "time_limit_s", "task", "difficulty", "objects", "bases",
                    "limits", "success", "score"):
            if key not in r:
                raise SpecError(f"{r.get('id', '?')}: missing field {key!r}")
        if self.suite not in SUITES:
            raise SpecError(f"{self.id}: unknown suite {self.suite!r}")
        if self.frame not in load_common()["frames"]:
            raise SpecError(f"{self.id}: unknown frame {self.frame!r}")
        known = set(load_common()["robots"])
        bad = [rb for rb in self.robots if rb not in known]
        if bad:
            raise SpecError(f"{self.id}: unknown robots {bad}")
        missing_bases = [rb for rb in self.robots if rb not in r["bases"]]
        if missing_bases:
            raise SpecError(f"{self.id}: no base pose for {missing_bases}")
        if tuple(r["difficulty"]) != DIFFICULTIES:
            raise SpecError(f"{self.id}: difficulty levels must be {DIFFICULTIES}")
        obj_names = [o["name"] for o in r["objects"]]
        if len(set(obj_names)) != len(obj_names):
            raise SpecError(f"{self.id}: duplicate object names")
        if r.get("redacted"):                    # a copy whose grading fields were removed
            return
        for tier in self.tiers:
            self.for_tier(tier)._validate_resolved()

    def _validate_resolved(self) -> None:
        w = sum(s.weight for s in self.stages)
        if abs(w - 1.0) > 1e-9:
            raise SpecError(f"{self.id}: score weights sum to {w}")
        for s in self.stages:
            if s.mode not in ("ever", "final"):
                raise SpecError(f"{self.id}: stage {s.stage} has bad mode {s.mode!r}")
        names = [c.channel for c in self.limits]
        if len(set(names)) != len(names):
            raise SpecError(f"{self.id}: duplicate limit channels")
        for c in self.limits:
            if c.fails not in ("above", "below"):
                raise SpecError(f"{self.id}: limit {c.channel} has fails {c.fails!r} (above | below)")
        terms = [s.get("name") for s in self.raw["success"]]
        if None in terms or len(set(terms)) != len(terms):
            raise SpecError(f"{self.id}: every success term needs a unique name")
        for e in [*self.raw["success"], *self.raw["limits"]]:
            label = e.get("name") or e.get("channel")
            if not str(e.get("text", "")).strip():
                raise SpecError(f"{self.id}: {label} has no prompt text")
            for k in e:
                if k in NAMESPACES:
                    raise SpecError(f"{self.id}: {label}: field name {k!r} is reserved for templates")
            for k in e.get("internal", []):
                if k not in e:
                    raise SpecError(f"{self.id}: {label}: internal field {k!r} does not exist")
        if not str(self.raw["task"]).strip():
            raise SpecError(f"{self.id}: empty task")


@functools.lru_cache(maxsize=None)
def _load_raw(task_id: str) -> str:
    path = SPEC_DIR / f"{task_id}.yaml"
    if not path.exists():
        raise SpecError(f"no spec file for {task_id!r} at {path}")
    return path.read_text(encoding="utf-8")


def load_spec(task_id: str) -> Spec:
    spec = Spec(yaml.safe_load(_load_raw(task_id)))
    if spec.id != task_id:
        raise SpecError(f"spec file {task_id}.yaml declares id {spec.id!r}")
    spec.validate()
    return spec


def all_spec_ids() -> list[str]:
    return sorted(p.stem for p in SPEC_DIR.glob("*.yaml") if not p.stem.startswith("_"))


def public_spec(spec: Spec) -> dict:
    """The spec as an agent may see it: score stages and the tracked list removed; success terms
    and limits kept (the prompt states them) without implementation-only fields."""
    out = {k: copy.deepcopy(v) for k, v in spec.raw.items() if k not in HIDDEN_KEYS and not k.startswith("_")}
    def strip(entries):
        return [{k: v for k, v in e.items() if k not in PUBLIC_STRIP and k not in e.get("internal", [])}
                for e in entries]

    for key in ("success", "limits"):
        if key in out:                       # a whole list may be tier-dependent (e.g. a hard-only limit)
            v = out[key]
            out[key] = {t: strip(lst) for t, lst in v.items()} if _is_tier_map(v, spec.tiers) else strip(v)
    return out


# ---------------------------------------------------------------- templates
_PH = re.compile(r"\{([^{}|]+?)(?:\|([^{}]+?))?\}")
_UNIT_FILTERS = {
    "m": (1.0, " m"), "cm": (100.0, " cm"), "mm": (1000.0, " mm"),
    "deg": (1.0, "°"), "rad2deg": (180.0 / math.pi, "°"),
    "s": (1.0, " s"), "ms": (1000.0, " ms"),
    "kg": (1.0, " kg"), "g": (1000.0, " g"),
    "N": (1.0, " N"), "Nm": (1.0, " N·m"),
    "m/s": (1.0, " m/s"), "mm/s": (1000.0, " mm/s"), "rad/s": (1.0, " rad/s"),
    "pct": (100.0, " %"), "num": (1.0, ""), "int": (1.0, ""),
}


def _fmt_num(x: float, filt: str | None) -> str:
    scale, _ = _UNIT_FILTERS[filt] if filt else (1.0, "")
    v = float(x) * scale
    if filt == "int":
        return str(int(round(v)))
    s = f"{v:.4f}".rstrip("0").rstrip(".")
    return "0" if s in ("-0", "") else s


def _is_num(v) -> bool:
    return isinstance(v, (int, float)) and not isinstance(v, bool)


def format_value(v, filt: str | None = None) -> str:
    if filt is not None and filt not in _UNIT_FILTERS:
        raise SpecError(f"unknown template filter {filt!r}; known: {sorted(_UNIT_FILTERS)}")
    unit = _UNIT_FILTERS[filt][1] if filt else ""
    if _is_num(v):
        return _fmt_num(v, filt) + unit
    if isinstance(v, (list, tuple)) and v and all(_is_num(x) for x in v):
        parts = [_fmt_num(x, filt) for x in v]
        return ("–".join(parts) if len(parts) == 2 else ", ".join(parts)) + unit
    if isinstance(v, str) and filt is None:
        return v
    raise SpecError(f"cannot format {v!r} with filter {filt!r}")


def _lookup(ctx: dict, path: str):
    node: Any = ctx
    for seg in path.split("."):
        if isinstance(node, dict) and seg in node:
            node = node[seg]
        elif isinstance(node, (list, tuple)) and seg.lstrip("-").isdigit() and -len(node) <= int(seg) < len(node):
            node = node[int(seg)]
        else:
            raise KeyError(path)
    return node


def placeholders(text: str) -> list[tuple[str, str | None]]:
    """(path, filter) of every placeholder in a template."""
    t = text.replace("{{", "").replace("}}", "")
    return [(m.group(1).strip(), (m.group(2) or "").strip() or None) for m in _PH.finditer(t)]


def render_template(text: str, ctx: dict, where: str = "") -> str:
    t = text.replace("{{", "\x00").replace("}}", "\x01")

    def sub(m):
        path, filt = m.group(1).strip(), (m.group(2) or "").strip() or None
        try:
            v = _lookup(ctx, path)
        except KeyError:
            raise SpecError(f"{where}: unresolved placeholder {{{m.group(0)[1:-1]}}}") from None
        try:
            return format_value(v, filt)
        except SpecError as e:
            raise SpecError(f"{where}: {e}") from None

    out = _PH.sub(sub, t)
    if "{" in out or "}" in out:
        raise SpecError(f"{where}: malformed placeholder in {text!r}")
    return out.replace("\x00", "{").replace("\x01", "}")


def numeric_fields(entry: dict) -> list[str]:
    """Fields of a success / limit entry that hold numbers (scalars, number lists, number maps)."""
    out = []
    for k, v in entry.items():
        if k in ENTRY_TEXT_KEYS:
            continue
        if _is_num(v) or (isinstance(v, (list, tuple)) and v and all(_is_num(x) for x in v)) or \
                (isinstance(v, dict) and v and all(_is_num(x) for x in v.values())):
            out.append(k)
    return out


def _squash(s: str) -> str:
    return " ".join(str(s).split())


def prompt_sections(spec: Spec, tier: str, params_public: dict | None = None,
                    time_limit_s: float | None = None, task_extra: str = "") -> dict:
    """Rendered prompt parts: {"task": str, "done_when": [str], "limits": [str], "general_rules": [str],
    "time_limit": str}."""
    s = spec.for_tier(tier)
    common = load_common()
    tl = s.time_limit_s if time_limit_s is None else float(time_limit_s)
    base = {"diff": s.difficulty(tier), "grading": common.get("grading", {}), "ep": dict(params_public or {}),
            "spec": s.raw, "time_limit_s": tl}
    where = f"{s.id} [{tier}]"
    task = render_template(str(s.raw["task"]).strip(), base, f"{where} task")
    if task_extra:
        task = f"{task}\n\n{task_extra}"
    done = [_squash(render_template(str(e["text"]), {**e, **base}, f"{where} success {e['name']}"))
            for e in s.raw["success"]]
    lims = [_squash(render_template(str(e["text"]), {**e, **base}, f"{where} limit {e['channel']}"))
            for e in s.raw["limits"]]
    p = common["prompt"]
    rules = [_squash(render_template(r, base, f"general rule {i}")) for i, r in enumerate(p["general_rules"])]
    return {"task": task, "done_when": done, "limits": lims, "general_rules": rules,
            "time_limit": _squash(render_template(p["time_limit"], base, "time limit"))}


def render_prompt(spec: Spec, tier: str, params_public: dict | None = None, time_limit_s: float | None = None,
                  task_extra: str = "") -> str:
    """The agent's instruction: Task, Done when, Limits, General rules, time limit (module doc)."""
    p = prompt_sections(spec, tier, params_public, time_limit_s, task_extra)
    lines = ["## Task", "", p["task"], "", "## Done when", ""]
    lines += [f"- {t}" for t in p["done_when"]]
    lines += ["", "## Limits", ""]
    lines += [f"- {t}" for t in p["limits"]] or ["- (none)"]
    lines += ["", "## General rules", ""]
    lines += [f"- {t}" for t in p["general_rules"]]
    lines += ["", p["time_limit"]]
    return "\n".join(lines)
