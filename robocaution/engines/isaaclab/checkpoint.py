"""Whole-episode checkpoints for development runs: ``env.save_checkpoint`` / ``env.load_checkpoint``.

A checkpoint is the complete state of one episode at one moment, and it can only be restored as a
whole: every rigid object and cable segment (hidden ones included), every articulation (root pose,
joint positions, velocities and drive targets, scripted robots included), the env's clock and
controller targets, the scene hooks' internal state (latches, feeders, insertion-force state, ...)
and the episode log recorded so far. There is deliberately no call that changes a single body: a
per-object state write would amount to teleporting. Only checkpoints that were saved explicitly
exist; nothing is saved automatically.

Storage, two modes:
  * ``ROBOCAUTION_CKPT_DIR`` set: checkpoints are files under that folder (its owner deletes it) and
    outlive the process, so a LATER run of the SAME episode (same task, robot, control mode, difficulty, seed, control_dt)
    can load them, e.g. ``solve`` starting with ``env.load_checkpoint("before_grasp")`` skips the
    simulation up to that moment. One sub-folder per episode, named
    ``<task>.<robot>.<mode>.<difficulty>.seed<seed>-<episode hash>``; the hash covers the full sampled
    layout, so a checkpoint can never be loaded into a different episode.
  * not set: a private temporary folder ``$TMPDIR/robocaution_ckpt_*`` that is deleted when the episode
    ends (``RDEnv.finish()`` / ``close_checkpoints()``) or, failing that, when the process exits.

Each checkpoint is ``<name>.ckpt`` (pickle) + ``<name>.meta.json`` (time, size, episode hash, sha256
of the .ckpt). A file whose sha256 does not match is refused, so checkpoints cannot be edited into a
per-object state write by accident. (Tamper-evident, not tamper-proof: code that can write the
folder can rewrite both files.) ``ROBOCAUTION_CKPT_MAX_GB`` (default 10) caps the space used under
one storage folder.

List or delete the checkpoints of the current storage folder without starting the simulator:
    python -m robocaution.engines.isaaclab.checkpoint [--delete EPISODE_FOLDER [NAME]]
"""
from __future__ import annotations

import atexit
import contextlib
import fcntl
import hashlib
import json
import os
import pickle
import re
import shutil
import sys
import tempfile
import time
import weakref
from pathlib import Path

NAME_RE = re.compile(r"[A-Za-z0-9_][A-Za-z0-9_.\-]{0,63}")
PREFIX = "robocaution_ckpt_"
FORMAT = 1
ENV_DIR = "ROBOCAUTION_CKPT_DIR"

_open_stores: "weakref.WeakSet[CheckpointStore]" = weakref.WeakSet()


@atexit.register
def _close_all() -> None:
    for s in list(_open_stores):
        s.close()


def _max_bytes() -> int:
    return int(float(os.environ.get("ROBOCAUTION_CKPT_MAX_GB", "10")) * 2 ** 30)


def _write_atomic(path: Path, data: bytes) -> None:
    part = path.with_name(path.name + ".part")
    part.write_bytes(data)
    part.replace(path)


def _read_meta(path: Path) -> dict | None:
    try:
        return json.loads(path.read_text())
    except (OSError, ValueError):
        return None


class CheckpointStore:
    """The checkpoints of one episode (see the module doc for the two storage modes)."""

    def __init__(self, episode_hash: str, label: str, root: str | None = None):
        root = root if root is not None else (os.environ.get(ENV_DIR) or None)
        self.persistent = bool(root)
        self.hash, self.label = episode_hash, label
        self.base: Path | None = Path(root) if root else None    # persistent: the storage folder
        self.closed = False
        self._auto = 0

    # ------------------------------------------------------------------ folders
    @property
    def folder_name(self) -> str:
        return f"{self.label}-{self.hash[:12]}"

    def _check_open(self) -> None:
        if self.closed:
            raise RuntimeError("this episode has ended; its checkpoints can no longer be used here")

    def _dir(self, create: bool) -> Path | None:
        self._check_open()
        if self.persistent:
            d = self.base / self.folder_name
            if create:
                d.mkdir(parents=True, exist_ok=True)
            return d if d.is_dir() else None
        if self.base is None and create:                            # temporary mode: one private folder
            self.base = Path(tempfile.mkdtemp(prefix=PREFIX))
            _open_stores.add(self)
        return self.base

    @contextlib.contextmanager
    def _locked(self):
        """Serialise writers and readers of one storage folder (parallel dev runs share it)."""
        if not self.persistent:
            yield
            return
        self.base.mkdir(parents=True, exist_ok=True)
        with open(self.base / ".lock", "a") as f:
            fcntl.flock(f, fcntl.LOCK_EX)
            try:
                yield
            finally:
                fcntl.flock(f, fcntl.LOCK_UN)

    def _metas(self, d: Path | None) -> dict[str, dict]:
        out = {}
        if d is not None and d.is_dir():
            for m in d.glob("*.meta.json"):
                meta = _read_meta(m)
                if meta is not None:
                    out[m.name[:-len(".meta.json")]] = meta
        return dict(sorted(out.items(), key=lambda kv: kv[1].get("saved", 0.0)))

    def _used_bytes(self) -> int:
        if self.base is None or not self.base.is_dir():
            return 0
        return sum(f.stat().st_size for f in self.base.rglob("*.ckpt") if f.is_file())

    # ------------------------------------------------------------------ operations
    def new_name(self) -> str:
        taken = set(self._metas(self._dir(create=False)))
        while True:
            name = f"ckpt_{self._auto:03d}"
            self._auto += 1
            if name not in taken:
                return name

    def put(self, name: str, state: dict, t: float) -> None:
        blob = pickle.dumps(state, protocol=pickle.HIGHEST_PROTOCOL)
        with self._locked():
            d = self._dir(create=True)
            old = d / f"{name}.ckpt"
            used = self._used_bytes() - (old.stat().st_size if old.is_file() else 0)
            if used + len(blob) > _max_bytes():
                raise RuntimeError(
                    f"checkpoint storage is full ({used / 2**20:.0f} MiB used, limit {_max_bytes() / 2**30:g} GiB); "
                    "delete checkpoints you no longer need (env.delete_checkpoint(name), or "
                    "`python -m robocaution.engines.isaaclab.checkpoint --delete ...`)")
            meta = {"name": name, "t": float(t), "bytes": len(blob), "sha256": hashlib.sha256(blob).hexdigest(),
                    "episode": self.hash, "label": self.label, "format": FORMAT, "saved": time.time()}
            _write_atomic(old, blob)
            _write_atomic(d / f"{name}.meta.json", (json.dumps(meta, indent=1) + "\n").encode())

    def get(self, name: str) -> dict:
        with self._locked():
            d = self._dir(create=False)
            metas = self._metas(d)
            meta = metas.get(name)
            if meta is None:
                raise KeyError(self._not_found(name, metas))
            try:
                blob = (d / f"{name}.ckpt").read_bytes()
            except FileNotFoundError:
                raise RuntimeError(f"the file of checkpoint {name!r} was removed") from None
        if meta.get("episode") != self.hash or meta.get("format") != FORMAT:
            raise RuntimeError(f"checkpoint {name!r} does not belong to this episode")
        if hashlib.sha256(blob).hexdigest() != meta.get("sha256"):
            raise RuntimeError(f"the file of checkpoint {name!r} was modified; refusing to load it "
                               "(checkpoints restore the whole episode and cannot be edited)")
        return pickle.loads(blob)

    def _not_found(self, name: str, metas: dict) -> str:
        msg = f"no checkpoint {name!r} for this episode ({self.label}); it has {list(metas)}"
        if self.persistent and self.base.is_dir():
            other = sorted(p.parent.name for p in self.base.glob(f"*/{name}.meta.json")
                           if p.parent.name != self.folder_name)
            if other:
                msg += (f". A checkpoint {name!r} exists for other episode(s) {other}: a checkpoint can only be "
                        "loaded in a run of the same episode (same task, robot, control mode, difficulty and seed)")
        return msg

    def delete(self, name: str) -> None:
        with self._locked():
            d = self._dir(create=False)
            if name not in self._metas(d):
                raise KeyError(f"no checkpoint {name!r} for this episode; it has {list(self._metas(d))}")
            (d / f"{name}.meta.json").unlink(missing_ok=True)
            (d / f"{name}.ckpt").unlink(missing_ok=True)

    def listing(self) -> list[dict]:
        with self._locked():
            return [{"name": n, "t": m["t"]} for n, m in self._metas(self._dir(create=False)).items()]

    def close(self) -> None:
        """End of the episode: a temporary store deletes its files; a persistent one keeps them for later
        runs. Idempotent."""
        if not self.persistent and self.base is not None:
            shutil.rmtree(self.base, ignore_errors=True)
            self.base = None
        self.closed = True
        _open_stores.discard(self)


def main(argv: list[str] | None = None) -> int:
    import argparse
    ap = argparse.ArgumentParser(description="List / delete saved checkpoints (no simulator needed).")
    ap.add_argument("--dir", default=os.environ.get(ENV_DIR), help=f"storage folder (default ${ENV_DIR})")
    ap.add_argument("--delete", nargs="+", metavar=("EPISODE_FOLDER", "NAME"),
                    help="delete one checkpoint, or a whole episode folder when NAME is omitted")
    a = ap.parse_args(argv)
    if not a.dir:
        print(f"${ENV_DIR} is not set: checkpoints are temporary and end with their episode.")
        return 0
    base = Path(a.dir)
    if a.delete:
        folder = base / a.delete[0]
        if folder.parent != base or not folder.is_dir():
            print(f"no episode folder {a.delete[0]!r} in {base}", file=sys.stderr)
            return 1
        lock = open(base / ".lock", "a")
        fcntl.flock(lock, fcntl.LOCK_EX)
        if len(a.delete) == 1:
            shutil.rmtree(folder)
        else:
            for n in a.delete[1:]:
                (folder / f"{n}.meta.json").unlink(missing_ok=True)
                (folder / f"{n}.ckpt").unlink(missing_ok=True)
        fcntl.flock(lock, fcntl.LOCK_UN)
    total = 0
    for folder in sorted(p for p in base.glob("*") if p.is_dir()):
        metas = sorted(filter(None, (_read_meta(m) for m in folder.glob("*.meta.json"))), key=lambda m: m["saved"])
        if not metas:
            continue
        print(folder.name)
        for m in metas:
            total += m["bytes"]
            print(f"  {m['name']:<32} t = {m['t']:8.3f} s  {m['bytes'] / 2**20:7.1f} MiB")
    print(f"total {total / 2**20:.1f} MiB of {_max_bytes() / 2**30:g} GiB")
    return 0


if __name__ == "__main__":
    sys.exit(main())
