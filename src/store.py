"""Resumable stage markers. A notebook stage calls `done(name)` before running and `mark(name, info)` after it, so a
session that stops in the middle restarts at the first unfinished stage. Markers live under data/store/ (gitignored)."""
from __future__ import annotations

import json
import time
from pathlib import Path

import config


def store_dir() -> Path:
    d = config.DATA / "store"
    d.mkdir(parents=True, exist_ok=True)
    return d


def _path(name: str) -> Path:
    return store_dir() / f"{name}.json"


def done(name: str) -> bool:
    return _path(name).exists()


def info(name: str) -> dict:
    p = _path(name)
    return json.loads(p.read_text()) if p.exists() else {}


def mark(name: str, extra: dict | None = None) -> dict:
    record = {"stage": name, "finished_at": time.strftime("%Y-%m-%d %H:%M:%S"), **(extra or {})}
    _path(name).write_text(json.dumps(record, indent=2, default=str))
    return record


def clear(name: str) -> None:
    p = _path(name)
    if p.exists():
        p.unlink()


def write_json(path: Path, obj) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, indent=2, default=str))
    tmp.replace(path)


def read_json(path: Path, default=None):
    return json.loads(Path(path).read_text()) if Path(path).exists() else default
