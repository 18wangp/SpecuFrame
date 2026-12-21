"""Append-only JSONL records for sessions and Helper transport."""

from __future__ import annotations

import fcntl
import json
import os
from pathlib import Path


def append_jsonl(path: Path, record: dict) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    line = (json.dumps(record, ensure_ascii=False, allow_nan=False, separators=(",", ":")) + "\n").encode("utf-8")
    with path.open("a+b") as stream:
        fcntl.flock(stream, fcntl.LOCK_EX)
        stream.seek(0, os.SEEK_END)
        if stream.tell():
            stream.seek(-1, os.SEEK_END)
            if stream.read(1) != b"\n":
                raise ValueError(f"Incomplete trailing record in {path}")
        stream.write(line)
        stream.flush()
        os.fsync(stream.fileno())


def normalize_planning_advice(value):
    """Use prose; tolerate legacy list output without another model request."""
    if isinstance(value, str):
        return value
    if isinstance(value, list) and all(isinstance(item, str) for item in value):
        return "\n".join(value)
    raise ValueError("planning_advice must be a string")
