"""Validate the entire experiment before touching a device."""

from dataclasses import asdict, dataclass, fields
from hashlib import sha256
import json
from math import isfinite
from pathlib import Path
import tomllib

from .judge import validate_checks


def load_tasks(path, selected=()):
    raw = Path(path).read_text(encoding="utf-8-sig")
    rows = (
        json.loads(raw)
        if raw.lstrip().startswith("[")
        else [json.loads(line) for line in raw.splitlines() if line.strip()]
    )
    items = {}
    for row in rows:
        if not isinstance(row, dict) or not all(
            isinstance(row.get(k), str) and row[k].strip() for k in ("task_id", "task_name")
        ):
            raise ValueError("Each task needs a nonempty task_id and task_name")
        key = row["task_id"]
        if key in items:
            raise ValueError(f"Duplicate task_id: {key}")
        for field in ("package", "app_name", "app_name_CHN"):
            if field in row and not isinstance(row[field], str):
                raise ValueError(f"Expected string {field} in {key}")
        extras = row.get("allowed_packages", [])
        if not isinstance(extras, list) or not all(isinstance(p, str) and p for p in extras):
            raise ValueError(f"Invalid allowed_packages in {key}")
        validate_checks(row.get("evaluation_checks", {}))
        items[key] = row
    if not items or len(set(selected)) != len(selected) or set(selected) - items.keys():
        raise ValueError("Empty dataset, duplicate selection or unknown task ID")
    return [items[k] for k in selected] if selected else list(items.values())


@dataclass(frozen=True)
class Plan:
    repeats: int = 1
    retries: int = 0
    timeout_s: float = 160
    reset: str = "none"
    home_package: str = "com.miui.home"
    guard: bool = True
    restrict_apps: bool = False
    dialogs: str = "agent"
    block_sensitive: bool = True
    allowed_tools: tuple = ("open", "click", "swipe", "type", "system_button")
    system_buttons: tuple = ("Back",)
    swipe_start_limit: int = 960
    candidates: bool = True
    save_frames: bool = True

    def __post_init__(self):
        for f in fields(self):
            value = getattr(self, f.name)
            if isinstance(f.default, tuple):
                if not isinstance(value, (list, tuple)) or not all(
                    isinstance(s, str) for s in value
                ):
                    raise ValueError(f"Expected string array for {f.name}")
                object.__setattr__(self, f.name, tuple(value))
            elif f.name == "timeout_s":
                if type(value) not in (float, int) or not isfinite(value) or value < 0:
                    raise ValueError("Invalid timeout_s")
            elif type(value) is not type(f.default):
                raise ValueError(f"Invalid type for {f.name}")
        if self.repeats < 1 or self.retries < 0 or not 1 <= self.swipe_start_limit <= 1001:
            raise ValueError("Invalid repeat, retry count or swipe limit")
        if self.reset not in ("none", "home", "recents") or self.dialogs not in (
            "dismiss",
            "stop",
            "agent",
        ):
            raise ValueError("Invalid reset or dialogs policy")
        if not self.home_package.strip():
            raise ValueError("Missing home package")

    @property
    def check_foreground(self):
        return self.guard and (self.restrict_apps or self.dialogs != "agent")

    @classmethod
    def load(cls, path):
        options = tomllib.loads(Path(path).read_text(encoding="utf-8")) if path else {}
        options.pop("pause_media", None)  # Old profiles no longer send media keys.
        return cls(**options)


def manifest(tasks, cfg, plan, simulate):
    # Record a fingerprint rather than credentials, local paths or endpoint URLs.
    settings = asdict(cfg)
    settings.pop("output")
    payload = [tasks, settings, asdict(plan), simulate]
    fingerprint = sha256(json.dumps(payload, sort_keys=True, default=str).encode()).hexdigest()
    return dict(
        version=1,
        fingerprint=fingerprint,
        plan=asdict(plan),
        task_ids=[t["task_id"] for t in tasks],
        simulate=simulate,
        execution=cfg.executor.execution,
        model=cfg.executor.model,
        instances=cfg.executor.instances,
        interval_ms=cfg.executor.request_interval_ms,
        max_steps=cfg.executor.max_steps,
        helper=cfg.helper.enabled,
        review_interval=cfg.helper.review_interval_steps,
        parallel_reviews=cfg.helper.max_parallel_reviews,
    )
