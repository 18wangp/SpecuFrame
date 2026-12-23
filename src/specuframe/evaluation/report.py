"""Generate new and legacy batch reports without any phone or provider dependency."""

import csv
import json
from pathlib import Path

from .metrics import measure, summarize
from .runner import read_index
from .judge import FIELDS, assess, read_reviews


def write_csv(path, fields, rows):
    with path.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        for row in rows:
            cells = {}
            for key in fields:
                value = row.get(key)
                if isinstance(value, dict):
                    value = json.dumps(value, ensure_ascii=False)
                if isinstance(value, str) and value.lstrip().startswith(("=", "+", "-", "@")):
                    value = "'" + value
                cells[key] = value
            writer.writerow(cells)


def build(root, reviews=None, pdf=False):
    root = Path(root).expanduser().resolve()
    entries = {r["session"]: r for r in read_index(root)}
    if not entries:
        raise ValueError("No evaluation attempts in index.jsonl")
    manifest = root / "manifest.json"
    meta = json.loads(manifest.read_text()) if manifest.exists() else {}
    grades = read_reviews(reviews)
    if grades.keys() - entries.keys():
        raise ValueError("Review belongs to another batch")
    runs = []
    for key, entry in entries.items():
        row = measure(root, entry)
        row["review"], row["grade_sources"] = assess(row, grades.get(key, {}))
        runs.append(row)
    finished = [r for r in runs if r["status"] in ("completed", "step_limit", "handoff")]
    summary = dict(all_attempts=summarize(runs), finished=summarize(finished), metadata=meta)
    folder = root / "evaluation"
    folder.mkdir(mode=0o700, exist_ok=True)
    for name, data in [("summary", summary), ("attempts", runs)]:
        (folder / f"{name}.json").write_text(
            json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8"
        )
    template = folder / "reviews-template.csv"
    if not reviews or Path(reviews).resolve() != template:
        write_csv(template, FIELDS, runs)
    write_csv(
        folder / "steps.csv",
        [
            "session",
            "task",
            "step",
            "tool",
            "action",
            "sent",
            "state",
            "error",
            "lane",
            "request",
            "rank",
            "source",
            "decision_ms",
            "policy_ms",
            "age_ms",
            "input",
            "reference",
            "hint",
            "help",
        ],
        (dict(d, session=r["session"], task=r["task"]) for r in runs for d in r["details"]),
    )
    if pdf:
        from .pdf import render

        render(root, summary, runs, folder / "trajectory.pdf")
    return summary
