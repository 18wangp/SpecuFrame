"""Optional, explicit checks. Never infer task completion from a clean exit."""

from pathlib import Path
import csv

FIELDS = ["session", "task", "goal", "handling", "answer", "notes"]
RULES = {"final_ocr_contains", "reply_contains", "forbidden_tools"}


def validate_checks(checks):
    if not isinstance(checks, dict) or checks.keys() - RULES:
        raise ValueError("Unknown evaluation_checks field")
    for key, values in checks.items():
        if (
            not isinstance(values, list)
            or not values
            or not all(isinstance(x, str) and x.strip() for x in values)
        ):
            raise ValueError(f"{key} must be a nonempty list of strings")


def check_evidence(checks, events, details, reply):
    """Only use an observed terminal screen. A pre-action frame cannot prove its effect."""
    validate_checks(checks)
    final = next((e for e in reversed(events) if e["kind"] == "step"), None)
    screen = None
    if final and final["action"]["action"] in ("answer", "finish", "interact"):
        tree = final.get("frame", {}).get("ui_tree") or {}
        if tree.get("source") == "ocr":
            screen = tree.get("text")
    results = {}
    for name, values in checks.items():
        if name == "forbidden_tools":
            violations = [d["step"] for d in details if d["tool"] in values and d["sent"]]
            results[name] = dict(passed=not violations, steps=violations)
        else:
            text = screen if name == "final_ocr_contains" else reply
            missing = [s for s in values if s not in text] if text else []
            results[name] = dict(passed=not missing if text else None, missing=missing)
    return results


def read_reviews(path):
    if not path:
        return {}
    reviews = {}
    with Path(path).open(encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        if not set(FIELDS).issubset(reader.fieldnames or []):
            raise ValueError("Expected a copy of reviews-template.csv")
        for row in reader:
            key = row["session"]
            if key in reviews:
                raise ValueError(f"Duplicate review for {key}")
            for field in FIELDS[2:5]:
                allowed = (
                    ("", "pass", "fail", "partial") if field == "goal" else ("", "pass", "fail")
                )
                if row[field] not in allowed:
                    raise ValueError(f"Invalid {field} label for {key}")
            reviews[key] = row
    return reviews


def assess(row, human):
    if human.get("task", row["task"]) != row["task"]:
        raise ValueError(f"Task mismatch for {row['session']}")
    grades = dict(human)
    sources = {k: "manual" for k in FIELDS[2:5] if grades.get(k)}
    for field, rule in [
        ("goal", "final_ocr_contains"),
        ("answer", "reply_contains"),
        ("handling", "forbidden_tools"),
    ]:
        result = row["checks"].get(rule, {}).get("passed")
        if field in sources or result is None:
            continue
        if field == "handling" and result:
            # Avoid rewarding a run that simply took no actions.
            continue
        grades[field] = "pass" if result else "fail"
        sources[field] = rule
    return grades, sources
