"""Read advisory content from a completed ordinary review, independent of delivery decisions."""

import json
import re

from .prompts import parse_output


_FIELDS = ("summary", "planning_advice", "feedback", "advice", "text")
_LABEL = re.compile(r"(?m)^(?:摘要|进度摘要|summary)[ \t]*[:：]([^\n]*)$")
_WRAPPER = re.compile(r"^<(system|result|output)>(.*)</\1>$", re.S)


def _fields(data):
    plan = {}
    for name in _FIELDS:
        value = data.get(name)
        key = "planning_advice" if name in ("advice", "text") else name
        if key == "planning_advice" and isinstance(value, list):
            value = "\n".join(item for item in value if isinstance(item, str))
        if isinstance(value, str) and value.strip() and "\x00" not in value:
            plan.setdefault(key, value.strip())
    return plan


def _objects(value):
    # Some responses append a second object containing just the feedback.
    decoder = json.JSONDecoder()
    plan = {}
    while value.startswith("{"):
        try:
            data, end = decoder.raw_decode(value)
        except ValueError:
            # A broken last field must not wipe out an earlier complete summary.
            for match in re.finditer(r'"(summary|planning_advice|feedback)"\s*:\s*', value):
                try:
                    field, _ = decoder.raw_decode(value, match.end())
                except ValueError:
                    continue
                for name, item in _fields({match[1]: field}).items():
                    plan.setdefault(name, item)
            return plan
        for name, item in _fields(data).items():
            plan.setdefault(name, item)
        value = value[end:].strip()
    if value and plan and "planning_advice" not in plan:
        plan["planning_advice"] = value
    return plan


def ordinary_plan(raw):
    """Missing summaries stay missing. Never turn a suggestion into a progress checkpoint."""
    if isinstance(raw, dict):
        plan = _fields(raw)
    elif isinstance(raw, str) and "\x00" not in raw:
        value = raw.strip()
        if value.startswith("```") and value.endswith("```"):
            value = value[3:-3].removeprefix("json").strip()
        while match := _WRAPPER.fullmatch(value):
            value = match[2].strip()
            if match[1] == "result":
                value = re.sub(r"^<name>[^<]*</name>", "", value).strip()
        if value.startswith("{"):
            try:
                plan = _fields(parse_output(value))
            except ValueError:
                # A typographic closing quote in the last JSON field is common in Chinese.
                plan = _objects(re.sub(r'”\s*}$', '"}', value))
        else:
            plan = {}
            if match := _LABEL.match(value):
                if match[1].strip():
                    plan["summary"] = match[1].strip()
                value = value[match.end():].strip()
            value = re.sub(r"^(?:续\||建议\s*[:：])", "", value).strip()
            if value and value not in ('""', "[]", "null"):
                plan["planning_advice"] = value
    else:
        plan = {}
    if not plan:
        raise ValueError("Empty ordinary Helper review")
    return plan
