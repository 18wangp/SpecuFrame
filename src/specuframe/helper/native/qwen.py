"""DashScope Messages formatting for the Qwen Flash planner's JSON turns."""

import json

from ..prompts import validate_output


def review_format(*, advice_required, async_web=False):
    required = ["summary", "planning_advice"] if advice_required else ["summary"]
    fmt = {
        "type": "json_schema",
        "schema": {
            "type": "object",
            "properties": {
                name: {"type": "string"}
                for name in ("summary", "planning_advice", "feedback")
            },
            "required": required,
            "additionalProperties": False,
        },
    }
    if async_web:
        from .web import TOOLS
        fmt["schema"]["properties"].update({t["name"]: t["input_schema"] for t in TOOLS})
    return fmt


def unwrap_review(text, *, advice_required):
    """Strip only observed wrappers. Leave invalid output to the normal retry path."""
    value = text.strip()
    fenced = value.endswith("```")
    if fenced:
        value = value[:-3].rstrip()
        value = value.removeprefix("```json").removeprefix("```").lstrip()
    if value.startswith("[") and (value.endswith("]") or fenced):
        # One observed response had a complete object and a trailing code
        # fence but no matching closing bracket. Never repair the object.
        value = value[1:].strip().removesuffix("]").rstrip()
    if value == text.strip():
        return text
    try:
        obj = json.loads(value)
        if not isinstance(obj, dict) or not all(
            isinstance(v, str) for v in obj.values()
        ):
            return text
        validate_output(obj)
        if advice_required and not obj.get("planning_advice", "").strip():
            return text
    except ValueError:
        return text
    return value
