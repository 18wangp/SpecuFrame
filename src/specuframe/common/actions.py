"""Mobile-Agent-v3.5 tool vocabulary, with validated normalized coordinates."""

import copy
import math
import re

from .tool_schema import HANDOFF_REASONS, to_device_call

HANDOFF_ACTIONS = frozenset({"interact", "call_user", "calluser"})
END_ACTIONS = HANDOFF_ACTIONS | {"finish", "terminate", "answer"}
SUPPORTED_ACTIONS = END_ACTIONS | {"click", "long_press", "swipe", "scroll", "type", "system_button", "wait", "open", "tap_node", "scroll_node"}


def validate_tool_call(call: dict, *, directional_swipe=None, short_interact=None) -> dict:
    """Stored actions may use either handoff format. Live parsing selects exactly one."""
    call = to_device_call(call, directional_swipe=directional_swipe, short_interact=short_interact)
    if not isinstance(call, dict) or call.get("name") != "mobile_use":
        raise ValueError("tool name must be mobile_use")
    args = call.get("arguments")
    if not isinstance(args, dict) or not isinstance(args.get("action"), str) or args["action"] not in SUPPORTED_ACTIONS:
        raise ValueError("Unsupported or missing arguments.action")
    action = args["action"]
    if action in HANDOFF_ACTIONS and (short_interact or "reason" in args):
        if (short_interact is False or action != "interact"
                or set(args) != {"action", "reason"} or args["reason"] not in HANDOFF_REASONS):
            raise ValueError("Invalid interact reason or fields")
    if action == "finish" and set(args) != {"action"}:
        raise ValueError("finish takes no arguments")
    if action in {"tap_node", "scroll_node"}:
        if not isinstance(args.get("screen"), str) or not re.fullmatch(r"s\d+", args["screen"]):
            raise ValueError("Node action requires a current UI-tree screen ID")
        if type(args.get("id")) is not int or args["id"] < 1:
            raise ValueError("Node ID must be a positive integer")
        if "long" in args and type(args["long"]) is not bool:
            raise ValueError("long must be a boolean")
        if action == "scroll_node" and args.get("direction") not in {"up", "down", "left", "right"}:
            raise ValueError("Invalid list direction")
    coordinates = ("coordinate", "coordinate2") if action in {"swipe", "scroll"} else (
        ("coordinate",) if action in {"click", "long_press"} else ())
    for key in coordinates:
        point = args.get(key)
        if not isinstance(point, list) or len(point) != 2 or any(
            isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v) or not 0 <= v <= 1000 for v in point
        ):
            raise ValueError(f"{key} must contain two finite coordinates in [0, 1000]")
    if action == "swipe" and directional_swipe is False and args["coordinate"] == args["coordinate2"]:
        raise ValueError("Swipe start and end points must be different")
    if action in {"open", "type"} and not isinstance(args.get("text"), str):
        raise ValueError(f"{action} requires text")
    if action == "open" and not args["text"].strip():
        raise ValueError(f"{action} requires nonempty text")
    if "text" in args and not isinstance(args["text"], str):
        raise ValueError("text must be a string")
    if action == "system_button" and args.get("button") not in {"Back", "Home", "Menu"}:
        raise ValueError("button must be Back, Home or Menu (recent apps)")
    if "time" in args:
        seconds = args["time"]
        if isinstance(seconds, bool) or not isinstance(seconds, (int, float)) or not math.isfinite(seconds) or seconds < 0:
            raise ValueError("time must be a finite nonnegative number of seconds")
    if action == "terminate" and "status" in args and not isinstance(args["status"], str):
        raise ValueError("terminate status, when supplied, must be a string")
    return call


def pixel_arguments(call: dict, width: int, height: int) -> dict:
    validate_tool_call(call)
    if width <= 0 or height <= 0:
        raise ValueError("Invalid original screenshot dimensions")
    args = copy.deepcopy(call["arguments"])
    for key in ("coordinate", "coordinate2"):
        if key in args:
            x, y = args[key]
            args[key] = [min(width-1, max(0, int(x*width/1000))), min(height-1, max(0, int(y*height/1000)))]
    return args
