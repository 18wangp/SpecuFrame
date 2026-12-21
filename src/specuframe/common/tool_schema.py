"""Compact model-facing tools, adapted to the existing device action protocol."""

import json

NUMBER = {"type": "number", "minimum": 0, "maximum": 1000}
POINT = {"type": "array", "items": NUMBER, "minItems": 2, "maxItems": 2}
SECONDS = {"type": "number", "minimum": 0}
TEXT = {"type": "string"}


def _tool(name, description, properties, required=()):
    return {"type": "function", "function": {
        "name": name, "description": description, "parameters": {
            "type": "object", "properties": properties,
            "required": list(required), "additionalProperties": False}}}


TOOLS = [
    _tool("open", "Launch an installed app by name or package ID.", {"app": TEXT}, ("app",)),
    _tool("click", "Tap a visible target at normalized coordinates (0..1000).",
          {"point": POINT}, ("point",)),
    _tool("long_press", "Long-press a target. Omit seconds to use the default duration.",
          {"point": POINT, "seconds": SECONDS}, ("point",)),
    _tool("swipe", "Swipe from start [x1,y1] to end [x2,y2], normalized to 0..1000.",
          {"start": POINT, "end": POINT}, ("start", "end")),
    _tool("type", "Replace the focused input field's entire contents with text. Focus it first.",
          {"text": TEXT}, ("text",)),
    _tool("key", "Go back, go to the home screen, or open recent apps.",
          {"key": {"type": "string", "enum": ["back", "home", "recents"]}}, ("key",)),
    _tool("wait", "Wait for loading. Default: 0.8 seconds.", {"seconds": SECONDS}),
    _tool("interact", "Request necessary human assistance and stop.", {"text": TEXT}, ("text",)),
    _tool("answer", "Finish the task with a brief result, requested information, or explanation of why it cannot be completed.",
          {"text": TEXT}, ("text",)),
]
NODE_TOOLS = [
    _tool("tap", "Tap the cached position of a UI-tree node from the latest observation. Set long=true to long-press. A dispatched click does not confirm its effect; check the next observation.",
          {"screen": TEXT, "id": {"type": "integer", "minimum": 1}, "long": {"type": "boolean"}}, ("screen", "id")),
    _tool("scroll", "Scroll the specified UI-tree list to reveal content in direction. Choose the intended inner list, not an unrelated outer container.",
          {"screen": TEXT, "id": {"type": "integer", "minimum": 1},
           "direction": {"type": "string", "enum": ["up", "down", "left", "right"]}}, ("screen", "id", "direction")),
]


_DIRECTIONS = {"up": (0, -1), "down": (0, 1), "left": (-1, 0), "right": (1, 0)}
_DIRECTIONAL_SWIPE = _tool(
    "swipe", "Drag a finger from point in direction by distance (normalized 0..1000). The end stops at the screen edge.",
    {"point": POINT, "direction": {"type": "string", "enum": list(_DIRECTIONS)},
     "distance": {"type": "number", "minimum": 1, "maximum": 1000}},
    ("point", "direction", "distance"))


HANDOFF_REASONS = ("takeover", "verification", "permission", "choice", "input")
SHORT_INTERACT = _tool("interact", "Request an action or information only the user can provide.",
                       {"reason": {"type": "string", "enum": list(HANDOFF_REASONS)}}, ("reason",))
REVIEWED_INTERACT = _tool("interact", "Request necessary human assistance. Describe what the user must do and why.", {"text": TEXT}, ("text",))
DELEGATED_ANSWER = _tool("answer", "Finish the task with a one-sentence result or explanation.",
                         {"text": TEXT}, ("text",))
FINISH = _tool("finish", "End execution when done or blocked. Set report=true.",
               {"report": {"type": "boolean", "enum": [True]}}, ("report",))


# The general profile describes each action once, alongside its parameters.
_GENERAL_DESCRIPTIONS = {
    "wait": "Wait for the specified number of seconds (default 0.8), then observe the updated screen and continue.",
    "interact": SHORT_INTERACT["function"]["description"],
    "finish": "End execution when done or blocked. Set report=true.",
    "answer": "End execution and report the result to the user.",
    "tap": "Tap a UI-tree node with its screen (s followed by digits) and id. For OCR use click(point). Set long=true for a long press.",
}


def get_tools(ui_tree=False, *, directional_swipe=False, delegate=False, prompt_profile="classic",
              short_interact=False, completion_tool="finish", strict_coordinate_tools=False):
    # Keep legacy node-scroll schemas for parsing/replay, but do not offer
    # node scrolling to the executor. Scrolling uses coordinate swipe.
    tools = TOOLS
    if delegate:
        delegated = {
            "interact": SHORT_INTERACT if short_interact else REVIEWED_INTERACT,
            "answer": {"finish": FINISH, "answer": DELEGATED_ANSWER}[completion_tool],
        }
        tools = [delegated.get(t["function"]["name"], t) for t in tools]
    if directional_swipe:
        tools = [_DIRECTIONAL_SWIPE if t["function"]["name"] == "swipe" else t for t in tools]
    if ui_tree:
        tools = tools + [t for t in NODE_TOOLS if t["function"]["name"] == "tap"]
    if prompt_profile == "general":
        descriptions = _GENERAL_DESCRIPTIONS
        if delegate and completion_tool == "answer":
            descriptions = dict(descriptions, answer=DELEGATED_ANSWER["function"]["description"])
        tools = [
            dict(t, function=dict(t["function"], description=description))
            if (description := descriptions.get(t["function"]["name"])) else t
            for t in tools
        ]
    if strict_coordinate_tools:
        # Tool definitions are shared across requests. Keep non-strict clients unchanged.
        tools = [
            dict(t, function=dict(t["function"], strict=True))
            if t["function"]["name"] in {"click", "swipe", "long_press"} else t
            for t in tools
        ]
    return tools


def format_reminder(name, tools):
    """Describe only a currently advertised tool. Never echo invalid model arguments."""
    if not isinstance(name, str):
        name = None
    available = {t["function"]["name"]: t["function"] for t in tools}
    if name in ("finish", "terminate", "answer") and name not in available:
        name = "answer" if "answer" in available else "finish"
    fn = available.get(name)
    if not fn:
        return "请使用可用工具，并按工具定义提供 JSON 参数。"
    spec = fn["parameters"]
    fields = spec["properties"]
    if name == "swipe" and "start" in fields:
        return "如果使用 swipe，请同时提供起点 start=[x1,y1] 和终点 end=[x2,y2]，坐标范围为 0–1000，起终点不能相同。"
    if name == "swipe":
        return "如果使用 swipe，请提供 point=[x,y]、direction（up/down/left/right）和 distance（1–1000）。"
    if name in ("click", "long_press"):
        return f"如果使用 {name}，请提供 point=[x,y]，坐标范围为 0–1000。"
    if name == "wait":
        return "如果使用 wait，seconds 为非负数，也可省略。"
    if name == "finish":
        return "如果使用 finish，请提供 report=true。"
    if name == "answer":
        return "如果使用 answer，请提供非空字符串 text。"
    if name == "open":
        return "如果使用 open，请提供非空的应用名或包名 app。"
    args = []
    for key in spec["required"]:
        field = fields[key]
        kind = "/".join(field["enum"]) if "enum" in field else field["type"]
        args.append(f"{key}（{kind}）")
    return f"如果使用 {name}，请提供{'、'.join(args)}。"


SCHEMAS = {t["function"]["name"]: t["function"]["parameters"] for t in TOOLS + NODE_TOOLS + [FINISH]}
# Parse historical calls without advertising this tool to the model.
SCHEMAS["terminate"] = _tool("terminate", "Legacy task termination.", {})["function"]["parameters"]
BUTTONS = {"back": "Back", "home": "Home", "recents": "Menu"}


def _point(value):
    # Some native parsers return array parameters as comma-separated strings.
    # Parse only complete JSON numbers/lists; downstream validation enforces
    # exactly two finite numbers in 0..1000. Never guess or clamp coordinates.
    if isinstance(value, str):
        text = value.strip()
        value = json.loads(text if text.startswith('[') else '[' + text + ']')
    if isinstance(value, list):
        value = [json.loads(item.strip()) if isinstance(item, str) else item for item in value]
    return value


def _swipe_points(args):
    if set(args) != {"point", "direction", "distance"}:
        raise ValueError("swipe requires point=[x,y], direction and distance")
    point = _point(args["point"])
    if not isinstance(point, list) or len(point) != 2 or any(
        type(v) not in (int, float) or not 0 <= v <= 1000 for v in point
    ):
        raise ValueError("swipe point must be [x,y] in 0..1000")
    direction, distance = args["direction"], args["distance"]
    if not isinstance(direction, str) or direction not in _DIRECTIONS:
        raise ValueError("swipe direction must be up, down, left or right")
    if type(distance) not in (int, float) or not 1 <= distance <= 1000:
        raise ValueError("swipe distance must be a number in 1..1000")
    end = [max(0, min(1000, v + sign * distance)) for v, sign in zip(point, _DIRECTIONS[direction])]
    if max(abs(a - b) for a, b in zip(point, end)) < 1:
        raise ValueError("swipe starts too close to the edge to move in that direction")
    return [point, end]


def directional_arguments(start, end):
    dx, dy = end[0] - start[0], end[1] - start[1]
    if bool(dx) == bool(dy):
        raise ValueError("Directional swipe requires movement on exactly one axis")
    direction = ("right" if dx > 0 else "left") if dx else ("down" if dy > 0 else "up")
    return {"point": start, "direction": direction, "distance": abs(dx or dy)}


def to_device_call(call, *, directional_swipe=None, short_interact=None):
    """Legacy stored calls remain readable; compact calls must match their schema."""
    if not isinstance(call, dict):
        return call
    name, args = call.get("name"), call.get("arguments")
    if name == "interact" and (short_interact or (short_interact is None and isinstance(args, dict) and "reason" in args)):
        if not isinstance(args, dict) or set(args) != {"reason"} or args["reason"] not in HANDOFF_REASONS:
            raise ValueError("Use interact with one reason from the available choices")
        return {"name": "mobile_use", "arguments": {"action": "interact", "reason": args["reason"]}}
    if name == "mobile_use":
        if directional_swipe and isinstance(args, dict) and args.get("action") in ("swipe", "scroll"):
            raise ValueError("Use the swipe tool with point, direction and distance")
        return call
    if not isinstance(name, str) or name not in SCHEMAS or not isinstance(args, dict):
        raise ValueError("Unsupported tool or invalid arguments")
    # A node ID and screen uniquely identify a node tap, never a pixel click.
    # Reject mixed node/coordinate arguments rather than guessing the target.
    if name == "click" and set(args) == {"screen", "id"}:
        name = "tap"
    if name in {"tap", "scroll"} and isinstance(args.get("id"), str):
        args = dict(args, id=json.loads(args["id"].strip()))
    # Accept old saved native calls, but never mix old and new coordinate fields.
    if name in {"click", "long_press"} and {"x", "y"} <= set(args):
        allowed = {"x", "y", "seconds"} if name == "long_press" else {"x", "y"}
        if set(args) <= allowed:
            args = {"point": [args["x"], args["y"]],
                    **({"seconds": args["seconds"]} if "seconds" in args else {})}
    elif name == "swipe" and (directional_swipe or (directional_swipe is None and "direction" in args)):
        # Archived calls can use either schema. Live predictions use the advertised one.
        start, end = _swipe_points(args)
        args = {"start": start, "end": end}
    elif name == "swipe" and set(args) == {"x1", "y1", "x2", "y2"}:
        args = {"start": [args["x1"], args["y1"]], "end": [args["x2"], args["y2"]]}
    elif name == "swipe" and set(args) == {"points"}:
        args = _legacy_swipe(args["points"])
    if name == "finish":
        if args and (set(args) != {"report"} or args["report"] is not True):
            raise ValueError("Use finish with report=true")
        return {"name": "mobile_use", "arguments": {"action": "finish"}}
    schema = SCHEMAS[name]
    if set(args) - set(schema["properties"]) or not set(schema["required"]) <= set(args):
        raise ValueError(f"Invalid fields for {name}")
    out = {"action": name}
    if name in {"tap", "scroll"}:
        out = dict(args, action="tap_node" if name == "tap" else "scroll_node")
    elif name in {"click", "long_press"}:
        out["coordinate"] = _point(args["point"])
    elif name == "swipe":
        out.update(coordinate=_point(args["start"]), coordinate2=_point(args["end"]))
    elif name == "key":
        if not isinstance(args["key"], str) or args["key"] not in BUTTONS:
            raise ValueError("key must be back, home or recents")
        out.update(action="system_button", button=BUTTONS[args["key"]])
    elif name == "open":
        out["text"] = args["app"]
    elif "text" in args:
        out["text"] = args["text"]
    if "seconds" in args:
        out["time"] = args["seconds"]
    return {"name": "mobile_use", "arguments": out}


def _legacy_swipe(points):
    """Read old saved calls, without guessing a missing endpoint."""
    if isinstance(points, str):
        points = json.loads(points)
    if (isinstance(points, list) and len(points) == 1
            and isinstance(points[0], list) and len(points[0]) == 2
            and all(isinstance(p, list) and len(p) == 2 for p in points[0])):
        points = points[0]
    if isinstance(points, list) and len(points) == 4 and all(type(v) in (int, float) for v in points):
        points = [points[:2], points[2:]]
    if (not isinstance(points, list) or len(points) != 2
            or not all(isinstance(p, (list, str)) for p in points)):
        raise ValueError("Use start=[x1,y1] and end=[x2,y2] in 0..1000")
    return {"start": points[0], "end": points[1]}


def to_model_call(call, *, directional_swipe=False):
    """Replay only the action that actually ran, including old saved trajectories."""
    if call["name"] != "mobile_use":
        call = to_device_call(call)
    args = call["arguments"]
    name = {"scroll": "swipe", "call_user": "interact", "calluser": "interact"}.get(args["action"], args["action"])
    out = {}
    if name == "finish":
        out["report"] = True
    elif name in {"tap_node", "scroll_node"}:
        out = {k: v for k, v in args.items() if k != "action"}
        name = "tap" if name == "tap_node" else "scroll"
    elif name in {"click", "long_press"}:
        out["point"] = args["coordinate"]
    elif name == "swipe":
        if directional_swipe:
            out = directional_arguments(args["coordinate"], args["coordinate2"])
        else:
            out = {"start": args["coordinate"], "end": args["coordinate2"]}
    elif name == "system_button":
        name = "key"
        out["key"] = {v: k for k, v in BUTTONS.items()}[args["button"]]
    elif name == "open":
        out["app"] = args["text"]
    elif name == "interact" and "reason" in args:
        out["reason"] = args["reason"]
    elif name in {"type", "interact", "answer"} and "text" in args:
        out["text"] = args["text"]
    if "time" in args and name in {"wait", "long_press"}:
        out["seconds"] = args["time"]
    return {"name": name, "arguments": out}


def history_call_messages(record, *, native=True, directional_swipe=False):
    corrections = [message for correction in record.get('tool_corrections', [])
                   for message in history_call_messages(correction, native=native, directional_swipe=directional_swipe)]
    if record.get("video_recovery"):
        return corrections + [{"role": "user", "content": record["model_tool_result"]}]
    if not native:
        messages = [{"role": "assistant", "content": "<tool_call>\n" +
                    json.dumps(record["tool_call"], ensure_ascii=False) + "\n</tool_call>"}]
        if record.get('observation_required') is False or record.get('terminal_rejected'):
            messages.append({'role':'user', 'content':record['model_tool_result']})
        return corrections + messages
    call = to_model_call(record["tool_call"], directional_swipe=directional_swipe)
    call_id = f"call_step_{record['step_id']}"
    return corrections + [
        {"role": "assistant", "content": "", "tool_calls": [{"id": call_id, "type": "function",
         "function": {"name": call["name"], "arguments": json.dumps(call["arguments"], ensure_ascii=False)}}]},
        # Short tool acknowledgement or correction; the image is not repeated.
        {"role": "tool", "tool_call_id": call_id, "content": record.get("model_tool_result", "")},
    ]
