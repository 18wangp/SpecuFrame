"""Terminal Helper calls. These tools return to the host, never to the web runner."""

from ..ordinary import ordinary_plan
from .web import TOOLS

RESULT_NAMES = frozenset({"help", "continue_execution", "answer", "interact"})


def _tool(name, description, required, **fields):
    props = {k: dict(type="string", description=v) for k, v in fields.items()}
    return dict(
        name=name,
        description=description,
        input_schema=dict(type="object", properties=props, required=required, additionalProperties=False),
    )


def help_tool(advice_required, *, async_web=False):
    tool = _tool(
        "help",
        "提交本轮规划或审阅结果给执行器。",
        ["summary", "planning_advice"] if advice_required else ["summary"],
        summary="一句话概括目标或关键进度。",
        planning_advice="下一步建议和关键约束，通常不超过60字。",
        feedback="新发现的偏差及纠正方向，可省略。",
    )
    if async_web:
        tool["input_schema"]["properties"].update({t["name"]: t["input_schema"] for t in TOOLS})
    return tool


def delivery_tools(*, handoff, short_interact, can_continue, summary):
    tools = [
        _tool(
            "answer",
            "无需继续操作手机，直接向用户答复或更正结果。",
            ["text"],
            text="最终答复，通常在180字内。",
        )
    ]
    if can_continue:
        fields = {"advice": "一句话说明下一步操作。"}
        if summary:
            fields["summary"] = "一句话概括累计进度和未完成项。"
        tools.append(
            _tool(
                "continue_execution",
                "完成用户原指令仍缺少必要的手机操作，退回执行器。",
                list(fields),
                **fields
            )
        )
    if handoff:
        if short_interact:
            tools.append(
                _tool("interact", "请求用户本人介入。", ["text"], text="需要用户做什么或提供什么信息。")
            )
        else:
            tools.append(_tool("interact", "批准发送执行器提出的求助原文。", []))
    return tools


def read_call(assistant, stop, tools):
    """Check the entire response against the actual phase-specific declaration."""
    calls = [b for b in assistant["content"] if b["type"] == "tool_use"]
    if stop != "tool_use" or len(calls) != 1:
        raise ValueError("Expected exactly one complete Helper result tool call")
    call = calls[0]
    name, args = call["name"], call["input"]
    schema = next((t["input_schema"] for t in tools if t["name"] == name), None)
    if not schema or name not in RESULT_NAMES:
        raise ValueError("Helper tool not allowed in this phase")
    if (
        not isinstance(args, dict)
        or not set(args) <= schema["properties"].keys()
        or not set(schema["required"]) <= args.keys()
    ):
        raise ValueError("Unexpected or missing Helper tool fields")
    values = {}
    for key, value in args.items():
        if not isinstance(value, str) or "\x00" in value:
            raise ValueError("Invalid Helper tool value")
        value = value.strip()
        if not value and key not in schema["required"]:
            continue
        if not value or (name != "help" and len(value) > 600):
            raise ValueError("Empty or oversized Helper tool value")
        values[key] = value
    return name, values


def read_plan(assistant, stop):
    blocks = assistant["content"]
    calls = [b for b in blocks if b["type"] == "tool_use"]
    if len(calls) == 1 and calls[0]["name"] == "help" and stop == "tool_use":
        return ordinary_plan(calls[0]["input"])
    if not calls and stop in ("end_turn", "stop_sequence"):
        return ordinary_plan("".join(b["text"] for b in blocks if b["type"] == "text"))
    raise ValueError("Unexpected or incomplete ordinary review")


def read_delivery(assistant, stop, tools, *, handoff):
    name, args = read_call(assistant, stop, tools)
    if name == "continue_execution":
        return dict(decision="continue", text=args["advice"]), args.get("summary")
    if name == "interact":
        if not args:
            return dict(decision="accept"), None
        if args["text"] in {"原文", "求助内容"}:
            raise ValueError("Missing handoff message")
        return dict(decision="handoff", text=args["text"]), None
    return dict(decision="revise" if handoff else "answer", text=args["text"]), None
