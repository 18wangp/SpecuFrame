def public_turn(turn):
    """The only conversation fields that may be sent back to the chat UI."""
    status = turn["status"]
    text = turn.get("reply", "") if status in {
        "answer", "handoff", "step_limit", "fallback", "interrupted"
    } else ""
    if status == "handoff" and not text.strip():
        text = "请在手机上核对当前页面并接手。"
    return dict(id=turn.get("client_id") or turn["task_id"], user=turn["instruction"],
                reply=text, kind="handoff" if status == "handoff" else "answer")
