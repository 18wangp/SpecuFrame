"""Terminal review observations and text-only decisions."""


def decision(result, *, short_interact=False):
    if not isinstance(result, dict):
        raise ValueError("Expected a verification object")
    if (
        not short_interact
        and result.get("decision") == "accept"
        and set(result) <= {"decision", "text"}
        and isinstance(result.get("text", ""), str)
    ):
        # An optional rationale is never a replacement for the executor's answer.
        return {"decision": "accept"}
    allowed = ("revise", "continue", "handoff") if short_interact else ("revise", "continue")
    if (
        result.get("decision") not in allowed
        or set(result) != {"decision", "text"}
        or not isinstance(result["text"], str)
        or not result["text"].strip()
        or len(result["text"]) > 600
    ):
        raise ValueError("Invalid completion decision")
    return dict(decision=result["decision"], text=result["text"].strip())
