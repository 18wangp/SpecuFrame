"""Terminal review observations and text-only decisions."""


def refresh_observation(candidate, refresh):
    """Replace only the current review frame, keeping the executor record immutable."""
    shot, tree, elapsed = refresh(candidate["step"], review=True)
    candidate.update(screenshot=shot, ui_tree=tree, observation_refreshed=True,
                     refresh_ms=round(elapsed, 2))
    return dict(observation_refreshed=True, refresh_ms=candidate["refresh_ms"],
                review_screenshot=shot)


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
