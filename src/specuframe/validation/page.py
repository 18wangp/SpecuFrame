"""Page-change exceptions for current-step predictions."""

from ..candidates import Check, Observation


NON_DEVICE = frozenset({"answer", "interact", "wait"})


def rejected_reference(check: Check, reason: str | None) -> Observation | None:
    """Keep the first rejection while overlapping requests still see older frames."""
    if reason != "validation_failed" or check.action["action"] not in NON_DEVICE:
        return None
    size = getattr(check.latest.data, "size", None)
    if size is None or size != getattr(check.request.observation.data, "size", None):
        return None
    if check.retry_after is not None and check.retry_after.data.size == size:
        return check.retry_after
    return check.latest


def _tool(action):
    if action.get("action") == "system_button":
        return action.get("button")
    return action.get("action")


def page_exemption(check: Check) -> str | None:
    if check.request.step is not check.current:
        return None
    kind = _tool(check.action)
    if kind in NON_DEVICE:
        ref = check.retry_after
        obs = check.request.observation
        if ref is None or obs.frame_id <= ref.frame_id or obs.data.size != ref.data.size:
            return None
        # A re-read can get a new sequence number after a video fallback.
        pts = obs.data.metrics.get("frame_pts_us")
        prior = ref.data.metrics.get("frame_pts_us")
        if pts is not None and prior is not None and pts <= prior:
            return None
        return "fresh_retry"
    if kind in ("swipe", "Back"):
        previous = _tool(check.previous_action or {})
        if previous in NON_DEVICE:
            return "after_non_device"
        if previous == kind:
            return "repeated_action"
    return None
