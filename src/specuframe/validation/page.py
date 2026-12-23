"""Page-change exceptions for current-step predictions."""

from dataclasses import dataclass

from ..candidates import Action, Check, Observation
from .matching import _same_attempt


NON_DEVICE = frozenset({"answer", "interact", "wait"})
_THIRD_ATTEMPT = frozenset({"swipe", "type", "system_button"})


def rejected_reference(check: Check, reason: str | None) -> Observation | None:
    """Keep the first rejection while overlapping requests still see older frames."""
    if (reason != "validation_failed" or check.request.step is not check.current
            or check.latest is None):
        return None
    kind = check.action["action"]
    if kind not in NON_DEVICE and kind not in _THIRD_ATTEMPT:
        return None
    size = getattr(check.latest.data, "size", None)
    if size is None or size != getattr(check.request.observation.data, "size", None):
        return None
    if check.retry_after is not None and check.retry_after.data.size == size:
        return check.retry_after
    return check.latest


def _matches(first: Action, current: Action) -> bool:
    if first["action"] != current["action"]:
        return False
    if current["action"] in NON_DEVICE:
        return True
    if current["action"] == "type":
        return first["text"] == current["text"]
    return _same_attempt(first, current)


@dataclass(frozen=True)
class RetryRun:
    """Consecutive visual rejections. Compare with both ends to prevent drift."""

    first: Action
    last: Action
    count: int

    def matches(self, action):
        return _matches(self.first, action) and _matches(self.last, action)

    @classmethod
    def advance(cls, prior, action):
        if prior is not None and prior.matches(action):
            return cls(prior.first, action, prior.count + 1)
        return cls(action, action, 1)


class PageRetries:
    """Consecutive visual rejections in one step, shared across replicas."""

    def __init__(self):
        self.clear()

    def clear(self):
        self.run = self.reference = None

    @property
    def count(self):
        return self.run.count if self.run else 0

    def reference_for(self, action: Action) -> Observation | None:
        if self.run is None or not self.run.matches(action):
            return None
        if self.count >= 2 or action["action"] in NON_DEVICE:
            return self.reference
        return None

    def record(self, check: Check | None, reason: str | None):
        ref = rejected_reference(check, reason) if check is not None else None
        if ref is None:
            self.clear()
            return
        if self.reference is not None and self.reference.data.size != ref.data.size:
            self.clear()
        self.run = RetryRun.advance(self.run, check.action)
        if self.run.count == 1:
            self.reference = ref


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
        if ref is None or obs.data.size != ref.data.size:
            return None
        # A re-read can get a new sequence number after a video fallback.
        pts = obs.data.metrics.get("frame_pts_us")
        prior = ref.data.metrics.get("frame_pts_us")
        if obs.frame_id > ref.frame_id and (pts is None or prior is None or pts > prior):
            return "fresh_retry"
        return "third_action_retry" if check.visual_rejections >= 2 else None
    if kind in ("swipe", "Back"):
        previous = _tool(check.previous_action or {})
        if previous in NON_DEVICE:
            return "after_non_device"
        if previous == kind:
            return "repeated_action"
    if check.action["action"] in _THIRD_ATTEMPT and check.retry_after is not None:
        if check.retry_after.data.size == check.request.observation.data.size:
            return "third_action_retry"
    return None
