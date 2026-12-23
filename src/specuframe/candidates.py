"""Read-only admission of current and late actions in a continuous stream."""

from collections.abc import Awaitable, Callable, Mapping
from dataclasses import dataclass, field
from enum import StrEnum
from typing import Any

Action = Mapping[str, Any]
POINT_ACTIONS = frozenset({"click", "long_press"})


class LatePolicy(StrEnum):
    DISCARD = "discard"
    REVALIDATE = "revalidate"


@dataclass(frozen=True)
class Step:
    session_id: str
    instruction_id: int
    step_id: int
    history: tuple
    # Increment when a retry, correction or compaction invalidates the lineage.
    epoch: int = 0


@dataclass(frozen=True)
class Observation:
    frame_id: int
    # Highest action step confirmed reflected by this observation.
    confirmed_step: int
    data: Any = field(repr=False)


@dataclass(frozen=True)
class Request:
    request_id: int
    instance: int
    step: Step
    observation: Observation
    # Streaming adapters pause at an exact terminal tool name until admission.
    on_terminal: Callable[[str], Awaitable[None]] | None = field(
        default=None, repr=False, compare=False
    )
    feedback: str = ""
    repeat_count: int = 0
    omitted_steps: int = 0
    # Fixed at launch. A later receipt cannot make this prediction eligible.
    before_receipt: bool = False


@dataclass(frozen=True)
class Check:
    request: Request
    action: Action
    current: Step
    latest: Observation
    previous_action: Action | None
    # First rejected reference in a run of same-tool predictions for this step.
    retry_after: Observation | None = None
    visual_rejections: int = 0

    @property
    def late(self) -> bool:
        return self.request.step.step_id != self.current.step_id


Validator = Callable[[Check], bool]


def _repeated(action: Action, previous: Action) -> bool:
    if action == previous:
        return True
    if not all(a.get("action") in POINT_ACTIONS for a in (action, previous)):
        return False
    # Coordinates are normalized to [0, 1000]. Require a fresh prediction
    # for two nearby taps, even if the tool payloads have different labels.
    point, prior = action.get("coordinate"), previous.get("coordinate")
    if not all(
        isinstance(p, (tuple, list))
        and len(p) == 2
        and all(type(v) in (int, float) and 0 <= v <= 1000 for v in p)
        for p in (point, prior)
    ):
        return True
    x, y = point
    a, b = prior
    return abs(x - a) <= 40 and abs(y - b) <= 20


def reject_reason(
    check: Check,
    policy: LatePolicy,
    validate: Validator,
    allow_reuse: Validator | None = None,
) -> str | None:
    """Return None only when the candidate may compete for this exact step.

    The normal validator compares the original observation with the live one.
    Reuse additionally requires positive evidence of relevance to the new step.
    Both hooks must be synchronous and free of device mutations.
    """
    origin = check.request.step
    current = check.current
    if check.request.before_receipt:
        return "before_receipt"
    if (origin.session_id, origin.instruction_id, origin.epoch) != (
        current.session_id,
        current.instruction_id,
        current.epoch,
    ):
        return "invalidated"
    if check.late:
        if policy != LatePolicy.REVALIDATE:
            return "discarded"
        if current.step_id - origin.step_id != 1:
            return "wrong_step"
        if check.action.get("action") in ("answer", "interact", "finish"):
            return "stale_terminal"
        if check.previous_action is None or _repeated(check.action, check.previous_action):
            return "repeat"
        if check.latest.frame_id <= check.request.observation.frame_id:
            return "no_new_frame"
    elif origin is not current:
        return "superseded"
    if check.latest.confirmed_step != current.step_id - 1:
        return "unconfirmed"
    if not validate(check):
        return "validation_failed"
    if check.late and (allow_reuse is None or not allow_reuse(check)):
        return "no_reuse_evidence"
    return None
