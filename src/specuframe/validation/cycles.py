"""Diagnose action cycles and hint on repeated round trips, independently of admission."""

from collections import deque

from ..candidates import POINT_ACTIONS
from ..observation.video_click import planes
from ..observation.video_swipe import CHANGE_THRESHOLD, compare_page
from .matching import _same_attempt


_MAX_PERIOD = 6
_RETURN_PCT = 20
_ROUND_TRIP = "提醒：同一组操作已完成 {rounds} 轮。若已满足用户要求，可用 answer 汇报结果。"


def _matches(a, b):
    return a["action"] == b["action"] == "wait" or _same_attempt(a, b)


def _change(before, after):
    if before.size != after.size or not (
        (before.metrics.get("click_luma") and after.metrics.get("click_luma"))
        or (before.image and after.image)
    ):
        return None
    try:
        return compare_page(*planes(before, after), "cycle").get("body_change_pct")
    except (OSError, ValueError):
        # Missing or damaged evidence must never interrupt execution.
        return None


class CycleTracker:
    def __init__(self):
        self.history = deque(maxlen=2 * _MAX_PERIOD)
        self.clear()

    def clear(self):
        self.history.clear()
        self.last_end = self.period = self.repetitions = 0
        self.alternating = 0
        self.entrance = None

    def _track_return(self):
        self.entrance = None
        if len(self.history) < 3:
            return
        a, entrance = self.history[-2]
        b, away = self.history[-1]
        if _matches(a, b) or not _matches(b, self.history[-3][0]):
            self.alternating = 0
            return
        # ABAB ends a round trip. ABABA is still inside the next trip, even
        # after the bounded history drops its first action.
        self.alternating += 1
        if self.alternating < 2 or a["action"] not in POINT_ACTIONS:
            return
        if b["action"] in POINT_ACTIONS:
            if self.alternating % 2:
                return
        elif b.get("button") != "Back":
            return
        first, second = self.history[-4][1], self.history[-3][1]
        for start, end in ((first, second), (entrance, away)):
            change = _change(start, end)
            if change is None or change < CHANGE_THRESHOLD * 100:
                return
        # A moving video may obscure one side. Require at least one recognizable
        # screen across the two trips, not just the same navigation coordinates.
        for before, after in ((first, entrance), (second, away)):
            change = _change(before, after)
            if change is not None and change < CHANGE_THRESHOLD * 100:
                self.entrance = entrance
                return

    def hint(self, frame):
        # Two requests at the same step can see different sides of the return.
        if self.entrance is not None:
            change = _change(self.entrance, frame)
            if change is not None and change <= _RETURN_PCT:
                # The first pair establishes the pattern. Count only full pairs after it.
                return _ROUND_TRIP.format(rounds=1 + self.alternating // 2)
        return ""

    def record(self, check):
        n = check.current.step_id
        action = check.action
        if action["action"] not in {"click", "long_press", "swipe", "system_button", "open", "wait"}:
            self.clear()
            return None
        frame = (check.latest if check.late else check.request.observation).data
        self.history.append((action, frame))
        self._track_return()
        # Do not count overlapping rotations of the same cycle as more repetitions.
        if n < self.last_end + self.period or action["action"] == "wait":
            return None
        seq = [a for a, _ in self.history]
        for length in range(2, len(seq) // 2 + 1):
            if not all(_matches(seq[i], seq[i-length]) for i in range(-1, -length-1, -1)):
                continue
            actions = seq[-length:]
            if all(_matches(a, action) for a in actions):
                continue
            prior = self.history[-length-1][1]
            change = _change(prior, frame)
            if change is None or change > 8:
                continue
            consecutive = self.period == length and n == self.last_end + length
            self.repetitions = self.repetitions + 1 if consecutive else 2
            self.last_end, self.period = n, length
            return dict(
                period=length, repetitions=self.repetitions,
                first_step=n - length * self.repetitions + 1, body_change_pct=change,
                actions=[a.get("button", a["action"]) for a in actions],
            )
        return None
