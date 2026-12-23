"""Detect stalled actions and generate feedback without altering history."""

import re

from PIL import ImageChops

from ..observation.video_click import _label, compare, planes
from ..observation.video_swipe import _fraction, compare_page, compare_swipe
from .matching import _GESTURES, _RECOVERABLE, _same_attempt, _similar


def _anchors(frame, top, bottom, *, min_length=2):
    labels = {}
    text = (frame.tree or {}).get("text", "")
    for word, left, y0, right, y1 in re.findall(
        r'V\d+ "(.*?)" box=\[(\d+),(\d+),(\d+),(\d+)\]', text
    ):
        cy = (int(y0) + int(y1)) // 2
        if len(word) >= min_length and top <= cy <= bottom:
            labels[word] = None if word in labels else ((int(left) + int(right)) // 2, cy)
    return {k: p for k, p in labels.items() if p is not None}


def _stable_panel(before, after, old, new, point):
    """A moving background can surround an unchanged row of controls."""
    word = _label(before.tree, *point)
    if not word or word != _label(after.tree, *point):
        return False
    y = point[1]
    top, bottom = max(45, y - 120), min(955, y + 120)
    w, h = old.size
    band = (0, round(top * h / 1000), w, round(bottom * h / 1000))
    if _fraction(ImageChops.difference(old, new), band) > .03:
        return False
    a, b = (_anchors(f, top, bottom, min_length=1) for f in (before, after))
    stable = {k for k, (x, y) in a.items() if k in b
              and max(abs(x - b[k][0]), abs(y - b[k][1])) <= 12}
    # A fixed toolbar alone is not evidence that the content has stalled.
    return (word in stable and len(stable) >= .7 * max(len(a), len(b))
            and any(abs(a[k][1] - a[word][1]) >= 40 for k in stable))


def _unchanged(before, after, action):
    if before.size != after.size:
        return False
    if not (before.metrics.get("click_luma") and after.metrics.get("click_luma")) and not (
        before.image and after.image
    ):
        return False
    old, new = planes(before, after)
    if action["action"] in ("open", "system_button"):
        return compare_page(old, new, action["action"])["body_change_pct"] <= 2
    point = action["coordinate"]
    if action["action"] in ("click", "long_press"):
        delta = compare(old, new, point, None, None)
        return (
            delta["big"] <= 3
            and delta["small"] <= 5
            and (compare_page(old, new, "click")["body_change_pct"] <= 10
                 or _stable_panel(before, after, old, new, point))
        )

    delta = compare_swipe(old, new, point, action["coordinate2"])
    body, region = delta["body_change_pct"], delta["region_change_pct"]
    if body <= 5 and region <= 2:
        return True
    if max(body, region) > 25:
        return False
    # An elastic bounce can shift the same list by a few percent.
    y, v = point[1], action["coordinate2"][1]
    a, b = (_anchors(f, min(y, v) - 55, max(y, v) + 55) for f in (before, after))
    matches = sum(
        max(abs(x - b[k][0]), abs(y - b[k][1])) <= 30
        for k, (x, y) in a.items() if k in b
    )
    return matches >= 4 and matches >= .7 * max(len(a), len(b))


class RepeatFeedback:
    """One tracker per instruction. Only accepted actions advance it."""

    def __init__(self, *, recovery=False):
        self.kinds = _RECOVERABLE if recovery else _GESTURES
        self.matches = _same_attempt if recovery else _similar
        self.clear()

    def clear(self):
        self.last = None
        self.stalled_count = 0
        self.moved = False

    def record(self, check):
        action = check.action
        if action["action"] not in self.kinds:
            self.clear()
            return
        frame = (check.latest if check.late else check.request.observation).data
        if self.last:
            previous, before = self.last
            if self.matches(previous, action):
                if _unchanged(before, frame, previous):
                    self.stalled_count += 1
                else:
                    self.stalled_count = 0
                    self.moved = True
            else:
                self.clear()
        self.last = action, frame

    def count(self, frame):
        """This observation confirms the last action. Retries never advance the count."""
        if not self.stalled_count:
            return 0
        action, before = self.last
        return self.stalled_count + 1 if _unchanged(before, frame, action) else 0

    def repeats(self, check):
        """Recheck the effect against the reference already used for admission."""
        previous, _ = self.last
        return self.matches(previous, check.action) and _unchanged(
            check.request.observation.data, check.latest.data, previous
        )

    def hint(self, frame):
        return self.describe(self.count(frame))

    def describe(self, count):
        if not count:
            return ""
        action, _ = self.last
        if action["action"] == "system_button":
            return f"连续按 {action['button']} {count} 次，画面没有明显变化。"
        if action["action"] == "open":
            return f"连续启动同一应用 {count} 次，画面没有明显变化。"
        if action["action"] == "long_press":
            return f"连续长按同一位置 {count} 次，画面没有明显变化。"
        if action["action"] == "click":
            return f"提醒：你已连续点击同一位置 {count} 次。"
        x, y = action["coordinate"]
        u, v = action["coordinate2"]
        if self.moved:
            return (f"操作反馈：从 [{x}, {y}] 到 [{u}, {v}] 的方向已连续滑动多次，"
                    "最近两次没有新内容，可能已到边界。可反向滑动或换入口查找，注意区分相似项。")
        axis = "横" if abs(x - u) > abs(y - v) else "纵"
        return (f"操作反馈：从 [{x}, {y}] 连续{axis}滑两次，内容未明显推进。"
                "可能已到边界或起点不在可滑区域。若需继续同向滑动，请从列表内容中部换起点。")
