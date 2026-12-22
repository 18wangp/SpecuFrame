"""Request-only hints for repeated gestures with little visible progress."""

import re

from ..observation.video_click import compare, planes
from ..observation.video_swipe import compare_page, compare_swipe


def _direction(action):
    x, y = action["coordinate"]
    u, v = action["coordinate2"]
    if abs(u - x) > abs(v - y):
        return "right" if u > x else "left"
    return "down" if v > y else "up"


def _similar(a, b):
    if a["action"] != b["action"]:
        return False
    x, y = a["coordinate"]
    u, v = b["coordinate"]
    if a["action"] == "click":
        return abs(x - u) <= 20 and abs(y - v) <= 12
    return _direction(a) == _direction(b) and abs(x - u) <= 80 and abs(y - v) <= 80


def _anchors(frame, action):
    # Restrict comparisons to the scrolling band, excluding fixed headers/footers.
    y, v = action["coordinate"][1], action["coordinate2"][1]
    top, bottom = min(y, v) - 55, max(y, v) + 55
    labels = {}
    text = (frame.tree or {}).get("text", "")
    for word, left, y0, right, y1 in re.findall(
        r'V\d+ "(.*?)" box=\[(\d+),(\d+),(\d+),(\d+)\]', text
    ):
        cy = (int(y0) + int(y1)) // 2
        if len(word) >= 2 and top <= cy <= bottom:
            labels[word] = None if word in labels else ((int(left) + int(right)) // 2, cy)
    return {k: p for k, p in labels.items() if p is not None}


def _unchanged(before, after, action):
    if not (before.metrics.get("click_luma") and after.metrics.get("click_luma")) and not (
        before.image and after.image
    ):
        return False
    old, new = planes(before, after)
    point = action["coordinate"]
    if action["action"] == "click":
        delta = compare(old, new, point, None, None)
        return (
            delta["big"] <= 3
            and delta["small"] <= 5
            and compare_page(old, new, "click")["body_change_pct"] <= 10
        )

    delta = compare_swipe(old, new, point, action["coordinate2"])
    body, region = delta["body_change_pct"], delta["region_change_pct"]
    if body <= 5 and region <= 2:
        return True
    if max(body, region) > 25:
        return False
    # An elastic bounce can shift the same list by a few percent.
    a, b = _anchors(before, action), _anchors(after, action)
    matches = sum(
        max(abs(x - b[k][0]), abs(y - b[k][1])) <= 30
        for k, (x, y) in a.items() if k in b
    )
    return matches >= 4 and matches >= .7 * max(len(a), len(b))


def _click_hint(x, y, count):
    times = "" if count == 2 else f"{count} 次"
    warning = {2: "请勿再次", 3: "请停止", 4: "必须停止"}.get(count, "本步禁止再次")
    return (f"刚才连续点击 [{x}, {y}] {times}没有明显变化，{warning}点击该位置。"
            "换其他控件或操作，若已选中则继续下一步。任务要求重复时除外。")


class RepeatFeedback:
    """One tracker per instruction. Only accepted actions advance it."""

    def __init__(self):
        self.clear()

    def clear(self):
        self.last = None
        self.stalled_count = 0
        self.moved = False

    def record(self, check):
        action = check.action
        if action["action"] not in ("click", "swipe"):
            self.clear()
            return
        frame = (check.latest if check.late else check.request.observation).data
        if self.last:
            previous, before = self.last
            if before.size == frame.size and _similar(previous, action):
                if _unchanged(before, frame, previous):
                    self.stalled_count += 1
                else:
                    self.stalled_count = 0
                    self.moved = True
            else:
                self.clear()
        self.last = action, frame

    def hint(self, frame):
        if not self.stalled_count:
            return ""
        action, before = self.last
        if frame.size != before.size or not _unchanged(before, frame, action):
            return ""
        x, y = action["coordinate"]
        if action["action"] == "click":
            # This frame confirms the last click. Parallel requests must not advance the count.
            return _click_hint(x, y, self.stalled_count + 1)
        u, v = action["coordinate2"]
        if self.moved:
            return (f"操作反馈：从 [{x}, {y}] 到 [{u}, {v}] 的方向已连续滑动多次，"
                    "最近两次没有新内容，可能已到边界。可反向滑动或换入口查找，注意区分相似项。")
        axis = "横" if abs(x - u) > abs(y - v) else "纵"
        return (f"操作反馈：从 [{x}, {y}] 连续{axis}滑两次，内容未明显推进。"
                "可能已到边界或起点不在可滑区域。若需继续同向滑动，请从列表内容中部换起点。")
