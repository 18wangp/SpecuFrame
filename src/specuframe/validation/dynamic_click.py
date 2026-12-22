"""Check persistent, localized motion using only observations already in flight."""

from collections import deque

from ..observation.video_click import _label, luma
from .repetition import _similar


def _pts(frame):
    m = frame.metrics
    if (not m.get("click_luma") or m.get("video_fallback")
            or m.get("ocr_status") != "completed" or not frame.tree):
        return None
    return m.get("frame_pts_us")


def _motion(first, second, x, y):
    import numpy as np

    diff = np.abs(first - second) > 16
    if diff[y-6:y+6, x-6:x+6].sum() < 15:
        return None
    # Portrait video luma is 140 x 304. Exclude the system bars.
    body = diff[14:290]
    changed = np.count_nonzero(body)
    if not .005 * body.size <= changed <= .12 * body.size:
        return None
    # Reject changes outside the 40% x 40% neighborhood around the tap.
    local = diff[max(14, y-61):min(290, y+61), max(0, x-28):x+28]
    if changed - np.count_nonzero(local) > .005 * body.size:
        return None
    return diff[12:292].reshape(28, 10, 14, 10).sum(axis=(1, 3)) >= 10


def _persistent(images, point):
    import numpy as np

    x, y = round(point[0] * 140 / 1000), round(point[1] * 304 / 1000)
    if not (7 <= x <= 133 and 21 <= y <= 283):
        return False
    a, b, c = (np.asarray(im, dtype=np.int16) for im in images)
    first = _motion(a, b, x, y)
    if first is None:
        return False
    second = _motion(b, c, x, y)
    if second is None:
        return False
    union = np.count_nonzero(first | second)
    return bool(union and np.count_nonzero(first & second) >= .4 * union)


class ClickWindow:
    """Bounded, per-step references to settled observations. Never fetch a frame."""

    def __init__(self):
        self.inputs = deque(maxlen=8)
        self.rejected = None
        self.rule = None

    def observe(self, request):
        self.inputs.append(request)

    def validate(self, check, result, old, new):
        prior, self.rejected = self.rejected, None
        self.rule = result["why"]
        if result["accept"]:
            return True
        req = check.request
        if (req.step is not check.current or result["within_center"]
                or not any(r is req for r in self.inputs) or old.size != (140, 304)):
            return False
        point = check.action["coordinate"]
        before, after = req.observation.data, check.latest.data
        start, end = _pts(before), _pts(after)
        if start is None or end is None or not 0 < end - start <= 500_000:
            return False
        if _label(before.tree, *point) or _label(after.tree, *point):
            return False
        # The second replica can supply an intermediate frame before it returns.
        for other in self.inputs:
            if other.request_id <= req.request_id or other.step is not req.step:
                continue
            mid = other.observation.data
            pts = _pts(mid)
            if pts is None or not start + 50_000 <= pts <= end - 50_000:
                continue
            if mid.size != before.size or _label(mid.tree, *point):
                return False
            middle = luma(None, mid.metrics["click_luma"], mid.size)
            if _persistent((old, middle, new), point):
                self.rule = "dynamic_intermediate"
                return True
            break
        # A fresh retry can also confirm motion observed before its own input.
        if prior and prior[0].step is req.step and _similar(prior[1], check.action):
            first = prior[0].observation.data
            if (first.size == before.size and 50_000 <= start - _pts(first) <= 500_000
                    and not _label(first.tree, *point)):
                earlier = luma(None, first.metrics["click_luma"], first.size)
                if _persistent((earlier, old, new), point):
                    self.rule = "dynamic_retry"
                    return True
        self.rejected = req, check.action
        return False
