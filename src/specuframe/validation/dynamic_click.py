"""Check persistent, localized motion using only observations already in flight."""

from collections import deque
from dataclasses import dataclass

from ..candidates import Action, Request
from ..observation.video_click import _label, luma
from ..observation.video_swipe import compare_page
from .matching import _similar
from .page import RetryRun


def _pts(frame):
    m = frame.metrics
    if (not m.get("click_luma") or m.get("video_fallback")
            or m.get("ocr_status") != "completed" or not frame.tree):
        return None
    return m.get("frame_pts_us")


def _motion(first, second, x, y):
    import numpy as np

    diff = np.abs(first - second) > 16
    if diff[y-6:y+6, x-6:x+6].sum() < 8:
        return None
    # Portrait video luma is 140 x 304. Exclude the system bars.
    body = diff[14:290]
    changed = np.count_nonzero(body)
    # Even a tiny playback indicator can move in both intervals.
    if changed > .12 * body.size:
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


@dataclass(frozen=True)
class _Rejected:
    request: Request
    action: Action
    label: str
    run: RetryRun | None


class ClickWindow:
    """One window per step, shared by all replicas in validation order."""

    def __init__(self, *, click_retry=False):
        self.inputs = deque(maxlen=8)
        self.click_retry = click_retry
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
        if (req.step is not check.current or old.size != (140, 304)
                or not any(r is req for r in self.inputs)):
            return False
        point = check.action["coordinate"]
        before, after = req.observation.data, check.latest.data
        start, end = _pts(before), _pts(after)
        if start is None or end is None or not 0 < end - start <= 500_000:
            return False
        label = _label(before.tree, *point)
        if label != _label(after.tree, *point):
            return False
        same = (prior is not None and prior.request.step is req.step
                and prior.request.observation.data.size == before.size
                and prior.label == label and _similar(prior.action, check.action))
        # Motion evidence applies only to unlabeled patches. Repeated predictions
        # can also confirm a labeled control if its text stays consistent.
        if not label:
            mid = self._intermediate(req, start, end)
            if mid is not None:
                if mid.size != before.size or _label(mid.tree, *point):
                    return False
                middle = luma(None, mid.metrics["click_luma"], mid.size)
                if _persistent((old, middle, new), point):
                    self.rule = "dynamic_intermediate"
                    return True
            if same:
                first = prior.request.observation.data
                if 50_000 <= start - _pts(first) <= 500_000 and not _label(first.tree, *point):
                    earlier = luma(None, first.metrics["click_luma"], first.size)
                    if _persistent((earlier, old, new), point):
                        self.rule = "dynamic_retry"
                        return True
        run = None
        if self.click_retry and compare_page(old, new, "click")["accept"]:
            run = RetryRun.advance(prior.run if same else None, check.action)
            if run.count >= 3:
                self.rule = "third_click_retry"
                return True
        self.rejected = _Rejected(req, check.action, label, run)
        return False

    def _intermediate(self, req, start, end):
        # The second replica can supply an intermediate frame before it returns.
        for other in self.inputs:
            if other.request_id <= req.request_id or other.step is not req.step:
                continue
            mid = other.observation.data
            pts = _pts(mid)
            if pts is not None and start + 50_000 <= pts <= end - 50_000:
                return mid
        return None
