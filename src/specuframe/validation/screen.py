"""Pure visual checks, with stricter evidence required for cross-step reuse."""

import re
from time import monotonic
from ..observation.video_click import planes, compare
from ..observation.video_swipe import compare_page, compare_swipe
from .page import page_exemption
from .click_layout import assess_layout
from .dynamic_click import ClickWindow
from .repetition import RepeatFeedback


def label(frame, point):
    x, y = point
    labels = re.findall(
        r'V\d+ "(.*)" box=\[(\d+),(\d+),(\d+),(\d+)\]', (frame.tree or {}).get("text", "")
    )
    matches = [s for s, a, b, c, d in labels if int(a) <= x <= int(c) and int(b) <= y <= int(d)]
    if len(matches) == 1 and sum(s == matches[0] for s, *_ in labels) == 1:
        return matches[0].strip()
    return ""


class Screen:
    click_window = ClickWindow
    feedback_tracker = RepeatFeedback
    page_exemption = staticmethod(page_exemption)

    def validate(self, check, *, clicks=None, diagnostics=None):
        before, after = check.request.observation.data, check.latest.data
        if before.size != after.size:
            return False
        action = check.action
        kind = action["action"]
        if kind == "open" or self.page_exemption(check):
            return True
        old, new = planes(before, after)
        if kind in {"click", "long_press"}:
            previous = check.previous_action or {}
            point = previous.get("coordinate") if previous.get("action") == "click" else None
            result = compare(old, new, action["coordinate"], before.tree, after.tree, point)
            if kind == "click" and check.request.step is check.current:
                if diagnostics is not None and result["within_center"] and result["accept"]:
                    started = monotonic()
                    audit = assess_layout(before, after, old, new, result["text"])
                    diagnostics["ocr_layout"] = dict(
                        **audit, input_frame=check.request.observation.frame_id,
                        reference_frame=check.latest.frame_id,
                        duration_ms=round((monotonic() - started) * 1000, 4),
                    )
                if clicks is not None:
                    return clicks.validate(check, result, old, new)
            return result["accept"]
        if kind == "swipe":
            return compare_swipe(old, new, action["coordinate"], action["coordinate2"])["accept"]
        if kind in {"answer", "interact", "finish"}:
            kind = "terminal"
        return compare_page(old, new, kind)["accept"]

    def allow_reuse(self, check):
        if check.action["action"] != "click" or check.previous_action["action"] != "click":
            return False
        point = check.action["coordinate"]
        before, after = check.request.observation.data, check.latest.data
        word = label(before, point)
        text = next(r["text"] for r in reversed(check.current.history) if r["kind"] == "user")
        # Require a unique explicitly requested target and a visually stable patch.
        if len(word) < 2 or word not in text or word != label(after, point):
            return False
        old, new = planes(before, after)
        return (compare(old, new, point, before.tree, after.tree)["visual"]
                and compare_page(old, new, "terminal")["accept"])
