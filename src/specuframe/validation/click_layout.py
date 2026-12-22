"""Observe potential page changes for nearby taps without changing admission."""

import re
from collections import defaultdict

from ..observation.video_swipe import compare_page


_BOX = re.compile(r'V\d+ "(.*?)" box=\[(\d+),(\d+),(\d+),(\d+)\]')


def _anchors(tree):
    for text, left, top, right, bottom in _BOX.findall(tree.get("text", "")):
        y = (int(top) + int(bottom)) / 2
        if 45 <= y <= 955:
            word = "".join(c.lower() for c in text if c.isalnum())
            if word:
                yield word, (int(left) + int(right)) / 2, y


def assess_layout(before, after, old, new, same_text):
    """Return only aggregate measurements. Missing OCR is not evidence of navigation."""
    # OCR observations use available=False even when they contain recognized text.
    if any(not f.tree or f.tree.get("source") != "ocr" or not f.tree.get("text")
           or f.metrics.get("ocr_status") not in (None, "completed") for f in (before, after)):
        return dict(reason="ocr_unavailable", would_reject=None)
    if same_text:
        return dict(reason="same_text", would_reject=False)
    change = compare_page(old, new, "click")["body_change_pct"]
    if change < 5:
        return dict(reason="stable_body", body_change_pct=change, would_reject=False)

    original = list(_anchors(before.tree))
    stats = dict(body_change_pct=change, input_count=len(original))
    if len(original) < 8:
        return dict(**stats, reason="sparse_input", would_reject=None)
    positions = defaultdict(list)
    for word, x, y in _anchors(after.tree):
        positions[word].append((x, y))
    if not positions:
        return dict(**stats, reason="empty_reference", would_reject=None)
    matched = sum(
        any(abs(x - u) < 40 and abs(y - v) < 25 for u, v in positions.get(word, ()))
        for word, x, y in original
    )
    changed = matched * 5 < len(original)
    return dict(**stats, matched_count=matched, retained_pct=round(100 * matched / len(original), 3),
                reason="layout_changed" if changed else "layout_stable", would_reject=changed)
