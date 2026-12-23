"""Stateless action comparisons shared by admission and execution feedback."""

_GESTURES = frozenset({"click", "swipe"})
_RECOVERABLE = _GESTURES | {"long_press", "open", "system_button"}


def _direction(action):
    x, y = action["coordinate"]
    u, v = action["coordinate2"]
    if abs(u - x) > abs(v - y):
        return "right" if u > x else "left"
    return "down" if v > y else "up"


def _similar(a, b):
    kind = a["action"]
    if kind != b["action"] or kind not in _RECOVERABLE:
        return False
    if kind == "open":
        return a["text"] == b["text"]
    if kind == "system_button":
        return a["button"] == b["button"]
    if kind == "long_press" and a.get("time", 0.8) != b.get("time", 0.8):
        return False
    x, y = a["coordinate"]
    u, v = b["coordinate"]
    if kind != "swipe":
        return abs(x - u) <= 20 and abs(y - v) <= 12
    return _direction(a) == _direction(b) and abs(x - u) <= 80 and abs(y - v) <= 80


def _same_attempt(a, b):
    if not _similar(a, b):
        return False
    # A new swipe distance can be the intended correction.
    return a["action"] != "swipe" or all(
        abs(x - y) <= 80 for x, y in zip(a["coordinate2"], b["coordinate2"])
    )
