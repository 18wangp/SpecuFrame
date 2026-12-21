"""Compare the screen body for back, wait and terminal actions and the scrolling surface for swipes."""

from PIL import ImageChops

CHANGE_THRESHOLD = 0.40
TERMINAL_CHANGE_THRESHOLD = 0.30


def _fraction(diff, box):
    patch = diff.crop(box)
    return sum(patch.histogram()[17:]) / (patch.width * patch.height)


def body_change(diff):
    """Fraction of changed pixels excluding status and navigation bars."""
    w, h = diff.size
    inset = round(h * 0.045)
    return _fraction(diff, (0, inset, w, h - inset))


def compare_terminal(old, new):
    return compare_page(old, new, "terminal")


def compare_page(old, new, kind):
    if old.size != new.size:
        return dict(accept=False, why="size")
    body = body_change(ImageChops.difference(old, new))
    changed = body >= (TERMINAL_CHANGE_THRESHOLD if kind == "terminal" else CHANGE_THRESHOLD)
    return dict(accept=not changed, why=f"{kind}_changed" if changed else f"{kind}_similar",
                body_change_pct=round(body * 100, 3))


def compare_swipe(old, new, start, end):
    """Compare the screen body and a padded box spanning both gesture points."""
    if old.size != new.size:
        return dict(accept=False, why="size")
    w, h = old.size
    # Match the 140 x 304 portrait calibration, including in landscape.
    margin = round(min(w, h) * 0.15)
    x0, x1 = sorted(round(p[0] * w / 1000) for p in (start, end))
    y0, y1 = sorted(round(p[1] * h / 1000) for p in (start, end))
    diff = ImageChops.difference(old, new)

    body = body_change(diff)
    region = _fraction(diff, (max(0, x0 - margin), max(0, y0 - margin),
                       min(w, x1 + margin), min(h, y1 + margin)))
    changed = body >= CHANGE_THRESHOLD and region >= CHANGE_THRESHOLD
    return dict(accept=not changed, why="swipe_changed" if changed else "swipe_similar",
                body_change_pct=round(body * 100, 3), region_change_pct=round(region * 100, 3))
