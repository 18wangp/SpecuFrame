"""Compare the two patches around a normalized tool coordinate."""
import base64
from io import BytesIO
import re

from PIL import Image, ImageChops
from .video_swipe import body_change


def small_update(diff, point):
    """Ignore a tap ripple. Look for a visible update elsewhere on the page."""
    w, h = diff.size
    x, y = round(point[0] * w / 1000), round(point[1] * h / 1000)
    radius = round(min(w, h) * 0.10)
    outside = diff.copy()
    outside.paste(0, (max(0, x-radius), max(0, y-radius), min(w, x+radius), min(h, y+radius)))
    return body_change(outside) >= 0.003


class ClickSettle:
    """Start inference early only after two distinct, stable post-tap frames."""

    def __init__(self, point, anchor_pts):
        self.point, self.pts = point, anchor_pts
        self.previous = None
        self.large = False

    def ready(self, frame, diff, current, elapsed_ms, *, large=False):
        pts = frame.metrics.get("frame_pts_us")
        age = frame.metrics.get("frame_age_at_read_ms")
        if pts is None or self.pts is None or pts <= self.pts:
            return False
        self.pts = pts
        # A frame before a transition must not count towards the stable pair.
        prior = self.previous if self.large == large else None
        self.large, self.previous = large, None
        if age is None or not 0 <= age <= elapsed_ms:
            return False
        if not large and not small_update(diff, self.point):
            return False
        self.previous = current
        return prior is not None and body_change(ImageChops.difference(prior, current)) <= 0.0005


def thumbnail(image):
    if not isinstance(image, Image.Image):
        # Only the decoder needs NumPy. Keep its import off the first click.
        import numpy as np
        plane = image.planes[0]
        rows = np.frombuffer(plane, np.uint8, count=image.height * plane.line_size)
        image = Image.fromarray(rows.reshape(image.height, -1)[:, :image.width])
    # The original thresholds were measured on 140 x 304 portrait frames.
    size = (140, 304) if image.width <= image.height else (304, 140)
    return image.convert("L").resize(size, Image.Resampling.BOX)


def encode_luma(image):
    return base64.b64encode(thumbnail(image).tobytes()).decode("ascii")


def luma(jpeg, encoded, size):
    if encoded:
        dimensions = (140, 304) if size[0] <= size[1] else (304, 140)
        return Image.frombytes("L", dimensions, base64.b64decode(encoded))
    # A feed without OCR has no auxiliary plane. Use the corresponding JPEG.
    with Image.open(BytesIO(jpeg)) as image:
        image.draft("L", (image.width // 4, image.height // 4))
        return thumbnail(image)


def planes(before, after):
    # Video Y and JPEG luminance use different ranges. When one frame lacks
    # a prepared plane, decode BOTH images so the thresholds still apply.
    a, b = (frame.metrics.get("click_luma") for frame in (before, after))
    if not (a and b):
        a = b = None
    return luma(before.image, a, before.size), luma(after.image, b, after.size)


def _label(tree, x, y):
    for text, a, b, c, d in re.findall(r'V\d+ "(.*)" box=\[(\d+),(\d+),(\d+),(\d+)\]',
                                      (tree or {}).get("text", "")):
        if int(a) <= x <= int(c) and int(b) <= y <= int(d):
            return text.strip()
    return ""


def compare(old, new, point, first, second, previous=None):
    if old.size != new.size:
        return dict(accept=False, why="size")
    w, h = old.size

    def center(x, y):
        return round(x*w/1000), round(y*h/1000)

    a, b = center(*point)

    def delta(dx, dy):
        box = max(0, a-dx), max(0, b-dy), min(w, a+dx), min(h, b+dy)
        diff = ImageChops.difference(old.crop(box), new.crop(box))
        return round(sum(diff.histogram()[17:]) / (diff.width * diff.height) * 100, 3)

    small, big = delta(6, 6), delta(16, 10)
    stable = small <= 5 and big <= 10
    word = _label(first, *point)
    same = bool(word and word == _label(second, *point))
    near = False
    if previous is not None:
        x, y = center(*previous)
        near = -6 <= x-a < 6 and -6 <= y-b < 6
    # Rule A: a repeated click cannot rely on unchanged text alone.
    why = "similar" if stable else "changed" if not same else "repeat_changed" if near else "same_text"
    return dict(small=small, big=big, visual=stable, text=same, within_center=near,
                accept=stable or (same and not near), why=why)
