"""Stored screenshot references and client-side screenshot downsampling."""

import math
from pathlib import Path

from PIL import Image


def screenshot_name(step: int, screenshot: dict, *, review: bool = False) -> str:
    suffix = ".jpg" if screenshot.get("mime_type") == "image/jpeg" else ".png"
    retry = screenshot.get("retry", 0)
    if type(retry) is not int or retry < 0:
        raise ValueError("Invalid screenshot retry number")
    tag = ("_review" if review else "") + (f"_retry_{retry}" if retry else "")
    return f"step_{step}{tag}{suffix}"


def file_screenshot(path: Path) -> dict:
    """Describe the stored image; device geometry is not persisted here."""
    path = Path(path).resolve(strict=True)
    with Image.open(path) as image:
        if (path.suffix, image.format) not in {(".png", "PNG"), (".jpg", "JPEG")}:
            raise ValueError("Screenshot format and extension must agree")
        mime = Image.MIME[image.format]
        width, height = image.size
    return dict(path=str(path), mime_type=mime, width=width, height=height)


def screenshot_size(width: int, height: int, max_pixels: int, factor: int) -> tuple[int, int]:
    """Downsample oversized images using Qwen's smart-resize grid calculation.

    Small images are left unchanged. For oversized images, match the official
    nearest-grid / max-pixel branch (patch_size * merge_size = 32 here).
    """
    if min(width, height, max_pixels, factor) <= 0 or max_pixels < factor * factor:
        raise ValueError("Invalid screenshot size or pixel budget")
    if width * height <= max_pixels:
        return width, height
    if max(width, height) / min(width, height) > 200:
        raise ValueError("Screenshot aspect ratio exceeds Qwen's supported range")
    h = max(factor, round(height / factor) * factor)
    w = max(factor, round(width / factor) * factor)
    if h * w > max_pixels:
        beta = math.sqrt(height * width / max_pixels)
        h = max(factor, math.floor(height / beta / factor) * factor)
        w = max(factor, math.floor(width / beta / factor) * factor)
    if h * w > max_pixels:
        raise ValueError("Pixel budget is too small for this aspect ratio and resize factor")
    return w, h


def validate_screenshot(screenshot: dict, *, expected_path: Path) -> None:
    base = {"path", "mime_type", "width", "height"}
    original = {"original_width", "original_height"}
    if set(screenshot) - {"retry"} not in (base, base | original):
        raise ValueError("Expected a screenshot file path and screenshot dimensions")
    if not isinstance(screenshot["path"], str) or not Path(screenshot["path"]).is_absolute():
        raise ValueError("Screenshot path must be absolute")
    if Path(screenshot["path"]).resolve() != expected_path.resolve():
        raise ValueError("Screenshot path does not match this execution step")
    for key in (original | {"width", "height", "retry"}) & set(screenshot):
        if type(screenshot.get(key)) is not int or screenshot[key] <= 0:
            raise ValueError(f"Invalid screenshot {key}")
    if {key: screenshot[key] for key in base} != file_screenshot(expected_path):
        raise ValueError("Screenshot file or dimensions disagree with metadata")


def image_url(screenshot: dict) -> dict:
    return {"type": "image_url", "image_url": {
        "url": Path(screenshot["path"]).as_uri()}}
