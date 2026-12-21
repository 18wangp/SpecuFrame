"""Stored screenshot references and client-side screenshot downsampling."""

from io import BytesIO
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


def save_screenshot_file(path: Path, content: bytes, *, max_pixels: int = 716800,
                         factor: int = 32, debug_dimensions: bool = False) -> dict:
    """Keep the phone's already resized JPEG bytes intact, including its color profile."""
    if path.suffix == ".png":
        return save_screenshot_png(path, content, max_pixels=max_pixels, factor=factor,
                                   debug_dimensions=debug_dimensions)
    with Image.open(BytesIO(content)) as source:
        if (path.suffix != ".jpg" or source.format != "JPEG" or not content.endswith(b"\xff\xd9")
                or screenshot_size(*source.size, max_pixels, factor) != source.size):
            raise ValueError("Expected a complete phone JPEG within the pixel budget")
        width, height = source.size
    path.write_bytes(content)
    result = dict(path=str(path.resolve()), mime_type="image/jpeg", width=width, height=height)
    if debug_dimensions:
        result.update(original_width=width, original_height=height)
    return result


def save_screenshot_png(path: Path, content: bytes, *, max_pixels: int = 716800,
                        factor: int = 32, debug_dimensions: bool = False) -> dict:
    """Save only the reduced PNG; optionally retain source size for diagnostics."""
    with Image.open(BytesIO(content)) as source:
        if source.format != "PNG":
            raise ValueError("Screenshot must be a PNG file")
        original_size = source.size
        size = screenshot_size(*original_size, max_pixels, factor)
        if size == original_size:
            path.write_bytes(content)
        else:
            # Pillow and the service's tensor backend both use bicubic filtering,
            # but their rounding is not bit-identical. PNG adds no lossy coding.
            source.convert("RGB").resize(size, Image.Resampling.BICUBIC).save(
                path, format="PNG", compress_level=1,
            )
    screenshot = file_screenshot(path)
    if debug_dimensions:
        screenshot.update(original_width=original_size[0], original_height=original_size[1])
    return screenshot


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
