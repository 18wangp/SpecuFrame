"""DSH attachment-local normalization/request-image algorithms using the same libvips.

Sources: normalization.ts, encoding.ts, request-image.ts, image-tokens.ts.
Pillow handles stock installations without a system libvips.
"""

import base64
import hashlib
import io
import json
import math
import os
from pathlib import Path
import threading
from urllib.parse import urlparse, unquote
from PIL import Image, ImageOps
from functools import lru_cache
from .files import atomic


_vips_lock = threading.Lock()


@lru_cache(maxsize=1)
def has_vips():
    try:
        vips()
        return True
    except (ImportError, OSError):
        if os.getenv("SPECUFRAME_LIBVIPS"):
            raise
        return False


def vips():
    # pyvips ABI mode normally looks up libvips.so.42. Sharp distributes the
    # same C ABI inside its unified libvips-cpp binary; select it at import only.
    with _vips_lock:
        import sys

        if "pyvips" in sys.modules:
            return sys.modules["pyvips"]
        import cffi

        library = os.getenv("SPECUFRAME_LIBVIPS")
        if not library:
            import pyvips
            return pyvips
        original = cffi.FFI.dlopen
        cffi.FFI.dlopen = lambda self, name, *a, **k: original(
            self, str(library) if name == "libvips.so.42" else name, *a, **k
        )
        try:
            import pyvips
        finally:
            cffi.FFI.dlopen = original
        return pyvips


def digest(data):
    return hashlib.sha256(data).hexdigest()


def encoded_json(value):
    return json.dumps(value, ensure_ascii=False, separators=(",", ":")).encode()


def long_edge(w, h, edge):
    scale = min(1, edge / max(w, h))
    return max(1, math.floor(w * scale + 0.5)), max(1, math.floor(h * scale + 0.5))


def dimensions(w, h, budget, maxw=math.inf, maxh=math.inf):
    scale = min(1, math.sqrt(budget / (w * h)), maxw / w, maxh / h)
    return max(1, math.floor(w * scale)), max(1, math.floor(h * scale))


def request_dimensions(w, h):
    grid = lambda n: math.ceil(math.floor(math.ceil(n / 14) * 14 / 14) / 3)
    if grid(h) * (grid(w) + 1) + 2 <= 1024:
        return w, h
    aspect = h / w
    gw = math.sqrt(1022 / aspect + 0.25) - 0.5
    gh = gw * aspect
    if gw < 1:
        bw, bh = 42, math.floor(1022 / 2) * 42
    elif gh < 1:
        bw, bh = (1022 - 1) * 42, 42
    else:
        scale = min(math.trunc(gw) * 42 / w, math.trunc(gh) * 42 / h)
        bw, bh = math.trunc(w * scale / 14) * 14, math.trunc(h * scale / 14) * 14
    return long_edge(w, h, bw if w >= h else bh)


def inspect(data):
    with Image.open(io.BytesIO(data)) as p:
        mime = Image.MIME.get(p.format)
        orient = p.getexif().get(274)
        if mime not in {"image/png", "image/jpeg", "image/gif", "image/webp"}:
            raise ValueError("Unsupported or malformed image data.")
        animated = getattr(p, "n_frames", 1) > 1
        metadata = any(
            p.info.get(k)
            for k in ("icc_profile", "exif", "xmp", "iptc", "comment", "photoshop")
        ) or bool(orient)
        if not has_vips():
            w,h = p.size
            if w*h>64_000_000 or max(w,h)>65535:
                raise ValueError("Image exceeds admission dimensions")
            p.load()
            if orient and orient >=5:
                w,h = h,w
            return dict(mediaType=mime,width=w,height=h,hasAlpha="A" in p.getbands() or "transparency" in p.info,
                        depth="uchar",space="srgb" if p.mode in ("RGB","RGBA") else p.mode,
                        animated=animated,carriesMetadata=metadata)
    im = vips().Image.new_from_buffer(data, "", fail_on="error", access="sequential")
    metadata = metadata or any(
        f.startswith("png-comment-")
        or f
        in (
            "exif-data",
            "xmp-data",
            "iptc-data",
            "icc-profile-data",
            "photoshop-data",
            "orientation",
        )
        for f in im.get_fields()
    )
    w, h = im.width, im.height
    if orient and orient >= 5:
        w, h = h, w
    if w * h > 64_000_000 or max(w, h) > 65535:
        raise ValueError("Image exceeds admission dimensions")
    # Full decode at admission, rather than metadata-only verification.
    im.write_to_memory()
    return dict(
        mediaType=mime,
        width=w,
        height=h,
        hasAlpha=bool(im.hasalpha()),
        depth=im.format,
        space=im.interpretation,
        animated=animated,
        carriesMetadata=metadata,
    )


def pipeline(data, w, h, *, orient=False):
    im = vips().Image.new_from_buffer(data, "", fail_on="error")
    if orient:
        im = im.autorot()
    if im.get_typeof("icc-profile-data"):
        try:
            im = im.icc_transform(
                "p3" if im.interpretation == "rgb16" else "srgb",
                embedded=True,
                depth=16 if im.interpretation in ("rgb16", "grey16") else 8,
                intent="perceptual",
            )
        except vips().Error:
            pass  # Sharp also tolerates invalid embedded ICC.
    elif im.interpretation == "cmyk":
        im = im.icc_transform("srgb", input_profile="cmyk", intent="perceptual")
    if im.interpretation != "srgb":
        im = im.colourspace("srgb")
    scale = min(1, w / im.width, h / im.height)
    if scale < 1:
        alpha = im.hasalpha()
        if alpha:
            im = im.premultiply()
        im = im.resize(scale, kernel="lanczos3")
        if alpha:
            im = im.unpremultiply()
    return im.cast("uchar")


def encode(data, w, h, alpha, limit, *, orient=False):
    if not has_vips():
        with Image.open(io.BytesIO(data)) as original:
            im = (ImageOps.exif_transpose(original) if orient else original).convert("RGBA" if alpha else "RGB")
            im.thumbnail((w,h),Image.Resampling.LANCZOS)
            im.info.clear()
            for quality in (85,75,60):
                out = io.BytesIO()
                im.save(out,"WEBP" if alpha else "JPEG",quality=quality)
                if out.tell() <= limit:
                    break
            return out.getvalue(),"image/webp" if alpha else "image/jpeg",im.width,im.height
    im = pipeline(data, w, h, orient=orient)
    smallest = None
    for q in (85, 75, 60):
        if alpha:
            out = im.webpsave_buffer(
                Q=q,
                effort=0,
                keep="none",
                alpha_q=100,
                exact=False,
                smart_subsample=False,
            )
        else:
            out = im.jpegsave_buffer(
                Q=q,
                keep="none",
                subsample_mode="on",
                optimize_coding=True,
                quant_table=0,
            )
        result = (
            bytes(out),
            "image/webp" if alpha else "image/jpeg",
            im.width,
            im.height,
        )
        if smallest is None or len(out) < len(smallest[0]):
            smallest = result
        if len(out) <= limit:
            return result
    return smallest


def normalize(data):
    if len(data) > 50 * 1024**2:
        raise ValueError("Image exceeds byte admission limit")
    meta = inspect(data)
    w, h = meta["width"], meta["height"]
    passthrough = (
        meta["mediaType"] != "image/gif"
        and not meta["animated"]
        and not meta["carriesMetadata"]
        and meta["depth"] == "uchar"
        and meta["space"] == "srgb"
        and len(data) <= 4 * 1024**2
        and w * h <= 2048**2
        and max(w, h) <= 8192
    )
    if passthrough:
        return data, meta
    w, h = dimensions(w, h, 2048**2)
    if max(w, h) > 8192:
        scale = 8192 / max(w, h)
        w, h = max(1, math.floor(w * scale)), max(1, math.floor(h * scale))
    out, mime, w, h = encode(data, w, h, meta["hasAlpha"], 4 * 1024**2, orient=True)
    checked = inspect(out)
    if (
        checked["animated"]
        or checked["carriesMetadata"]
        or checked["depth"] != "uchar"
        or checked["space"] != "srgb"
    ):
        raise ValueError("Image normalization verification failed")
    if (checked["width"], checked["height"], checked["mediaType"]) != (w, h, mime):
        raise ValueError("Normalized image facts mismatch")
    return out, checked


class ImageStore:
    def __init__(self, root):
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)
        self.cache = {}
        self.lock = threading.Lock()

    def admit(self, url):
        if url.startswith("file://"):
            data = Path(unquote(urlparse(url).path)).read_bytes()
        elif url.startswith("data:image/"):
            data = base64.b64decode(url.split(",", 1)[1], validate=True)
        else:
            raise ValueError("Helper images must be saved local files or data URLs")
        key = digest(data)
        with self.lock:
            if key in self.cache:
                return self.cache[key].copy()
        out, meta = normalize(data)
        sha = digest(out)
        path = self.root / sha
        if not path.exists():
            temp = path.with_suffix("." + str(threading.get_ident()) + ".tmp")
            temp.write_bytes(out)
            temp.replace(path)
        ref = dict(
            type="image",
            source=dict(
                type="local_file",
                path=str(path.resolve()),
                media_type=meta["mediaType"],
                sha256=sha,
                width=meta["width"],
                height=meta["height"],
                has_alpha=meta["hasAlpha"],
            ),
        )
        with self.lock:
            self.cache[key] = ref
        return ref.copy()

    def version(self, source):
        data = Path(source["path"]).read_bytes()
        if digest(data) != source["sha256"]:
            raise ValueError("Helper normalized image changed on disk")
        w, h = source["width"], source["height"]
        tw, th = request_dimensions(w, h)
        if max(tw, th) > 4096:
            tw, th = long_edge(w, h, 4096)
        descriptor = dict(
            transformVersion="request-image-v7" if has_vips() else "pillow-v1",
            attachmentId="sha256:" + source["sha256"],
            targetWidth=tw,
            targetHeight=th,
            maxImageBytes=32 * 1024**2,
            imageTargetBytes=2 * 1024**2,
            resize=dict(minShrinkFactor=1.1, byteHeadroom=0.95),
            encoding=dict(
                webpQualities=[85, 75, 60],
                webpEffort=0,
                jpegQualities=[85, 75, 60],
                order=["alpha:webp", "opaque:jpeg"],
                colourspace="srgb",
            ),
        )
        variant = "sha256:" + digest(encoded_json(descriptor))
        cachekey = "version:" + variant
        with self.lock:
            if cachekey in self.cache:
                return self.cache[cachekey]
        cache_dir = self.root / "request-versions"
        cached_file = cache_dir / variant[7:]
        cached_meta = cached_file.with_suffix(".json")
        try:
            saved = json.loads(cached_meta.read_text())
            cached_bytes = cached_file.read_bytes()
            if saved["sha256"] != digest(cached_bytes):
                raise ValueError("Request image cache digest mismatch")
            if (
                saved["width"] > tw
                or saved["height"] > th
                or len(cached_bytes) > 32 * 1024**2
            ):
                raise ValueError("Request image cache exceeds target")
            result = {k: saved[k] for k in ("mediaType", "width", "height", "hasAlpha")}
            result.update(
                attachmentId="sha256:" + source["sha256"],
                variantId=variant,
                data=cached_bytes,
                bytes=len(cached_bytes),
                source=source,
            )
            with self.lock:
                self.cache[cachekey] = result
            return result
        except (OSError, ValueError, KeyError, TypeError):
            pass
        mime = source["media_type"]
        if tw < w or th < h or len(data) > 2 * 1024**2:
            while True:
                out, mime, vw, vh = encode(
                    data, tw, th, source["has_alpha"], 2 * 1024**2
                )
                if len(out) <= 32 * 1024**2:
                    break
                edge = max(vw, vh)
                if edge == 1:
                    raise ValueError("Image request exceeds 32 MiB even at 1x1")
                divisor = max(1.1, math.sqrt(len(out) / (0.95 * 32 * 1024**2)))
                tw, th = long_edge(
                    w, h, max(1, min(edge - 1, math.floor(edge / divisor)))
                )
            data = out
            w, h = vw, vh
            facts = inspect(data)
            if (
                (facts["width"], facts["height"], facts["mediaType"]) != (w, h, mime)
                or facts["animated"]
                or facts["carriesMetadata"]
                or facts["depth"] != "uchar"
                or facts["space"] != "srgb"
            ):
                raise ValueError("Request image normalization verification failed")
            if facts["hasAlpha"] != source["has_alpha"] and not (
                source["has_alpha"] and mime == "image/webp"
            ):
                raise ValueError("Request image alpha changed unexpectedly")
            cache_dir.mkdir(parents=True, exist_ok=True)
            temp = cached_file.with_suffix("." + str(threading.get_ident()) + ".tmp")
            temp.write_bytes(data)
            temp.replace(cached_file)
            atomic(
                cached_meta,
                dict(
                    sha256=digest(data),
                    mediaType=mime,
                    width=w,
                    height=h,
                    hasAlpha=facts["hasAlpha"],
                ),
            )
        else:
            facts = {"hasAlpha": source["has_alpha"]}
        result = dict(
            attachmentId="sha256:" + source["sha256"],
            variantId=variant,
            data=data,
            mediaType=mime,
            width=w,
            height=h,
            bytes=len(data),
            hasAlpha=facts["hasAlpha"],
            source=source,
        )
        with self.lock:
            self.cache[cachekey] = result
        return result

    def handle(self, source, version):
        # Active DSH profile exposes normalized host paths to the execution world.
        ext = {
            "image/png": ".png",
            "image/jpeg": ".jpg",
            "image/webp": ".webp",
            "image/gif": ".gif",
        }[source["media_type"]]
        return (
            f"Image sha256:{source['sha256']}; request preview {version['width']}x{version['height']}px."
            f" Normalized copy (read-only; may be resized or re-encoded): {json.dumps(source['path'])} ({source['width']}x{source['height']}px, {source['media_type']})."
            " Source dimensions, format, and byte size may differ."
            + f" Copy to a writable path ending in {ext} before editing."
        )
