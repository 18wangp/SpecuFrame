"""Per-task video rejection records. All image conversion and file I/O run off the action path."""
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
import json
import logging
import os
from pathlib import Path
import threading
import time
from uuid import uuid4

from PIL import Image


@dataclass(frozen=True)
class Sample:
    pts_us: int
    decoded_ns: int
    frame: object = None
    jpeg: bytes = None


class RejectionLog:
    """Hold only the two candidates being checked, even when the decoder advances."""

    def __init__(self, directory, stream):
        self.directory = Path(directory) / "video_diagnostics"
        self.samples = {}
        self.writer = ThreadPoolExecutor(max_workers=1, thread_name_prefix="video-rejections")
        self.window = None
        self.end_ns = None
        self.stream = stream
        self.ready = threading.Event()
        if not stream.done():
            stream.add_done_callback(lambda _, ready=self.ready: ready.set())

    def record(self, event):
        sample = self.samples.get(event['stage'])
        self.writer.submit(self._save, dict(event), sample)

    def close(self):
        self.end_ns = time.monotonic_ns()
        self.ready.set()
        if self.window is not None:
            with self.window.condition:
                self.window.condition.notify_all()
        self.writer.shutdown(wait=True)
        self.samples.clear()

    def _next(self, window, when):
        # Look back as well as forward: a packet may have arrived before the
        # executor reported the rejection, or while an earlier file was written.
        if window is None:
            return None
        with window.condition:
            window.condition.wait_for(lambda: self.end_ns or window.failure or
                                      (window.arrivals and window.arrivals[-1][0] > when))
            for decoded, pts in window.arrivals:
                if decoded > when and (self.end_ns is None or decoded <= self.end_ns):
                    return dict(decoded_ns=decoded, pts_us=pts, delay_ms=(decoded-when)/1e6)
        return None

    def _image(self, sample):
        path = self.directory / (uuid4().hex + ".jpg")
        with path.open("xb") as f:
            os.fchmod(f.fileno(), 0o600)
            if sample.jpeg is not None:
                f.write(sample.jpeg)
            else:
                image = sample.frame.image
                if not isinstance(image, Image.Image):
                    image = image.to_image()
                image.save(f, format="JPEG", quality=95)
        return path.name

    def _save(self, event, sample):
        try:
            self.directory.mkdir(mode=0o700, parents=True, exist_ok=True)
            event.update(image=None, pts_us=None, decoded_ns=None)
            if sample is not None:
                event.update(pts_us=sample.pts_us, decoded_ns=sample.decoded_ns,
                             image_source="selected_jpeg" if sample.jpeg is not None else "decoded_frame")
                if event["frame_age_ms"] is None and event.get("estimated_phone_us") is not None:
                    event.update(frame_age_ms=(event["estimated_phone_us"]-sample.pts_us)/1000,
                                 age_basis="estimated_at_rejection")
                try:
                    event["image"] = self._image(sample)
                except Exception:
                    logging.exception("Could not save rejected video image")
            # A cold-start rejection can precede the stream itself. Only the
            # diagnostic worker waits for startup, and task close releases it.
            if not self.stream.done():
                self.ready.wait()
            if self.stream.done() and (stream := self.stream.result()):
                self.window = stream.window
            event["next_after_rejection"] = self._next(self.window, event["rejected_ns"])
            event["next_after_read_start"] = self._next(self.window, event["read_start_ns"])
            event["observed_until_ns"] = self.end_ns or time.monotonic_ns()
            with (self.directory/"events.jsonl").open("a", encoding="utf-8") as f:
                os.fchmod(f.fileno(), 0o600)
                f.write(json.dumps(event, ensure_ascii=False, allow_nan=False)+"\n")
        except Exception:
            logging.exception("Could not record video rejection")
