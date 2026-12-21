"""Batch-scoped scrcpy feed with optional same-frame OCR. No phone controls on the video channel."""
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from io import BytesIO
import json
import logging
from multiprocessing.connection import Connection, Pipe
import os
import struct
import threading
import time
import uuid

from PIL import Image

from ..common.images import screenshot_size
from .video_observation import NoMatch, ScrcpyStream
from .video_jpeg import YuvJpegEncoder
from .video_ocr import VideoOCR, recognize_screenshot
from .video_diagnostics import RejectionLog, Sample


# One private inherited descriptor per executor. Never pickle messages or expose a port.
FD_ENV = "MULTIAGENTS_VIDEO_FD"
_REQUEST = struct.Struct(">cQIIII")  # configure, probe PTS, read JPEG, confirm static image, or one-shot
_HEADER = struct.Struct(">Qd?I")  # PTS, encode milliseconds, YUV encoder, OCR JSON length
_CONFIRMED = struct.Struct(">QQIdd?")  # sequence, phone time, rotation, query ms, JPEG wait, advanced
NO_NEW_FRAME = "no new frame since action"
MAX_AGE_MS = 200
CAPTURE_WAIT_S = .120  # bounded by the capture confirmation budget and IPC timeout
# Start phone validation early. Continuous mode leaves JPEG selection until take().
LEAD_SECONDS = .040


def _packet(image, yuv=False, prefix=b''):
    pts, elapsed, jpeg = image[:3]
    text = json.dumps(image[3], ensure_ascii=False).encode() if len(image) > 3 else b''
    return _HEADER.pack(pts, elapsed, yuv, len(text)) + text + prefix + jpeg


class RejectedFrame(NoMatch):
    def __init__(self, reason, receipt):
        super().__init__(reason)
        self.receipt = receipt


def _jpeg(frame, width, height):
    start = time.monotonic()
    buf = BytesIO()
    image = frame.image if isinstance(frame.image, Image.Image) else frame.image.to_image()
    image.resize((width, height), Image.Resampling.BILINEAR).save(
        buf, format="JPEG", quality=95)
    return frame.pts_us, (time.monotonic()-start)*1000, buf.getvalue()


class VideoFeed:
    """Start once, in parallel with task setup. A cold or broken feed never blocks a read."""
    def __init__(self, adb, connection, *, max_fps=30, bit_rate=2_000_000, yuv_jpeg=False,
                 capture_signal=False, video_ocr=False, click_luma=False):
        self.settings = dict(max_fps=max_fps, bit_rate=bit_rate, yuv_jpeg=yuv_jpeg)
        if capture_signal:
            self.settings["capture_signal"] = True
        if video_ocr:
            self.settings["video_ocr"] = True
        if click_luma:
            self.settings["click_luma"] = True
        self._ocr = None
        self._ocr_lock = threading.Lock()
        self._ocr_ready = threading.Event()
        self.last_yuv = False
        self.serial = connection["serial"]
        self._target = self._cached = self._encoder = None
        self.diagnostics = None
        self._relay_stalled = False
        self._stop = threading.Event()
        self._pool = ThreadPoolExecutor(max_workers=2 if video_ocr else 1, thread_name_prefix="video-feed")
        self._stream = self._pool.submit(self._start, adb, connection)
        if video_ocr:
            self._pool.submit(self._warm_ocr)

    def _warm_ocr(self):
        worker = None
        try:
            worker = VideoOCR()
            if not worker.ready(self._stop):
                return
            # Fallback OCR remains usable even when the stream failed to start.
            self._ocr, worker = worker, None
            self._ocr_ready.set()
            stream = self._stream.result()
            if stream and not self._stop.is_set():
                with stream.window.condition:
                    # Revisit an unchanged frame that arrived during warmup.
                    stream.window.condition.notify_all()
        except Exception:
            logging.exception("Video OCR unavailable, continuing with JPEG only")
        finally:
            self._ocr_ready.set()
            if worker:
                worker.close()

    def _recognize(self, worker, frame, size):
        # The video encoder and a fallback RPC share one GPU input slot.
        with self._ocr_lock:
            if worker is None or worker is not self._ocr:
                raise NoMatch("OCR worker unavailable")
            return worker.recognize(frame, size)

    def screenshot_ocr(self, data):
        if not self.settings.get("video_ocr") or not self._ocr_ready.wait(.5):
            raise NoMatch("screenshot OCR not ready")
        with self._ocr_lock:
            if not self._ocr:
                raise NoMatch("screenshot OCR unavailable")
            return recognize_screenshot(self._ocr, data)

    def _start(self, adb, connection):
        start = time.monotonic()
        try:
            options = dict(self.settings)
            ocr = options.pop('video_ocr', False)
            options.pop('click_luma', None)
            options['keep_yuv'] = options.pop('yuv_jpeg') or ocr
            stream = ScrcpyStream(adb, connection, capacity=3, **options)
        except Exception as exc:
            logging.warning("Image stream unavailable: %s", exc)
            return None
        logging.info("Video cold start %.1f ms, scrcpy settings %s", (time.monotonic()-start)*1000,
                     self.settings)
        return stream

    def failed(self):
        if self._relay_stalled:
            return True
        if not self._stream.done():
            return False
        stream = self._stream.result()
        return not stream or bool(stream.window.failure)

    def configure(self, width, height, screen_w, screen_h):
        # A batch has one executor at a time. Use the phone's actual geometry,
        # not scrcpy's slightly different grid rounding, for the target size.
        target = (width, height, screen_w, screen_h)
        self._target = target
        if self._encoder is None:
            self._encoder = self._pool.submit(self._encode_loop)
        if self._stream.done() and (stream := self._stream.result()):
            with stream.window.condition:
                stream.window.condition.notify_all()

    def wait_prepared(self, timeout=5.0):
        """Warm a benchmark before dispatch. Never reserve a frame for a later read."""
        deadline = time.monotonic() + timeout
        try:
            stream = self._stream.result(timeout=timeout)
        except TimeoutError:
            return False
        if not stream or not self._target:
            return False
        if self.settings.get("video_ocr"):
            if not self._ocr_ready.wait(max(0, deadline - time.monotonic())):
                return False
        window = stream.window

        def ready():
            cached = self._cached
            return bool(cached and cached[0] == window.generation and cached[1] == self._target
                        and (self._ocr is None or len(cached[3]) > 3))

        with window.condition:
            window.condition.wait_for(lambda: ready() or window.failure or self._stop.is_set(),
                                      timeout=max(0, deadline - time.monotonic()))
            return ready() and not window.failure and not self._stop.is_set()

    def _encode_loop(self):
        stream = self._stream.result()
        if not stream:
            return
        window = stream.window
        previous = None
        encoder = None
        try:
            if self.settings['yuv_jpeg']:
                try:
                    encoder = YuvJpegEncoder()
                except (ImportError, OSError, AttributeError, RuntimeError) as exc:
                    logging.warning("YUV encoder unavailable, using RGB JPEG: %s", exc)
            while True:
                with window.condition:
                    window.condition.wait_for(lambda: self._stop.is_set() or window.failure or
                        (window.frames and (window.frames[-1].decoded_ns, self._target, self._ocr) != previous))
                    if self._stop.is_set() or window.failure:
                        return
                    frame, generation, target = window.frames[-1], window.generation, self._target
                    worker = self._ocr
                    previous = (frame.decoded_ns, target, worker)
                # Never hold the decoder lock during resize/encode. Skip intermediate
                # arrivals if the encoder falls behind, keeping only one finished JPEG.
                if not self._matches(frame, *target[2:]):
                    continue
                # Both branches own the same immutable frame. At most one inference is
                # outstanding. If arrivals outpace it, the next iteration picks the newest.
                job = self._pool.submit(self._recognize, worker, frame, target[:2]) if worker else None
                if encoder is not None:
                    start = time.monotonic()
                    try:
                        data = encoder.encode(frame.image, *target[:2])
                        encoded = (frame.pts_us, (time.monotonic()-start)*1000, data)
                    except Exception:
                        logging.exception("YUV encode failed, switching this stream to RGB JPEG")
                        encoder.close()
                        encoder = None
                if encoder is None:
                    encoded = _jpeg(frame, *target[:2])
                if job is not None:
                    try:
                        ocr = job.result()
                        if (ocr['frame_pts_us'] != frame.pts_us or tuple(ocr['frame_size']) != frame.size
                                or tuple(ocr['screenshot_size']) != target[:2]):
                            raise ValueError("Mismatched video OCR result")
                        ocr['ready_ms'] = (time.monotonic_ns() - frame.decoded_ns) / 1e6
                        if self.settings.get('click_luma'):
                            from .video_click import encode_luma
                            ocr['_luma'] = encode_luma(frame.image)
                        encoded = (*encoded, ocr)
                    except Exception:
                        logging.exception("Disabling failed video OCR worker, continuing with JPEG only")
                        with self._ocr_lock:
                            self._ocr = None
                            worker.close()
                        previous = (frame.decoded_ns, target, None)
                with window.condition:
                    if generation == window.generation and target == self._target:
                        self._cached = (generation, target, frame.decoded_ns, encoded, encoder is not None)
                        window.condition.notify_all()
        except Exception as exc:
            if self._stop.is_set():
                return
            logging.exception("Background JPEG encoder stopped")
            window.fail("video JPEG encoder failed: " + type(exc).__name__)
        finally:
            if encoder is not None:
                encoder.close()

    @staticmethod
    def _matches(frame, screen_w, screen_h):
        w, h = frame.size
        return abs(w * screen_h / (h * screen_w) - 1) <= .02

    def latest(self, since_ns, width, height, screen_w, screen_h, on_select=None, *, mode=b'L'):
        log = self.diagnostics
        stage = 'probe' if mode == b'P' else 'read'
        if log:
            log.samples.pop(stage, None)
        if not self._stream.done():
            raise NoMatch("video starting")
        stream = self._stream.result()
        if not stream or self._stop.is_set():
            raise NoMatch("video unavailable")
        window = stream.window
        with window.condition:
            frame = window.latest(window.epoch, timeout=0)
            if log and mode != b'L':
                log.samples[stage] = Sample(frame.pts_us, frame.decoded_ns, frame=frame)
            if frame.decoded_ns < since_ns:
                raise NoMatch(NO_NEW_FRAME)
            if not self._matches(frame, screen_w, screen_h):
                raise NoMatch("video geometry changed")
            if mode == b'P':
                return frame.pts_us, (time.monotonic_ns() - frame.decoded_ns)/1e6, b''
            if mode == b'J':
                cached = self._cached
                if (not cached or cached[0] != window.generation
                        or cached[1] != (width, height, screen_w, screen_h)
                        or cached[2] < since_ns):
                    raise NoMatch("no current JPEG")
                self.last_yuv = cached[4]
                if log:
                    log.samples[stage] = Sample(cached[3][0], cached[2], jpeg=cached[3][2])
                return cached[3]
        if on_select:
            on_select(frame.pts_us)
        return _jpeg(frame, width, height)

    def clock_sample(self):
        """Clock calibration is independent of which JPEG has finished encoding."""
        if not self.settings.get("capture_signal") or not self._stream.done() or self.failed():
            raise NoMatch("capture signal unavailable")
        return self._stream.result().capture_status()

    def confirm(self, task_ns, width, height, screen_w, screen_h):
        """Only the exact JPEG paired to the latest SurfaceTexture input is eligible."""
        if not self.settings.get('capture_signal') or not self._stream.done():
            raise NoMatch("capture signal unavailable")
        stream = self._stream.result()
        if not stream or self._stop.is_set():
            raise NoMatch("video unavailable")
        window = stream.window
        target = (width, height, screen_w, screen_h)
        with window.condition:
            frame = window.latest(window.epoch, timeout=0)
            generation = window.generation
            if frame.decoded_ns < task_ns:
                raise NoMatch("capture predates task")
        deadline = time.monotonic() + MAX_AGE_MS / 1000
        status = stream.capture_status()
        if (status['width'], status['height']) != (screen_w, screen_h):
            raise NoMatch("capture geometry changed")
        pts = status['capture_pts_us']
        start = time.monotonic()
        with window.condition:
            if pts < window.latest(window.epoch, timeout=0).pts_us:
                raise NoMatch("capture signal behind decoder")
            # The signal can overtake the H.264 decoder or the JPEG/OCR worker.
            # Wait on the existing producer, without blocking decoding or polling.
            def ready():
                cached = self._cached
                return (window.failure or generation != window.generation or self._stop.is_set()
                        or (cached and cached[0] == generation and cached[1] == target
                            and cached[2] >= frame.decoded_ns and cached[3][0] >= pts))

            remaining = min(CAPTURE_WAIT_S, max(0, deadline - time.monotonic()))
            if not window.condition.wait_for(ready, timeout=remaining):
                raise NoMatch("capture JPEG wait timed out")
            if window.failure or generation != window.generation or self._stop.is_set():
                raise NoMatch(window.failure or "capture generation changed")
            cached = self._cached
            latest = window.latest(window.epoch, timeout=0)
            if cached[3][0] != pts or cached[2] != latest.decoded_ns or latest.pts_us != pts:
                raise NoMatch("capture advanced beyond cached JPEG")
            status = dict(status, capture_advanced=pts > frame.pts_us,
                          capture_wait_ms=(time.monotonic()-start)*1000)
            self.last_yuv = cached[4]
            return cached[3], status

    def _serve(self, pipe):
        try:
            with pipe:
                while True:
                    request = pipe.recv_bytes(16*1024*1024 + 1)
                    if request[:1] == b'A' and hasattr(self, 'direct_request'):
                        try:
                            reply = self.direct_request(json.loads(request[1:]))
                        except Exception as exc:
                            reply = dict(fatal=type(exc).__name__ + ': direct session unavailable')
                        pipe.send_bytes(json.dumps(reply).encode())
                        continue
                    if request[:1] == b'O':
                        try:
                            result = self.screenshot_ocr(request[1:])
                            pipe.send_bytes(json.dumps(result, ensure_ascii=False).encode())
                        except Exception as exc:
                            pipe.send_bytes(json.dumps(dict(error=str(exc)[:200])).encode())
                        continue
                    if request[:1] == b'D':
                        # One-way metadata only. The child never chooses a file path.
                        if self.diagnostics:
                            self.diagnostics.record(json.loads(request[1:]))
                        continue
                    try:
                        if request == b"T":
                            sample = self.clock_sample()
                            pipe.send_bytes(_HEADER.pack(sample["confirmed_us"], sample["signal_ms"], False, 0))
                            continue
                        mode, since, width, height, screen_w, screen_h = _REQUEST.unpack(request)
                        if not (0 < width*height <= 4096*4096 and screen_w and screen_h):
                            raise NoMatch("bad frame size")
                        if mode == b'C':
                            self.configure(width, height, screen_w, screen_h)
                            pipe.send_bytes(_HEADER.pack(1, 0, False, 0))
                            continue
                        if mode == b'S':
                            image, status = self.confirm(since, width, height, screen_w, screen_h)
                            meta = _CONFIRMED.pack(status['capture_sequence'], status['confirmed_us'],
                                                   status['rotation'], status['signal_ms'],
                                                   status['capture_wait_ms'], status['capture_advanced'])
                            pipe.send_bytes(_packet(image, self.last_yuv, meta))
                            continue
                        if mode not in (b'P', b'J', b'L'):
                            raise NoMatch("invalid feed request")
                        # Only one-shot encoding needs a separate PTS header.
                        image = self.latest(since, width, height, screen_w, screen_h,
                            on_select=lambda pts: pipe.send_bytes(_HEADER.pack(pts, 0, False, 0)), mode=mode)
                        pipe.send_bytes(_packet(image, mode == b'J' and self.last_yuv))
                    except NoMatch as exc:
                        pipe.send_bytes(_HEADER.pack(0, 0, False, 0) + str(exc).encode())
        except (OSError, EOFError, struct.error):
            return

    def enable_diagnostics(self, directory):
        if self.diagnostics is None:
            self.diagnostics = RejectionLog(directory, self._stream)

    @contextmanager
    def executor_fd(self, directory=None):
        if directory is not None:
            self.enable_diagnostics(directory)
        parent, child = Pipe()
        worker = threading.Thread(target=self._serve, args=(parent,), daemon=True)
        worker.start()
        try:
            with child:
                yield child.fileno()
        finally:
            # During voice cancellation the previous phone action can still
            # be awaiting an acknowledgement (notably a keyboard switch).
            worker.join(timeout=13 if getattr(self, "await_action_ack", False) else 1)
            if worker.is_alive():
                # A previous worker might still have an in-flight phone action.
                self._relay_stalled = True
            if self.diagnostics:
                self.diagnostics.close()
                self.diagnostics = None

    def report(self, event):
        if self.diagnostics:
            self.diagnostics.record(event)

    def close(self):
        self._stop.set()
        if self.diagnostics:
            self.diagnostics.close()
            self.diagnostics = None
        if self._stream.done() and (stream := self._stream.result()):
            with stream.window.condition:
                stream.window.condition.notify_all()
        self._pool.shutdown(wait=True)
        if self._ocr:
            self._ocr.close()
            self._ocr = None
        self._cached = None
        stream = self._stream.result()
        if stream:
            stream.close()


class FeedClient:
    def __init__(self, fd):
        self.pipe = Connection(fd)
        self.last_yuv = False

    def direct_request(self, request):
        self.pipe.send_bytes(b'A' + json.dumps(request,ensure_ascii=False).encode())
        if not self.pipe.poll(15):
            self.close()
            raise TimeoutError("No phone acknowledgement. Action was not replayed.")
        return json.loads(self.pipe.recv_bytes(1024*1024))

    def configure(self, *size):
        self.pipe.send_bytes(_REQUEST.pack(b'C', 0, *size))
        self._read()

    def report(self, event):
        self.pipe.send_bytes(b'D' + json.dumps(event).encode())

    def screenshot_ocr(self, data):
        self.pipe.send_bytes(b'O' + data)
        if not self.pipe.poll(1.25):
            self.close()
            raise NoMatch("screenshot OCR timed out")
        reply = json.loads(self.pipe.recv_bytes(2*1024*1024))
        if 'error' in reply:
            raise NoMatch(reply['error'])
        return reply

    def clock_sample(self):
        self.pipe.send_bytes(b"T")
        now, elapsed, _ = self._read()
        return dict(confirmed_us=now, signal_ms=elapsed)

    def confirm(self, task_ns, *size):
        self.pipe.send_bytes(_REQUEST.pack(b'S', task_ns, *size))
        image = self._read()
        pts, elapsed, data = image[:3]
        seq, now, rotation, ms, wait, advanced = _CONFIRMED.unpack_from(data)
        return (pts, elapsed, data[_CONFIRMED.size:], *image[3:]), dict(
            capture_sequence=seq, capture_pts_us=pts, confirmed_us=now,
            rotation=rotation, signal_ms=ms, width=size[2], height=size[3],
            capture_wait_ms=wait, capture_advanced=advanced)

    def latest(self, since_ns, width, height, screen_w, screen_h, on_select=None, *, mode=b'L'):
        self.pipe.send_bytes(_REQUEST.pack(mode, since_ns, width, height, screen_w, screen_h))
        if mode != b'L':
            return self._read()
        pts, _, _ = self._read()
        if on_select:
            on_select(pts)
        second, elapsed, data = self._read()
        if second != pts:
            self.close()
            raise NoMatch("mismatched video response")
        return pts, elapsed, data

    def _read(self):
        if not self.pipe.poll(.25):
            self.close()
            raise NoMatch("video feed timed out")
        try:
            payload = self.pipe.recv_bytes(16*1024*1024)
        except EOFError as exc:
            raise NoMatch("video feed closed") from exc
        pts, elapsed, self.last_yuv, length = _HEADER.unpack_from(payload)
        if not pts:
            raise NoMatch(payload[_HEADER.size:].decode())
        end = _HEADER.size + length
        if end > len(payload):
            raise NoMatch("truncated video OCR")
        if length:
            return pts, elapsed, payload[end:], json.loads(payload[_HEADER.size:end])
        return pts, elapsed, payload[end:]

    def close(self):
        self.pipe.close()


class ImagePrefetch:
    """One pending validated JPEG. The action socket is idle until the next observation."""
    def __init__(self, transport, config, geometry, *, source=None):
        self.transport = transport
        self.config = config
        self.geometry = geometry
        self.since_ns = time.monotonic_ns()
        self._task_ns = self.since_ns
        self._last_take_epoch = None
        self.last_observation = None
        self.epoch = 0
        self.pending = None
        self._cancel = threading.Event()
        self._worker = ThreadPoolExecutor(max_workers=2, thread_name_prefix="image-prefetch")
        if source is not None:
            self.source = source
        elif FD_ENV in os.environ:
            self.source = FeedClient(int(os.environ.pop(FD_ENV)))
        else:
            self.source = VideoFeed(config.adb_path, transport.connection,
                                    max_fps=config.video_max_fps, bit_rate=config.video_bit_rate,
                                    yuv_jpeg=config.video_yuv_jpeg, capture_signal=config.video_capture_signal,
                                    video_ocr=config.video_ocr,
                                    click_luma=bool(config.video_retry_window_ms and config.video_ocr))

        self.continuous = config.video_continuous_jpeg
        self.last_diagnostics = {}
        self._probe_error = None
        self._read_started = False
        self._clock_offset_us = (geometry or {}).get('clock_offset_us')
        if self.continuous and isinstance(self.source, VideoFeed):
            self.source.enable_diagnostics(config.work_dir)
        if self.continuous and geometry:
            try:
                self.source.configure(*self._dimensions())
            except Exception:
                self.close()
                raise

        if self.continuous and geometry and config.video_retry_window_ms and self._clock_offset_us is None:
            # Older bridges omit phone_now_us. Calibrate during setup so that
            # selecting a candidate never waits on a phone validation RPC.
            try:
                self._calibrate(self.source.clock_sample())
            except (NoMatch, OSError, ValueError, KeyError):
                pass  # The first reference check will confirm if still uncalibrated.

    def _calibrate(self, status):
        self._clock_offset_us = (status['confirmed_us'] - time.monotonic()*1e6
                                 + status['signal_ms']*500 + status.get('capture_wait_ms', 0)*1000)

    def _dimensions(self):
        original = self.geometry['width'], self.geometry['height']
        size = screenshot_size(*original, self.config.screenshot_max_pixels,
                               self.config.screenshot_resize_factor)
        return (*size, *original)

    def discard(self):
        # Join any in-flight validation before the same socket is used by another RPC.
        self._cancel.set()
        if self.pending is not None:
            self.pending.exception()
            self.pending = None
        self._cancel.clear()
        self._probe_error = None
        self.epoch += 1
        self.since_ns = time.monotonic_ns()

    def schedule(self, seconds):
        if self.pending is not None:
            raise RuntimeError("Outstanding image prefetch")
        target = time.monotonic() + max(0, seconds - LEAD_SECONDS)
        self.pending = self._worker.submit(self._prepare, target)

    def _validate(self, pts):
        if self._cancel.is_set():
            raise NoMatch("action changed")
        g = self.geometry
        sent = time.monotonic()
        from ..device.phone_device import PhoneActionError
        try:
            receipt = self.transport.request(kind='video_image', pts_us=pts, monitor=False,
                                             report_rejection=True,
                                             width=g['width'], height=g['height'], rotation=g['rotation'])
        except PhoneActionError as exc:
            # Older phone services use one exception for all three clock checks.
            if str(exc) != "java.io.IOException: Stale video image":
                raise
            raise RejectedFrame(str(exc), {}) from exc
        end = time.monotonic()
        self._clock_offset_us = pts + receipt['frame_age_ms']*1000 - (sent+end)*500000
        if receipt.get('rejected'):
            raise RejectedFrame(receipt['rejected'], receipt)
        if pts < receipt['floor_us'] or receipt['frame_age_ms'] < 0:
            raise RejectedFrame("stale video frame", receipt)
        if receipt['frame_age_ms'] > MAX_AGE_MS:
            raise RejectedFrame("too_old", receipt)
        return sent, end, receipt

    def _rejection(self, stage, exc, pts=None):
        receipt = getattr(exc, "receipt", {})
        rejected = time.monotonic_ns()
        return dict(stage=stage, reason=str(exc)[:240], rejected_ns=rejected,
                    checked_pts_us=pts, floor_us=receipt.get("floor_us"),
                    frame_age_ms=receipt.get("frame_age_ms"),
                    age_basis="phone_validation" if receipt else None,
                    estimated_phone_us=(None if self._clock_offset_us is None else
                                        round(rejected/1000 + self._clock_offset_us)))

    def _report(self, start_ns, errors, selected):
        if not errors:
            return
        key = uuid.uuid4().hex
        self.last_diagnostics = dict(video_event_id=key, probe_recovered=selected is not None,
                                     video_rejections=[e['reason'] for e in errors])
        if self._probe_error:
            self.last_diagnostics['probe_pts_us'] = self._probe_error['checked_pts_us']
        for error in errors:
            try:
                self.source.report(dict(error, video_event_id=key, action_epoch=self.epoch,
                                        since_ns=self.since_ns, read_start_ns=start_ns,
                                        selected_pts_us=selected))
            except Exception:
                logging.warning("Could not submit video diagnostics", exc_info=True)

    def _ensure_geometry(self):
        start = time.monotonic()
        if not self.geometry:
            self.geometry = self.transport.request(kind='video_geometry')
            if 'phone_now_us' in self.geometry:
                self._clock_offset_us = self.geometry['phone_now_us'] - (start+time.monotonic())*500000
            if self.continuous:
                self.source.configure(*self._dimensions())

    def take_candidate(self):
        """Read the newest prepared pair, irrespective of PTS relative to the action."""
        self.last_observation = None
        self.last_diagnostics = {}
        start = time.monotonic()
        self._ensure_geometry()
        dims = self._dimensions()
        try:
            image = self.source.latest(0, *dims, mode=b'J')
        except NoMatch as exc:
            if 'geometry' in str(exc):
                self.geometry = None
            raise
        pts, enc_ms, data = image[:3]
        now = time.monotonic()
        age = None if self._clock_offset_us is None else (now*1e6 + self._clock_offset_us - pts)/1000
        metrics = dict(source='scrcpy-h264', frame_codec='video_jpeg95', image_only=True,
                       action_epoch=self.epoch, frame_pts_us=pts, frame_age_ms=age,
                       frame_age_at_read_ms=age, video_candidate=True, continuous_jpeg=True,
                       width=dims[0], height=dims[1], original_width=dims[2], original_height=dims[3],
                       jpeg_bytes=len(data), encode_ms=enc_ms, roundtrip_ms=(now-start)*1000,
                       jpeg_encoder='turbojpeg_yuv' if self.source.last_yuv else 'pillow_rgb')
        self._attach_ocr(image, metrics)
        self._candidate = image
        return data, metrics

    def _comparison_pair(self):
        """Use the same freshness, geometry and static-frame rules for taps and swipes."""
        from .video_click import luma
        dims = self._dimensions()
        first = self._candidate
        second = self.source.latest(0, *dims, mode=b'J')
        age = (None if self._clock_offset_us is None else
               (time.monotonic()*1e6 + self._clock_offset_us - second[0])/1000)
        confirm = age is None or not -10 <= age <= 150
        static = False
        if confirm:
            second, status = self.source.confirm(0, *dims)
            age = (status['confirmed_us'] - second[0])/1000
            static = not status['capture_advanced']
            if (status['rotation'] != self.geometry['rotation'] or second[0] != status['capture_pts_us']
                    or age < 0 or (not static and age > MAX_AGE_MS)):
                raise NoMatch("invalid capture confirmation")
            if self._clock_offset_us is None:
                self._calibrate(status)
        if second[0] < first[0]:
            raise NoMatch("reference predates candidate")

        # OCR may become ready between reads. Compare like encodings even then.
        raw_pair = all(len(item) > 3 and item[3].get('_luma') for item in (first, second))

        def unpack(image):
            tree = image[3] if len(image) > 3 else {}
            if tree and (tree['frame_pts_us'] != image[0] or tuple(tree['screenshot_size']) != dims[:2]):
                raise NoMatch("misaligned reference OCR")
            return luma(image[2], tree['_luma'] if raw_pair else None, dims), tree

        old, tree = unpack(first)
        new, reference = unpack(second)
        metrics = dict(reference_pts_us=second[0], reference_age_ms=age,
                       confirmed=confirm, static_reuse=static)
        return old, new, tree, reference, metrics

    def check_click(self, point, previous):
        from .video_click import compare
        old, new, tree, reference, metrics = self._comparison_pair()
        return dict(compare(old, new, point, tree, reference, previous), **metrics)

    def check_terminal(self):
        return self.check_page("terminal")

    def check_page(self, kind):
        from .video_swipe import compare_page
        old, new, _, _, metrics = self._comparison_pair()
        return dict(compare_page(old, new, kind), candidate_pts_us=self._candidate[0], **metrics)

    def check_swipe(self, start, end):
        from .video_swipe import compare_swipe
        old, new, _, _, metrics = self._comparison_pair()
        return dict(compare_swipe(old, new, start, end), candidate_pts_us=self._candidate[0], **metrics)

    def _prepare(self, target):
        if self._cancel.wait(max(0, target-time.monotonic())):
            raise NoMatch("cancelled image")
        start = time.monotonic()
        self._ensure_geometry()
        dimensions = self._dimensions()
        if self.continuous:
            # Only a timestamp crosses the pipe here. The JPEG is selected at read time.
            from ..device.phone_device import PhoneActionError
            pts = None
            try:
                pts, decoded_age, _ = self.source.latest(self.since_ns, *dimensions, mode=b'P')
                # Time already spent on the host is a lower bound on capture age.
                # Save a redundant RPC. Only a live signal can approve these pixels.
                if self.config.video_capture_signal and decoded_age > MAX_AGE_MS:
                    raise RejectedFrame("too_old", {})
                return (pts, 0., b''), self._validate(pts)
            except (NoMatch, PhoneActionError, OSError) as exc:
                self._probe_error = self._rejection("probe", exc, pts)
                if 'geometry' in str(exc) or self._cancel.is_set():
                    raise
                # A failed probe does not decide the outcome of the later read.
                return None
        validation = None

        def selected(pts):
            nonlocal validation
            validation = self._worker.submit(self._validate, pts)

        try:
            image = self.source.latest(self.since_ns, *dimensions, on_select=selected)
        finally:
            # Even a failed JPEG transfer must release the phone socket before fallback.
            if validation is not None:
                checked = validation.result()
        return image, checked, (time.monotonic()-start)*1000

    def _read_jpeg(self, probe):
        image = self.source.latest(self.since_ns, *self._dimensions(), mode=b'J')
        pts = image[0]
        if self._probe_error:
            rejected = self._probe_error["checked_pts_us"]
            if rejected is not None and pts <= rejected:
                raise NoMatch("no newer JPEG after rejected probe: " + self._probe_error["reason"])
        if probe:
            (reference, _, _), (sent, end, receipt) = probe
            # For image-only, monitor=False the phone checks floor <= PTS <= now,
            # age <= 200 ms, size and rotation. Its clock sample is PTS + age.
            # Reuse only within that exact interval, in the same action window.
            age = receipt['frame_age_ms'] + (reference - pts) / 1000
            if pts >= receipt['floor_us'] and 0 <= age <= MAX_AGE_MS:
                return image, (sent, end, dict(receipt, frame_age_ms=age)), True
        return image, self._validate(pts), False

    def _attach_ocr(self, image, metrics):
        if not self.config.video_ocr:
            return
        if len(image) == 3:
            metrics['ocr_status'] = 'unavailable'
            return
        ocr = image[3]
        if (ocr['frame_pts_us'] != metrics['frame_pts_us'] or
                ocr['screenshot_size'] != [metrics['width'], metrics['height']]):
            raise NoMatch("misaligned video OCR")
        # Keep the prepared plane on this frame only. The OCR text and saved
        # session metrics must never carry the thumbnail into model history.
        if ocr.get('_luma'):
            metrics['click_luma'] = ocr['_luma']
        metrics.update(ocr_status='completed' if ocr['lines'] else 'empty', ocr_ms=ocr['ocr_ms'],
                       ocr_lines=ocr['lines'], ocr_frame_size=ocr['frame_size'], ocr_ready_ms=ocr['ready_ms'],
                       ocr_frame_pts_us=ocr['frame_pts_us'], image_only=not ocr['lines'])
        if ocr['lines']:
            self.last_observation = {k: v for k, v in ocr.items() if k != "_luma"}

    def _confirmed_image(self, start_ns, reason):
        dims = self._dimensions()
        try:
            # Only the first read may adopt an already-running feed's desktop.
            # It still needs live confirmation of the exact PTS, generation and display.
            first = self.epoch == 0 and self._last_take_epoch is None
            image, status = self.source.confirm(0 if first else self._task_ns, *dims)
            pts, encode_ms, data = image[:3]
            if status['rotation'] != self.geometry['rotation']:
                raise NoMatch("capture geometry changed")
        except NoMatch as exc:
            if 'geometry' in str(exc):
                self.geometry = None
            raise
        elapsed = (time.monotonic_ns() - start_ns) / 1e6
        age = (status['confirmed_us'] - pts) / 1000
        if pts != status['capture_pts_us'] or elapsed > MAX_AGE_MS or age < 0:
            raise NoMatch("expired capture confirmation")
        if (reason == "java.io.IOException: Stale video image" and age <= MAX_AGE_MS
                and pts == (self._probe_error or {}).get('checked_pts_us', pts)):
            raise NoMatch("unclassified phone frame rejection")
        if status.get('capture_advanced') and age > MAX_AGE_MS:
            raise NoMatch("late capture already expired")
        # Keep the original PTS and frame age. Explicit waits use the age of
        # the observation confirmation, never the age of the unchanged pixels.
        confirmation_age = status['signal_ms']/2 + status.get('capture_wait_ms', 0)
        metrics = dict(status, source="scrcpy-h264", frame_codec="video_jpeg95", image_only=True,
                       action_epoch=self.epoch, frame_pts_us=pts, frame_age_ms=age,
                       frame_age_at_read_ms=age + confirmation_age,
                       confirmation_age_ms=confirmation_age, static_reuse=not status.get('capture_advanced'),
                       capture_recovery=reason, initial_confirmation=first,
                       width=dims[0], height=dims[1], original_width=dims[2], original_height=dims[3],
                       jpeg_bytes=len(data), encode_ms=encode_ms, continuous_jpeg=True,
                       validation_reused=False, prefetch_ready=False, roundtrip_ms=elapsed,
                       jpeg_encoder='turbojpeg_yuv' if self.source.last_yuv else 'pillow_rgb')
        self._attach_ocr(image, metrics)
        return data, metrics

    def take(self, *, previous_pts=None):
        self.last_observation = None
        self.last_diagnostics = {}
        self._read_started = False
        start_ns = time.monotonic_ns()
        try:
            try:
                data, metrics = self._take()
            except NoMatch as exc:
                reason = str(exc)
                if reason.startswith("no newer JPEG after rejected probe: "):
                    reason = self._probe_error["reason"]
                # A review return can advance the video without a physical action.
                # Within the same epoch require strictly newer pixels, even on confirmation.
                same_epoch = self.epoch == self._last_take_epoch
                candidate = (self._probe_error or {}).get("checked_pts_us")
                if (not self.config.video_capture_signal or not self._read_started
                        or (same_epoch and (previous_pts is None or candidate is None or candidate <= previous_pts))
                        or reason not in (NO_NEW_FRAME, "no current JPEG", "too_old",
                                          "expired prepared frame", "java.io.IOException: Stale video image")):
                    raise
                data, metrics = self._confirmed_image(start_ns, reason)
            # Parameter retries have no gesture to advance the action epoch.
            if previous_pts is not None and (metrics['frame_pts_us'] < previous_pts or
                    (metrics['frame_pts_us'] == previous_pts and
                     (self.epoch == self._last_take_epoch or not metrics.get('static_reuse')))):
                raise NoMatch("no newer video frame since last observation")
        except Exception as exc:
            self.last_observation = None
            if self.continuous:
                errors = [self._probe_error] if self._probe_error else []
                if self._read_started:
                    errors.append(self._rejection("read", exc))
                elif not errors:
                    # Failed before selecting any candidate (e.g. geometry RPC).
                    errors.append(self._rejection("setup", exc))
                self._report(start_ns, errors, None)
            raise
        else:
            if self._probe_error:
                self._report(start_ns, [self._probe_error], metrics['frame_pts_us'])
                metrics.update(self.last_diagnostics)
            return data, metrics
        finally:
            self._last_take_epoch = self.epoch
            self._probe_error = None

    def _take(self):
        start = time.monotonic()
        job, self.pending = self.pending, None
        ready = job is not None and job.done()
        reused = False
        try:
            prepared = job.result() if job else self._prepare(start)
            if self.continuous:
                self._read_started = True
                image, checked, reused = self._read_jpeg(prepared)
                prepare_ms = (checked[1] - checked[0]) * 1000
            else:
                image, checked, prepare_ms = prepared
            pts, encode_ms, data = image[:3]
            sent, end, receipt = checked
        except NoMatch as exc:
            if 'geometry' in str(exc):
                self.geometry = None
            raise
        except Exception:
            self.geometry = None
            raise
        now = time.monotonic()
        # Device timestamp is between RPC send and receipt. Reject on the upper
        # bound, but use the midpoint estimate for the model's explicit wait.
        age = receipt['frame_age_ms']
        if age + (now-sent)*1000 > MAX_AGE_MS:
            raise RejectedFrame("expired prepared frame", receipt)
        width, height, screen_w, screen_h = self._dimensions()
        metrics = dict(source="scrcpy-h264", frame_codec="video_jpeg95", image_only=True,
                       action_epoch=self.epoch, frame_pts_us=pts, action_floor_us=receipt['floor_us'],
                       width=width, height=height, original_width=screen_w, original_height=screen_h,
                       jpeg_bytes=len(data), encode_ms=encode_ms, frame_age_ms=age,
                       commit_ms=(end-sent)*1000, prepare_ms=prepare_ms)
        if self.continuous:
            metrics.update(continuous_jpeg=True, validation_reused=reused,
                           jpeg_encoder='turbojpeg_yuv' if self.source.last_yuv else 'pillow_rgb',
                           probe_pts_us=prepared[0][0] if prepared else None)
        metrics.update(prefetched=job is not None, prefetch_ready=ready and (not self.continuous or reused),
                       frame_age_at_read_ms=age+(now-(sent+end)/2)*1000,
                       roundtrip_ms=(now-start)*1000)
        self._attach_ocr(image, metrics)
        return data, metrics

    def close(self):
        self.discard()
        self._worker.shutdown(wait=True)
        self.source.close()
