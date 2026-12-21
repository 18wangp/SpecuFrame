"""Persistent ADB transport with negotiated, length-prefixed screenshot payloads."""
import fcntl
import base64
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from io import BytesIO
import json
import logging
import os
import re
from pathlib import Path
import socket
import time
import uuid
from PIL import Image

from .device import AdbTools, invalid_open_result, ambiguous_open_result
from .page_wait import PageWaiter
from .phone_glide import Glide
from .launchers import LauncherCatalog, adb_catalog
from .packages import NAME_PACKAGE_DICT, PACKAGES_NAME_DICT, normalize_package_name
from ..common.images import screenshot_size
from .node_timing import summarize_node_timing

DEFAULT_CONNECTION = Path(os.getenv("SPECUFRAME_PHONE_DIR", Path.home()/".local/share/specuframe/phone")) / "runtime/connection.json"


class PhoneActionError(RuntimeError):
    pass


class ActionSocket:
    def __init__(self, connection, timeout=25):
        self.connection = connection
        self.timeout = timeout
        self.sock = self.reader = None

    def close(self):
        if self.reader:
            self.reader.close()
        if self.sock:
            self.sock.close()
        self.sock = self.reader = None

    def _connect(self):
        if self.connection.get("transport") == "adb-smart-socket":
            address = self.connection["adb_server"].removeprefix("tcp:")
            host, port = address.rsplit(":", 1)
            self.sock = socket.create_connection((host, int(port)), timeout=self.timeout)
            self.reader = self.sock.makefile("rb")
            for service in ("host:transport:" + self.connection["serial"],
                            "localabstract:multiagents-actions-v1"):
                payload = service.encode()
                self.sock.sendall(f"{len(payload):04x}".encode() + payload)
                status = self.reader.read(4)
                if status != b"OKAY":
                    raise ConnectionError("ADB persistent transport unavailable: " + repr(status))
        else:
            self.sock = socket.create_connection(("127.0.0.1", self.connection["port"]), timeout=self.timeout)
            self.reader = self.sock.makefile("rb")

    def request(self, **request):
        wire = json.dumps(dict(request, auth=self.connection["auth"]), ensure_ascii=False).encode()+b"\n"
        setup_ms = 0.0
        try:
            if self.sock is None:
                start = time.monotonic()
                self._connect()
                setup_ms = (time.monotonic() - start) * 1000
            self.sock.sendall(wire)
            reply, header_at = self._read_reply()
            if reply["ok"]:
                return self._receive(request, reply["value"], header_at, setup_ms)
        except Exception:
            # Transport errors and failures after a split header can leave unread bytes.
            self.close()
            raise
        # A complete first-line error has no payload. The bridge continues reading
        # requests on this connection, including a screenshot after a stale frame.
        raise PhoneActionError(reply["error"])

    def _read_reply(self):
        # Legacy replies can include a full Base64 screenshot on this line.
        line = self.reader.readline(32*1024*1024)
        header_at = time.monotonic()
        if not line.endswith(b"\n"):
            raise ConnectionError("Truncated phone response")
        reply = json.loads(line)
        if not isinstance(reply, dict) or type(reply.get("ok")) is not bool:
            raise ConnectionError("Invalid phone response")
        if reply["ok"]:
            if not isinstance(reply.get("value"), dict):
                raise ConnectionError("Invalid phone response value")
        elif set(reply) != {"ok", "error"} or not isinstance(reply["error"], str):
            raise ConnectionError("Invalid phone error response")
        return reply, header_at

    def _receive(self, request, value, header_at, setup_ms):
        split = "early_frame_id" in value
        if split:
            expected = request.get("caller", {}).get("callId")
            if (request.get("kind") != "observe_race" or not request.get("early_frame")
                    or not expected or value["early_frame_id"] != expected
                    or set(value) != {"early_frame_id", "screenshot"}
                    or "binary_bytes" not in value["screenshot"]):
                raise ConnectionError("Unexpected early screenshot")
        if request.get("kind") in ("screenshot", "observe_race", "screenshot_probe"):
            frame = value["screenshot"] if request["kind"] == "observe_race" else value
            if "binary_bytes" in frame:
                size = frame["binary_bytes"]
                if (type(size) is not int or not 0 < size <= 32*1024*1024
                        or frame.get("frame_codec") not in ("png_binary", "jpeg95_binary", "rgba_binary")
                        or frame["frame_codec"] != request.get("frame_codec")):
                    raise ConnectionError("Invalid binary screenshot header")
                data = self.reader.read(size)
                if len(data) != size:
                    raise ConnectionError("Truncated binary screenshot")
                frame["_payload"] = data
            received = time.monotonic()
            frame["connection_setup_ms"] = setup_ms
            if "binary_bytes" in frame or request["kind"] == "observe_race":
                frame["binary_receive_ms"] = (received - header_at) * 1000
            if split:
                trailer, _ = self._read_reply()
                if not trailer["ok"]:
                    raise PhoneActionError(trailer["error"])
                tail = trailer["value"]
                if (set(tail) != {"early_frame_id", "observation"}
                        or tail["early_frame_id"] != expected or not isinstance(tail["observation"], dict)):
                    raise ConnectionError("Mismatched observation trailer")
                frame["text_tail_ms"] = (time.monotonic() - received) * 1000
                value = dict(screenshot=frame, observation=tail["observation"])
            if "capture_age_ms" in frame:
                # The phone reports frame age just before sending the header.
                # Include transfer and any remaining text wait without comparing clocks.
                finished = time.monotonic() if split else received
                frame["capture_age_ms"] += (finished - header_at) * 1000
        return value

    def execute(self, request_id, arguments, policy, *, kind="execute", caller=None, monitor_click=False, click_reference_id=None):
        recovered = False
        try:
            extra = {"caller": caller} if caller is not None else {}
            if monitor_click:
                extra.update(monitor_click=True, click_reference_id=click_reference_id)
            result = self.request(kind=kind, request_id=request_id, arguments=arguments, policy=policy, **extra)
        except (OSError, ValueError):
            # Query only: never resend an execute request after ambiguous delivery.
            self.close()
            recovered = True
            try:
                result = self.request(kind="query", request_id=request_id)
            except Exception as exc:
                raise PhoneActionError(f"Action outcome unknown ({request_id}); do not replay") from exc
        if result.get("request_id") != request_id or result.get("state") not in {"completed", "failed"}:
            raise PhoneActionError(f"Action outcome unresolved ({request_id}, {result.get('state')}); do not replay")
        return dict(result, recovered_by_query=recovered)


def frame_options(status: dict, codec: str) -> dict:
    """Negotiate the on-device codec before the first observation."""
    if codec == "jpeg95_binary" and not status.get("jpeg95_binary"):
        logging.warning("Phone bridge lacks JPEG Q95 support, using PNG")
        codec = "png_binary"
    return {"frame_codec": codec} if status.get("frame_codec_v1") else {}


class PhoneTools(AdbTools):
    """DSH actions; node taps use delivered cached bounds without extra tree reads."""
    handles_page_wait = True

    def __init__(self, config, *, transport=None, **kwargs):
        super().__init__(config.adb_path, config.device, **kwargs)
        self.config = config
        self.transport = transport
        self._phone_lock = None
        self._installed = None
        self.launchers = LauncherCatalog()
        self._glide = None
        self.last_screenshot = {}
        self._current_ui_screen = None
        self._native_started = False
        self._quiet_overlay = False
        self._frame_options = {}
        self._early_frame = False
        self._captured_at = None
        self._defer_post_action = False
        self._post_action_window = None
        self.last_post_action_timing = None
        # The two-frame change detector normally runs during settle(). Without
        # that window, its samples would compete with the next observation.
        self._monitor_actions = config.click_change_monitor and not config.model_page_wait
        self._wait_options = {"model_page_wait": True} if config.model_page_wait else {}
        self._video = None
        self._prefetch = None
        self._fallback_ocr = None
        self._video_error = None
        self._video_geometry = None
        self._native_session = uuid.uuid4().hex
        self._native_run = uuid.uuid4().hex
        # Only use the policy calculation, not the old file-based bridge.
        self._policy = PageWaiter(config, self, bridge=object())

    def preflight(self, *, video_source=None):
        super().preflight()
        if self._phone_lock is None:
            self._phone_lock = open(f"/tmp/dsh-python-transport-{self.device}.lock", "a")
            try:
                fcntl.flock(self._phone_lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except Exception:
                self.close()
                raise RuntimeError("Another controller owns this phone")
        if self.transport is None:
            path = Path(self.config.phone_connection)
            connection = json.loads(path.read_text())
            if connection["serial"] != self.device:
                raise RuntimeError("Phone connection serial does not match selected device")
            self.transport = ActionSocket(connection)
        if self.config.launcher_catalog:
            # Only the read-only ADB query runs off-thread. The bridge and all
            # actions continue to share the foreground transport.
            with ThreadPoolExecutor(max_workers=1, thread_name_prefix="launchers") as pool:
                inventory = pool.submit(adb_catalog, self)
                self._prepare_bridge(video_source)
                self.launchers = inventory.result()
        else:
            self._prepare_bridge(video_source)

    def _prepare_bridge(self, video_source):
        status = self._check_bridge()
        # Mark before requesting so even a lost acknowledgement is cleaned up.
        self._quiet_overlay = True
        self.transport.request(kind='control_overlay', quiet=True)
        if self.config.ui_tree_observation:
            self.transport.request(kind="dsh_initialize")
            self._native_started = True
        if self.config.swipe_gesture != "adb" and self._glide is None:
            self._glide = Glide(self.adb_path, self.device, mode=self.config.glide_mode)
        self._refresh_packages()
        self._prepare_video(status, video_source)

    def _check_bridge(self):
        status = self.transport.request(kind="status")
        self._frame_options = frame_options(status, self.config.frame_codec)
        self._early_frame = bool(self.config.early_frame and status.get("early_frame_v1")
                                 and self._frame_options.get("frame_codec", "").endswith("_binary"))
        if self.config.model_page_wait:
            if not status.get("model_page_wait_v1"):
                raise RuntimeError("Update the phone bridge for model-controlled page waits")
            self._frame_options.update(self._wait_options)
        if status.get("protocol") != 1 or status.get("observer", {}).get("connected") is not True:
            raise RuntimeError("Phone executor or accessibility service unavailable")
        if status.get("native", {}).get("implementation") != "dsh-native-actuator-eventclock":
            raise RuntimeError("Install/start the native DSH execution bridge before running tasks")
        if status.get("adb_swipe_wait") is not True:
            raise RuntimeError("Update phone bridge for ADB swipe with native event waiting")
        if status.get("focused_type_v1") is not True:
            raise RuntimeError("Update phone bridge for verified focused input")
        if status.get("phone_screenshot_resize") is not True:
            raise RuntimeError("Update phone bridge for on-device screenshot resizing")
        if self._monitor_actions and not status.get('click_change_monitor'):
            raise RuntimeError('Update phone bridge for click change feedback')
        if self._monitor_actions and not status.get('swipe_change_monitor'):
            raise RuntimeError('Update phone bridge for swipe change feedback')
        if status["observer"].get("local_ocr_enabled") is not False:
            raise RuntimeError("Phone executor must have OCR disabled")
        if self.config.ocr_fallback_observation and not status.get('observation_race'):
            raise RuntimeError('Update phone bridge for screenshot/tree/OCR observation racing')
        if self.config.ocr_fallback_observation and not status.get('observation_black_tree_fallback'):
            raise RuntimeError('Update phone bridge for black-screen UI-tree fallback')
        if self.config.ui_tree_observation:
            if not status.get("ui_tree_tools"):
                raise RuntimeError("Rebuild/start phone bridge with native UI-tree tools")
            if not status.get("cached_node_tap"):
                raise RuntimeError("Update phone bridge for cached node taps without pre/post tree reads")
        if not status.get('quiet_control_overlay'):
            raise RuntimeError('Update phone bridge for task-scoped quiet overlay mode')
        return status

    def _prepare_video(self, status, video_source):
        if self.config.video_observation and self._video is None and self._prefetch is None:
            try:
                from ..observation.video_observation import ScrcpyStream
                protocol = 'video_tree_v1' if self.config.ui_tree_observation else 'video_image_v1'
                if not status.get(protocol):
                    raise RuntimeError(f"{protocol} unavailable")
                if not self.config.ui_tree_observation:
                    sent = time.monotonic()
                    self._video_geometry = self.transport.request(kind='video_geometry')
                    if 'phone_now_us' in self._video_geometry:
                        self._video_geometry['clock_offset_us'] = (
                            self._video_geometry['phone_now_us'] - (sent + time.monotonic())*500000)
                if self.config.video_prefetch:
                    from ..observation.video_prefetch import ImagePrefetch
                    self._prefetch = ImagePrefetch(self.transport, self.config, self._video_geometry, source=video_source)
                else:
                    self._video = ScrcpyStream(self.adb_path, self.transport.connection,
                                               max_fps=self.config.video_max_fps,
                                               bit_rate=self.config.video_bit_rate)
                self._video_error = None
            except Exception as exc:
                self._video_error = f'{type(exc).__name__}: {exc}'
                logging.warning("Video unavailable, using screenshots: %s", self._video_error)

    def prepare_next(self, video_source):
        """Validate the idle connection before reset finishes. Never retry actions."""
        status = self._check_bridge()
        if self._glide is not None:
            self._glide.check()
        self._prepare_video(status, video_source)

    def task_device(self, config):
        """Borrow only batch resources. Action state, screen and session IDs start fresh."""
        task = type(self)(config, transport=self.transport)
        task._installed, task._glide = self._installed, self._glide
        task.launchers = self.launchers
        task._frame_options, task._early_frame = self._frame_options, self._early_frame
        task._video_geometry, task._video_error = self._video_geometry, self._video_error
        task._prefetch = self._prefetch
        if task._prefetch is not None:
            task._prefetch.config = config
        return task

    def release_task(self, task):
        try:
            if task is not None:
                self._installed = task._installed
                if task._fallback_ocr:
                    task._fallback_ocr.close()
        finally:
            if self._prefetch is not None:
                self._prefetch.close()
                self._prefetch = None

    def check_video_click(self, point, previous):
        return self._check_video_gesture("check_click", point, previous)

    def check_video_terminal(self):
        return self._check_video_gesture("check_terminal")

    def check_video_page(self, kind):
        return self._check_video_gesture("check_page", kind)

    def check_video_swipe(self, start, end):
        return self._check_video_gesture("check_swipe", start, end)

    def _check_video_gesture(self, method, *args):
        from ..observation.video_observation import NoMatch
        if not self.last_screenshot.get("video_candidate"):
            return dict(accept=True, why="screenshot")
        try:
            return getattr(self._prefetch, method)(*args)
        except (NoMatch, OSError, ValueError, KeyError, PhoneActionError) as exc:
            return dict(accept=False, why="no_reference", detail=str(exc)[:200])

    def _take_review_frame(self, previous_pts=None):
        """Latest prepared JPEG at review time, with no post-gesture delay."""
        from ..observation.video_observation import NoMatch
        feed = self._prefetch
        data, metrics = feed.take_candidate()
        age = metrics["frame_age_ms"]
        if age is None or not -10 <= age <= 150:
            # Confirmation may advance to a different frame with no OCR yet.
            feed.last_observation = None
            data, metrics = feed._confirmed_image(time.monotonic_ns(), "review_static")
        if previous_pts is not None and metrics["frame_pts_us"] < previous_pts:
            raise NoMatch("review frame predates executor observation")
        return data, metrics

    def observe_video(self, *, candidate=False):
        """Return a validated image or a matched tree and image for the selected mode."""
        from ..observation.video_observation import NoMatch, observe, observe_image
        start = self._clock()
        previous_pts = self.last_screenshot.get('frame_pts_us')
        self._current_ui_screen = None
        self.last_screenshot = {}
        self._screen_size = None
        reason = self._video_error or "video not started"
        if self._prefetch:
            try:
                if candidate:
                    data, metrics = self._prefetch.take_candidate()
                elif self.config.video_retry_window_ms:
                    data, metrics = self._take_review_frame(previous_pts)
                else:
                    data, metrics = self._prefetch.take(previous_pts=previous_pts)
                self.last_screenshot = metrics
                self._screen_size = metrics['original_width'], metrics['original_height']
                age = metrics.get('confirmation_age_ms', metrics['frame_age_at_read_ms'])
                self._captured_at = self._clock() - (0 if candidate else age / 1000)
                return data, self._prefetch.last_observation
            except (NoMatch, OSError, ValueError, KeyError, PhoneActionError) as exc:
                reason = f'{type(exc).__name__}: {exc}'
        if self._video and not self._video_error:
            try:
                if self._video.window.failure:
                    raise NoMatch(self._video.window.failure)
                if self.config.ui_tree_observation:
                    png, observation, metrics = observe(self._video.window, self.transport,
                                                        self._caller(uuid.uuid4().hex), self.config)
                else:
                    if self._video_geometry is None:
                        self._video_geometry = self.transport.request(kind='video_geometry')
                    png, metrics = observe_image(self._video.window, self.transport,
                                                 self._video_geometry, self.config)
                    if previous_pts is not None and metrics['frame_pts_us'] <= previous_pts:
                        raise NoMatch("no newer video frame since last observation")
                    observation = None
                self.last_screenshot = metrics
                self._screen_size = metrics['original_width'], metrics['original_height']
                if observation and observation['available']:
                    self._current_ui_screen = observation['screen']
                return png, observation
            except (NoMatch, OSError, ValueError, KeyError, PhoneActionError) as exc:
                reason = f'{type(exc).__name__}: {exc}'
                if 'geometry' in reason:
                    self._video_geometry = None
                if isinstance(exc, (OSError, ValueError)):
                    self.transport.close()
                if self._video.window.failure:
                    self._video_error = reason
                    # Reap the remote process at task close, outside the fallback request.
                    self._video.disconnect()
        # New observation from scratch. Never mix a staged tree with a fallback screenshot.
        if not self.config.ui_tree_observation:
            png = self.screenshot()
            observation = self._screenshot_ocr(png) if self.config.video_ocr else None
        elif self.config.ocr_fallback_observation:
            png, observation = self.observe_with_ocr()
        else:
            observation = self.observe_ui_tree()
            png = self.screenshot()
        self.last_screenshot.update(video_fallback=reason, video_total_ms=(self._clock()-start)*1000)
        if self._prefetch:
            self.last_screenshot.update(self._prefetch.last_diagnostics)
        return png, observation

    def _refresh_packages(self):
        output = self._shell(["pm", "list", "packages"]).stdout
        self._installed = {s[8:].strip() for s in output.splitlines() if s.startswith("package:")}

    def _screenshot_ocr(self, data):
        """A fallback never inherits video OCR or the video timestamp."""
        from hashlib import sha256
        start = self._clock()
        metrics = self.last_screenshot
        metrics.update(ocr_source='screenshot', image_only=True)
        try:
            if self._prefetch:
                result = self._prefetch.source.screenshot_ocr(data)
            else:
                # Initialization of the entire video backend may have failed.
                from threading import Event
                from ..observation.video_ocr import VideoOCR, recognize_screenshot
                if self._fallback_ocr is None:
                    self._fallback_ocr = VideoOCR()
                    self._fallback_ocr.ready(Event())
                result = recognize_screenshot(self._fallback_ocr, data)
            if (result['screenshot_size'] != [metrics['width'], metrics['height']]
                    or result['screenshot_sha256'] != sha256(data).hexdigest()):
                raise ValueError("OCR does not match fallback screenshot")
            metrics.update(ocr_status='completed' if result['lines'] else 'empty',
                           ocr_ms=result['ocr_ms'], ocr_lines=result['lines'],
                           ocr_screenshot_sha256=result['screenshot_sha256'],
                           ocr_frame_size=result['frame_size'], image_only=not result['lines'])
            return result if result['lines'] else None
        except Exception as exc:
            metrics.update(ocr_status='unavailable', ocr_error=str(exc)[:200])
            logging.warning("Fallback screenshot OCR unavailable: %s", exc)
            return None
        finally:
            metrics['ocr_fallback_ms'] = (self._clock()-start)*1000

    def screenshot(self):
        """Receive an already reduced screenshot while preserving physical display geometry."""
        if self._prefetch and self._prefetch.pending is not None:
            self._prefetch.discard()
        self._screen_size = None
        self.last_screenshot = {}
        start = self._clock()
        try:
            result = dict(self.transport.request(kind='screenshot',
                **self._frame_options,
                cache_click_reference=self._monitor_actions,
                max_pixels=self.config.screenshot_max_pixels, factor=self.config.screenshot_resize_factor))
            receive_ms = (self._clock()-start)*1000
            return self._decode_screenshot(result, receive_ms, start)
        except PhoneActionError:
            raise
        except Exception:
            self.transport.close()
            raise

    def observe_with_ocr(self):
        """Phone chooses one text observation and returns it with its screenshot."""
        self._current_ui_screen = None
        self._screen_size = None
        self.last_screenshot = {}
        start = self._clock()
        try:
            options = dict(self._frame_options)
            if self._early_frame:
                options["early_frame"] = True
            if self.config.ocr_short_edge:
                options["ocr_short_edge"] = self.config.ocr_short_edge
            result = self.transport.request(kind='observe_race', caller=self._caller(uuid.uuid4().hex),
                **options,
                cache_click_reference=self._monitor_actions,
                max_pixels=self.config.screenshot_max_pixels, factor=self.config.screenshot_resize_factor)
            receive_ms = (self._clock()-start)*1000
            content = self._decode_screenshot(dict(result['screenshot']), receive_ms, start)
            observation = dict(result['observation'], captured_at=time.time(), roundtrip_ms=receive_ms)
            if observation['source'] == 'ui_tree' and observation['available']:
                self._current_ui_screen = observation['screen']
            return content, observation
        except PhoneActionError:
            raise
        except Exception:
            self.transport.close()
            raise

    def _decode_screenshot(self, result, receive_ms, start):
        try:
            names = ('original_width','original_height','width','height')
            if any(type(result.get(k)) is not int or result[k] <= 0 for k in names):
                raise ValueError('Invalid screenshot geometry')
            original = result['original_width'], result['original_height']
            expected = screenshot_size(*original, self.config.screenshot_max_pixels,
                                       self.config.screenshot_resize_factor)
            if "_payload" in result:
                content = result.pop("_payload")
                if result["frame_codec"] == "rgba_binary":
                    if len(content) != 4 * expected[0] * expected[1]:
                        raise ValueError("Raw screenshot length mismatch")
                    out = BytesIO()
                    with Image.open(BytesIO(base64.b64decode(result.pop("png_template"), validate=True))) as sample:
                        profile = sample.info.get("icc_profile")
                    Image.frombytes("RGBA", expected, content).save(
                        out, format="PNG", compress_level=1, icc_profile=profile)
                    content = out.getvalue()
                    result["png_bytes"] = len(content)
            else:
                content = base64.b64decode(result.pop("image_base64"), validate=True)
            jpeg = result.get("frame_codec") == "jpeg95_binary"
            fmt = "JPEG" if jpeg else "PNG"
            if jpeg and not content.endswith(b"\xff\xd9"):
                raise ValueError("Truncated JPEG screenshot")
            with Image.open(BytesIO(content)) as frame:
                if frame.format != fmt or frame.size != expected or frame.size != (result['width'],result['height']):
                    raise ValueError('Phone screenshot dimensions disagree with pixel budget')
                frame.verify()
            if len(content) != result.get("jpeg_bytes" if jpeg else "png_bytes"):
                raise ValueError('Phone screenshot length mismatch')
            if self.config.model_page_wait:
                age = result.get('capture_age_ms')
                if not isinstance(age, (float, int)) or not 0 <= age <= receive_ms + 1:
                    raise ValueError("Invalid phone screenshot age")
                self._captured_at = start + (receive_ms - age) / 1000
            self._screen_size = original
            self.last_screenshot = dict(result, source=f'phone-resized-{fmt.lower()}', receive_ms=receive_ms,
                                        roundtrip_ms=(self._clock()-start)*1000)
            return content
        except Exception:
            self.transport.close()
            raise

    def _caller(self, call_id):
        return dict(v=1, sessionId=self._native_session, runId=self._native_run,
                    callId=call_id, runLifecycle=1)

    def observe_ui_tree(self):
        """Never reuse a stale tree after failure. No screenshot/OCR requested here."""
        self._current_ui_screen = None
        start = self._clock()
        observed = dict(captured_at=time.time(), screen=None, available=False, text="")
        try:
            value = self.transport.request(kind="dsh_observe", caller=self._caller(uuid.uuid4().hex))
            result = value['result']
            text = '\n'.join(b.get('text', '') for b in result.get('content', []) if b.get('type') == 'text')
            # DSH's standalone agent needs a separate screenshot tool; ours
            # already receives an image alongside every tree observation.
            poor_tree_note = '提示：本页文字很少（游戏、自绘界面常见）。'
            text = '\n'.join(
                poor_tree_note if line == poor_tree_note +
                '能看图的模型可以 screen 加 image；否则请用户协助。' else line
                for line in text.split('\n'))
            match = re.search(r'屏幕 (s\d+) ·', text)
            if result.get('isError') or not match:
                raise PhoneActionError(text or 'No current UI-tree screen returned')
            self._current_ui_screen = match.group(1)
            observed.update(screen=self._current_ui_screen, available=True, text=text,
                            native_observation_ms=value.get('native_observation_ms'))
        except Exception as exc:
            observed.update(error=str(exc), text='UI tree unavailable for this step. Use the current screenshot.')
            if not isinstance(exc, PhoneActionError):
                self.transport.close()
        observed['roundtrip_ms'] = (self._clock()-start)*1000
        return observed

    def _node_action(self, args):
        if not self.config.ui_tree_observation:
            raise PhoneActionError('UI-tree tools are disabled')
        if not self._current_ui_screen or args['screen'] != self._current_ui_screen:
            self.last_execution = dict(state='failed', dispatch_started=False, observation_required=True,
                                       error='Stale UI-tree screen ID')
            raise PhoneActionError('Use the latest UI-tree screen ID; no action dispatched')
        self._current_ui_screen = None
        request_id = uuid.uuid4().hex
        start = self._clock()
        self.last_execution = dict(request_id=request_id, dispatch_started=None)
        try:
            result = self.transport.execute(request_id, args, self._wait_options, kind='node_execute', caller=self._caller(request_id), **self._click_options(args))
            wall = (self._clock()-start)*1000
            native = result.get('native_result', {})
            self.last_execution.update(result, tool_roundtrip_ms=wall,
                native_tool_text=result.get('native_tool_text') or '\n'.join(b.get('text','') for b in native.get('content',[]) if b.get('type')=='text'),
                transport_overhead_ms=max(0, wall-result.get('native_total_ms',wall)))
            direct_tap = result.get('implementation') == 'DSH.cached-node-coordinate-tap'
            timing = (result.get('node_timing', {}) if direct_tap else
                      summarize_node_timing(result.get('node_timing', {}), request_id))
            self.last_execution['node_timing'] = timing
            if not direct_tap and timing['status'] == 'complete':
                self.last_execution['action_latency_ms'] = timing['action_ms']
                self.last_execution['page_wait'] = dict(
                    native_wait_ms=timing['page_wait_ms'], count=timing['page_wait_count'],
                    implementation='DSH.EventClock.settle', mode='native_span',
                    reason='not_recorded')
            if result['state'] != 'completed':
                if result.get('dispatch_started') is False and result.get('observation_required') is False:
                    self._current_ui_screen = args['screen']
                raise PhoneActionError(result.get('error','Node operation was not confirmed'))
            if self._reusable_click(result):self._current_ui_screen=args['screen']
            return dict(self.last_execution)
        except Exception:
            self.last_execution.setdefault('tool_roundtrip_ms',(self._clock()-start)*1000)
            raise

    def _click_options(self, args):
        if self._monitor_actions and args['action'] in {'click','tap_node'} and not args.get('long'):
            return dict(monitor_click=True, click_reference_id=self.last_screenshot.get('click_reference_id'))
        return {}

    def _reusable_click(self, result):
        return (self.config.click_change_monitor and result.get('state')=='completed'
                and result.get('dispatch_started') is True and result.get('observation_required') is False
                and result.get('click_change',{}).get('signal')=='no_visible_change')

    @contextmanager
    def overlap_post_action_delay(self):
        """One executor step may commit artifacts during the phone refresh window."""
        if self._defer_post_action:
            raise RuntimeError("Nested phone action window")
        self._defer_post_action = True
        self.last_post_action_timing = None
        try:
            yield
        finally:
            self._defer_post_action = False
            window = self._post_action_window
            self._post_action_window = None
            if window is not None:
                start, delay_ms = window
                before_sleep = self._clock()
                remaining = delay_ms / 1000 - (before_sleep - start)
                if remaining > 0:
                    self._sleep(remaining)
                end = self._clock()
                self.last_post_action_timing = dict(
                    work_ms=(before_sleep - start) * 1000,
                    sleep_ms=(end - before_sleep) * 1000 if remaining > 0 else 0,
                    elapsed_ms=(end - start) * 1000,
                )

    def execute(self, args):
        if self._post_action_window is not None:
            raise RuntimeError("Previous phone action is still settling")
        if self._prefetch:
            self._prefetch.discard()
        if self._video:
            self._video.window.advance()
        result = self._execute_action(args)
        # Delay both observation channels after a completed gesture. Explicit
        # waits already have their own deadline and never dispatch a gesture.
        delay = self.config.post_action_delay_ms
        if (delay and args['action'] != 'wait' and result.get('dispatch_started') is True
                and result.get('state') == 'completed'):
            start = self._clock()
            if self._prefetch and not self.config.video_retry_window_ms:
                self._prefetch.schedule(delay / 1000)
            wait = dict(result.get('page_wait') or {}, fixed_delay_ms=delay)
            if self._defer_post_action:
                self._post_action_window = (start, delay)
                # Both trace files are committed before the deadline. Preserve the
                # wait budget for existing readers, mark it as scheduled, not slept.
                wait.update(host_wait_ms=delay, host_wait_basis="scheduled_minimum")
            else:
                self._sleep(delay / 1000)
                wait['host_wait_ms'] = (self._clock() - start) * 1000
            self.last_execution['page_wait'] = result['page_wait'] = wait
        if (self.config.video_observation and result.get('dispatch_started') is True
                and result.get('observation_required') is False):
            # Keep no-change feedback but do not reuse an older epoch's node snapshot.
            self._current_ui_screen = None
            result.update(observation_required=True, video_refresh=True)
            self.last_execution.update(observation_required=True, video_refresh=True)
        return result

    def _execute_action(self, args):
        self.last_execution = {}
        if args['action'] in {'tap_node', 'scroll_node'}:
            return self._node_action(args)
        prior_screen=self._current_ui_screen
        self._current_ui_screen = None
        if args["action"] == "wait":
            if not self.config.model_page_wait:
                return super().execute(args)
            start = self._clock()
            requested = args.get("time", 0.8)
            # Limit the observation-to-deadline interval before deducting inference.
            cap_ms = self.config.model_wait_cap_ms
            effective = min(requested, cap_ms / 1000) if cap_ms else requested
            elapsed = max(0.0, start - self._captured_at) if self._captured_at is not None else 0.0
            remaining = max(0.0, effective - elapsed)
            if self._prefetch and remaining > 0 and not self.config.video_retry_window_ms:
                self._prefetch.schedule(remaining)
            if remaining:
                self._sleep(remaining)
            actual_ms = (self._clock() - start) * 1000
            self.last_execution = dict(
                action_latency_ms=actual_ms, observation_required=True,
                page_wait=dict(mode="explicit_wait", reason="screenshot_deadline",
                               requested_ms=requested * 1000, effective_ms=effective * 1000,
                               cap_ms=cap_ms, elapsed_ms=elapsed * 1000,
                               remaining_ms=remaining * 1000, actual_ms=actual_ms))
            return dict(self.last_execution)
        action = args["action"]
        policy = self._policy.policy(action)
        payload = dict(args)
        if action in {"click", "long_press", "swipe", "scroll"}:
            payload.update(screen_width=self.screen_size[0], screen_height=self.screen_size[1])
        if action == "type":
            return self._focused_type(payload)
        if action in {"swipe", "scroll"}:
            result = self._adb_action(payload, policy)
            if result.get('observation_required') is False:
                self._current_ui_screen = prior_screen
            return result
        if action == "open":
            app = args["text"]
            match = self.launchers.resolve(app)
            if match == "":
                self.last_execution = ambiguous_open_result()
                self._current_ui_screen = prior_screen
                return dict(self.last_execution)
            if match:
                candidates = [match]
            elif app in self._installed or app in PACKAGES_NAME_DICT:
                candidates = [app]
            else:
                candidates = NAME_PACKAGE_DICT.get(normalize_package_name(app), [])
            # A store install may have completed since preflight. Keep ordinary
            # opens and unknown labels free of extra device round trips.
            if candidates and self._installed.isdisjoint(candidates):
                self._refresh_packages()
            package = next((p for p in candidates if p in self._installed), None)
            if package is None:
                self._current_ui_screen = prior_screen
                self.last_execution = invalid_open_result(app)
                return dict(self.last_execution)
            payload["package"] = package
        request_id = uuid.uuid4().hex
        start = self._clock()
        self.last_execution = dict(request_id=request_id, dispatch_started=None)
        try:
            result = self.transport.execute(request_id, payload, {
                "name": policy.name, "first_ms": policy.first_ms,
                "quiet_ms": policy.quiet_ms, "max_ms": policy.max_ms, **self._wait_options,
            }, **self._click_options(args))
            wall = (self._clock()-start)*1000
            self.last_execution.update(result, tool_roundtrip_ms=wall,
                                       transport_overhead_ms=max(0, wall-result["native_total_ms"]))
            if result["state"] == "failed":
                # Preserve the bridge's dispatch flag so admission can distinguish
                # an explicit refusal from a possibly applied operation.
                return dict(self.last_execution)
            if result["state"] != "completed":
                raise PhoneActionError(result.get("error", "Phone tool failed"))
            if self._reusable_click(result):self._current_ui_screen=prior_screen
            return dict(self.last_execution)
        except Exception:
            self.last_execution.setdefault("tool_roundtrip_ms", (self._clock()-start)*1000)
            raise

    def _focused_type(self, payload):
        # One idempotent phone request owns both lookups, the write and readback.
        # Transport recovery may query this ID but must never resend the text.
        start = self._clock()
        self.last_execution = dict(request_id=uuid.uuid4().hex, dispatch_started=None,
                                   implementation="native-focused-type", observation_required=True)
        try:
            native = self.transport.execute(self.last_execution["request_id"], payload,
                                            self._wait_options, kind="slim_type")
        except PhoneActionError as exc:
            self.last_execution.update(state="unknown", error=str(exc))
            raise
        finally:
            self.last_execution["tool_roundtrip_ms"] = (self._clock()-start)*1000
        self.last_execution.update(native, observation_required=True)
        if native["state"] == "failed":
            return dict(self.last_execution)
        if native["state"] != "completed" or native.get("verified_exact") is not True:
            self.last_execution.update(state="failed")
            raise PhoneActionError(native.get("error", "Input not verified"))
        return dict(self.last_execution)

    def _adb_action(self, payload, policy):
        """One swipe, fenced by the phone's native event counter/wait."""
        if payload["action"] not in {"swipe", "scroll"}:
            raise ValueError("Only swipe gestures use the ADB action path")
        start = self._clock()
        glide = self.config.swipe_gesture != "adb"
        self.last_execution = dict(request_id=uuid.uuid4().hex, dispatch_started=False,
                                   implementation="adb-swipe-dsh-native-wait")
        if glide:
            self.last_execution.update(implementation=f"glide-{self.config.glide_mode}-dsh-native-wait",
                                       swipe_gesture=self.config.glide_mode, duration_ms=300)
        else:
            self.last_execution["duration_ms"] = 400
        marker = None
        try:
            if glide:
                if self._glide is None:
                    raise RuntimeError("Glide requires phone preflight")
                self._glide.check()
            monitor = (dict(monitor_swipe=True, click_reference_id=self.last_screenshot.get('click_reference_id'))
                       if self._monitor_actions else {})
            marker = self.transport.request(kind="adb_swipe_arm", arguments=payload, **monitor)
            self.last_execution["event_arm_roundtrip_ms"] = (self._clock()-start)*1000
            self.last_execution["dispatch_started"] = True
            action_start = self._clock()
            try:
                if glide:
                    self.last_execution["gesture_timing"] = self._glide.swipe(
                        payload["coordinate"], payload["coordinate2"])
                else:
                    self._shell(["input", "swipe", *payload["coordinate"], *payload["coordinate2"], 400])
            finally:
                self.last_execution["action_latency_ms"] = (self._clock()-action_start)*1000
                self.last_execution["action_timing_scope"] = "glide_roundtrip" if glide else "adb_command_roundtrip"
            wait_start = self._clock()
            self.last_execution["page_wait"] = self.transport.request(
                kind="adb_action_wait", token=marker["token"], policy={
                    "name": policy.name, "first_ms": policy.first_ms,
                    "quiet_ms": policy.quiet_ms, "max_ms": policy.max_ms, **self._wait_options})
            self.last_execution["event_wait_roundtrip_ms"] = (self._clock()-wait_start)*1000
            self.last_execution["state"] = "completed"
            wait = self.last_execution['page_wait']
            if 'swipe_change' in wait:
                self.last_execution['swipe_change'] = wait.pop('swipe_change')
                self.last_execution['observation_required'] = wait.pop('observation_required', True)
                if not self.last_execution['observation_required']:
                    self.last_execution['native_tool_text'] = (
                        'Swipe sent; no visible page change was detected. Check the swipe area or adjust the action '
                        'using the current observation. This does not prove the swipe failed.')
        except Exception as exc:
            if marker is not None:
                try:
                    self.transport.request(kind='adb_action_abort', token=marker['token'])
                except Exception:
                    pass
            self.last_execution.update(state="failed", error=str(exc))
            raise PhoneActionError("ADB action or observation failed; do not replay: " + str(exc)) from exc
        finally:
            self.last_execution["tool_roundtrip_ms"] = (self._clock()-start)*1000
        return dict(self.last_execution)

    def close(self):
        if self._glide is not None:
            self._glide.close()
            self._glide = None
        if self._fallback_ocr:
            self._fallback_ocr.close()
            self._fallback_ocr = None
        if self._prefetch:
            self._prefetch.close()
            self._prefetch = None
        if self._video:
            try:
                self._video.close()
            except (OSError, TimeoutError) as exc:
                logging.warning("Video cleanup error: %s", exc)
            self._video = None
        if self.transport is not None:
            if self._native_started:
                try:
                    self.transport.request(kind='dsh_end', parameters=dict(v=1,
                        sessionId=self._native_session, runId=self._native_run, completion='other'))
                except Exception:
                    pass
                self._native_started = False
            if self._quiet_overlay:
                try:
                    self.transport.request(kind='control_overlay', quiet=False)
                except Exception:
                    pass
                self._quiet_overlay = False
            self.transport.close()
        if self._phone_lock is not None:
            self._phone_lock.close()
            self._phone_lock = None
