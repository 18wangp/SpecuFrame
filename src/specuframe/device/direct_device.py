"""Authenticated app transport. The resident worker only receives a local pipe."""

from collections import deque
import hashlib
import hmac
import json
import logging
import os
import secrets
import socket
import struct
import threading
import time
import uuid
from contextlib import ExitStack, contextmanager

from .tls import certificate, take
from .conversation import public_turn
from .device import invalid_open_result, ambiguous_open_result
from .launchers import LauncherCatalog
from .packages import NAME_PACKAGE_DICT, normalize_package_name
from .phone_device import PhoneActionError, PhoneTools
from ..observation.video_observation import FrameWindow, NoMatch, ScrcpyStream
from ..observation.video_prefetch import ImagePrefetch, VideoFeed

DIRECT = "direct://paired-app"
MAX_MESSAGE = 65536


def _accept(listener, ctx, secret, deadline, *, standby=False):
    while deadline is None or time.monotonic() < deadline:
        remaining = None if deadline is None else max(.001, deadline - time.monotonic())
        listener.settimeout(remaining)
        raw, _ = listener.accept()
        with ExitStack() as stack:
            stack.enter_context(raw)
            raw.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
            raw.settimeout(min(4, remaining or 4))
            try:
                sock = stack.enter_context(ctx.wrap_socket(raw, server_side=True))
                with sock.makefile("rb", buffering=0) as stream:
                    auth = bytearray()
                    while len(auth) < 32:
                        chunk = stream.read(32 - len(auth))
                        if not chunk:
                            raise EOFError()
                        auth.extend(chunk)
                idle = standby and hmac.compare_digest(
                    auth, hmac.digest(secret, b"MultiAgents standby v1", "sha256"))
                if not idle and not hmac.compare_digest(auth, secret):
                    continue
                if deadline is not None and time.monotonic() >= deadline:
                    continue
            except (EOFError, OSError):
                continue
            stack.pop_all()
            return (sock, idle) if standby else sock
    raise TimeoutError("Phone pairing expired")


class VoiceServer(ExitStack):
    """One phone, one optional persistent identity and a heartbeat-only standby link."""

    def __init__(self, directory=None):
        super().__init__()
        self.directory = directory
        self.token = self.listener = self.idle = None
        if directory is not None:
            directory.mkdir(mode=0o700, parents=True, exist_ok=True)
            if (directory.is_symlink() or directory.stat().st_uid != os.getuid()
                    or directory.stat().st_mode & 0o077):
                raise ValueError("Voice state must be a private directory owned by the service")
            self.credentials = directory / "reconnect"
            if self.credentials.exists():
                self.token = self.credentials.read_bytes()
                if len(self.token) != 32:
                    raise ValueError("Invalid voice state")
        self.callback(self._close_idle)

    def remember(self, token):
        if self.directory is not None:
            temp = self.credentials.with_suffix(".tmp")
            temp.write_bytes(token)
            temp.chmod(0o600)
            temp.replace(self.credentials)
        self.token = token

    def listen(self, host, port):
        if self.listener is None:
            self.ctx, self.pin = self.enter_context(certificate(days=3650, directory=self.directory))
            self.listener = self.enter_context(socket.socket())
            self.listener.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            self.listener.bind((host, port))
            self.listener.listen(3)
        return self.listener, self.ctx, self.pin

    def _close_idle(self):
        sock, self.idle = self.idle, None
        if sock is not None:
            try:
                sock.shutdown(socket.SHUT_RDWR)
            except OSError:
                pass
            sock.close()

    @staticmethod
    def _heartbeat(sock):
        with sock:
            try:
                sock.settimeout(35)
                while sock.recv(1) == b"\0":
                    sock.sendall(b"\0")
            except OSError:
                pass

    def accept(self, secret, deadline=None):
        # A standby handshake can redeem a ticket, but never reaches the
        # control/media/event handshake. Only the phone can initiate that one.
        while True:
            sock, idle = _accept(self.listener, self.ctx, secret, deadline, standby=True)
            self._close_idle()
            if not idle:
                return sock
            try:
                if self.token is None:
                    token = secrets.token_bytes(32)
                    sock.sendall(b"\1" + token)
                    if sock.recv(1) != b"\1":
                        sock.close()
                        continue
                    self.remember(token)
                else:
                    sock.sendall(b"\0")
                self.idle = sock
                threading.Thread(target=self._heartbeat, args=(sock,), daemon=True).start()
                print("待机连接已认证，未共享屏幕", flush=True)
                if deadline is not None:
                    return None
            except OSError:
                sock.close()


def conversation_hash(raw):
    if len(raw) != 32:
        raise ValueError("Invalid conversation key")
    return hashlib.sha256(raw).hexdigest()


@contextmanager
def paired(host, port, ticket, timeout, scope, *, server=None):
    """Only an authenticated phone receives the reusable in-process reconnect token."""
    if scope not in {"agent", "calculator", "voice"} or not 0 < timeout <= 900:
        raise ValueError("Invalid pairing settings")
    if server is not None and scope != "voice":
        raise ValueError("Only voice sessions can reconnect")
    with ExitStack() as stack:
        with ExitStack() as initial:
            if server is not None:
                listener, ctx, pin = server.listen(host, port)
            else:
                ctx, pin = initial.enter_context(certificate())
                listener = initial.enter_context(socket.socket())
                listener.bind((host, port))
                listener.listen(3)
            if server is not None and server.token is not None:
                print("等待手机确认继续会话", flush=True)
                control = stack.enter_context(server.accept(server.token))
            else:
                secret = secrets.token_bytes(32)
                profile = "voice3" if server is not None else scope
                with ExitStack() as pairing:
                    with ticket.open("x", encoding="ascii") as out:
                        pairing.callback(ticket.unlink, missing_ok=True)
                        os.fchmod(out.fileno(), 0o600)
                        out.write(
                            f"{host}\n{listener.getsockname()[1]}\n{pin}\n{secret.hex()}\n{profile}\n"
                        )
                    print("等待手机确认直连，配对文件", ticket, flush=True)
                    deadline = time.monotonic() + timeout
                    pending = (server.accept(secret, deadline) if server is not None
                               else _accept(listener, ctx, secret, deadline))
                if pending is None:
                    pending = server.accept(server.token)
                control = stack.enter_context(pending)
                if server is not None and server.token is None:
                    server.remember(secrets.token_bytes(32))
            if server is not None:
                control.sendall(server.token)
            media_key = secrets.token_bytes(32)
            control.sendall(media_key)
            media = stack.enter_context(
                _accept(listener, ctx, media_key, time.monotonic() + 10)
            )
            events = None
            if scope == "voice":
                event_key = secrets.token_bytes(32)
                control.sendall(event_key)
                events = stack.enter_context(
                    _accept(listener, ctx, event_key, time.monotonic() + 10)
                )
        control.settimeout(12)
        media.settimeout(None)
        with control.makefile("rb") as reader:
            link = Link(control, reader, media, scope)
            if events is not None:
                if server is not None:
                    # Read exactly the key, without buffering an adjacent user event.
                    key = bytearray()
                    while len(key) < 32:
                        part = events.recv(32 - len(key))
                        if not part:
                            raise EOFError("Missing conversation key")
                        key.extend(part)
                    link.conversation = conversation_hash(key)
                events.settimeout(18 if server is not None else None)
                stack.enter_context(link.voice.receive(events))
            try:
                yield link
            finally:
                # Capture the peer state before our own socket cleanup wakes the reader.
                link.peer_lost = link.broken or bool(link.voice and link.voice.closed)


class NewConversation:
    def __init__(self, key):
        self.key = key


class VoiceInbox:
    """One live goal per phone. Each confirmation or stop invalidates older actions."""

    def __init__(self):
        self.condition = threading.Condition()
        self.latest = self.active = self.stopped_at = 0
        self.events = deque()
        self.pending = self.new_conversation = None
        self.pending_id = self.active_id = None
        self._socket = None
        self._write_lock = threading.Lock()
        self.closed = False

    def publish(self, event):
        sequence = event.get("turn")
        text = event.get("text")
        new_key = None
        client_id = event.get("client_id")
        if client_id is not None and (not isinstance(client_id, str) or len(client_id) != 32
                                      or any(c not in "0123456789abcdef" for c in client_id)):
            raise ValueError("Invalid message identifier")
        if event.get("kind") == "new" and text is None:
            key = event.get("key")
            if not isinstance(key, str) or len(key) != 64:
                raise ValueError("Invalid conversation key")
            new_key = conversation_hash(bytes.fromhex(key))
        elif event.get("kind") == "cancel" and text is None:
            pass
        elif (event.get("kind") != "confirmed" or not isinstance(text, str)
              or not text.strip() or len(text) > 500 or "\x00" in text):
            raise ValueError("Invalid voice instruction")
        with self.condition:
            if self.closed or type(sequence) is not int or sequence != self.latest + 1:
                raise ValueError("Out of order voice event")
            self.latest = sequence
            if new_key is not None:
                self.new_conversation = new_key
            if text is None:
                self.stopped_at = sequence
            self.pending_id = client_id
            self.pending = text.strip() if text is not None else None
            self.events.append((sequence, self.pending, client_id, new_key))
            self.condition.notify_all()

    def next_event(self):
        """Retain every message in order, even when only the last may act."""
        with self.condition:
            self.condition.wait_for(lambda: self.events or self.closed)
            if not self.events:
                raise EOFError("Phone input channel closed")
            sequence, text, client_id, key = self.events.popleft()
            self.active = sequence if text else 0
            self.active_id = client_id
            return NewConversation(key) if key else text

    def next_instruction(self):
        with self.condition:
            self.condition.wait_for(lambda: self.closed or self.new_conversation or self.pending is not None)
            if self.closed:
                raise EOFError("Phone voice channel closed")
            self.events.clear()
            if self.new_conversation is not None:
                self.active = 0
                self.active_id = None
                key, self.new_conversation = self.new_conversation, None
                return NewConversation(key)
            self.active = self.latest
            self.active_id, self.pending_id = self.pending_id, None
            text, self.pending = self.pending, None
            return text

    def interruption(self):
        with self.condition:
            if self.closed:
                return "disconnected"
            if self.active and self.active != self.latest:
                return "cancelled" if self.stopped_at > self.active else "superseded"

    def _write(self, packet):
        # Replies and heartbeat acknowledgments share one TLS stream.
        with self._write_lock:
            if self.closed or self._socket is None:
                raise ConnectionError("Phone input channel is closed")
            try:
                self._socket.sendall(packet)
            except OSError as exc:
                raise ConnectionError("Phone input channel is closed") from exc

    def sync_chat(self, key, turns):
        """Replay committed chat messages only. Replays are idempotent on the phone."""
        def send(rows):
            data = json.dumps(dict(chat=key, turns=rows), ensure_ascii=False,
                              separators=(",", ":")).encode()
            if len(data) > 1024 * 1024:
                if len(rows) == 1:
                    raise ValueError("Chat message too large")
                mid = len(rows) // 2
                send(rows[:mid])
                send(rows[mid:])
                return
            self._write(struct.pack(">BI", 1, len(data)) + data)

        for start in range(0, len(turns), 32):
            send([public_turn(t) for t in turns[start:start + 32]])

    def _read(self, sock):
        try:
            with sock.makefile("rb") as reader:
                while True:
                    size, = struct.unpack(">I", take(reader, 4))
                    if size == 0:
                        self._write(b"\x00")
                        continue
                    if not 0 < size <= MAX_MESSAGE:
                        raise ValueError("Bad voice packet")
                    event = json.loads(take(reader, size))
                    if not isinstance(event, dict):
                        raise ValueError("Bad voice packet")
                    self.publish(event)
        except (EOFError, OSError, ValueError):
            pass
        finally:
            with self.condition:
                self.closed = True
                self.condition.notify_all()

    @contextmanager
    def receive(self, sock):
        self._socket = sock
        worker = threading.Thread(target=self._read, args=(sock,), name="phone-input", daemon=True)
        worker.start()
        try:
            yield
        finally:
            try:
                sock.shutdown(socket.SHUT_RDWR)
            except OSError:
                pass
            worker.join(timeout=2)


class Link:
    def __init__(self, control, reader, media, scope):
        self.control, self.reader, self.media, self.scope = (
            control,
            reader,
            media,
            scope,
        )
        self.lock = threading.Lock()
        self.sequence = 0
        self.broken = self.peer_lost = False
        self.conversation = None
        self.voice = VoiceInbox() if scope == "voice" else None

    def request(self, **body):
        if body.get("kind") not in {"video_geometry", "execute"}:
            raise ValueError("Unknown phone operation")
        with self.lock:
            if self.broken:
                raise ConnectionError("Direct connection closed")
            if self.voice and body["kind"] == "execute":
                if (not self.voice.active or self.voice.interruption()
                        or getattr(self, "expected_turn", self.voice.active) != self.voice.active):
                    return dict(state="failed", dispatch_started=False, native_total_ms=0,
                                error="用户已停止或修改指令")
                body["turn"] = self.voice.active
            data = json.dumps(
                dict(body, seq=self.sequence + 1), ensure_ascii=False
            ).encode()
            if len(data) > MAX_MESSAGE:
                raise ValueError("Phone request too large")
            try:
                self.sequence += 1
                self.control.sendall(struct.pack(">I", len(data)) + data)
                (size,) = struct.unpack(">I", take(self.reader, 4))
                if not 0 < size <= MAX_MESSAGE:
                    raise ValueError("Bad control packet")
                reply = json.loads(take(self.reader, size))
                if (
                    reply.pop("seq") != self.sequence
                    or reply.pop("scope") != self.scope
                ):
                    raise ValueError("Out of order or mismatched phone reply")
                if body["kind"] == "execute":
                    # Only a completed action or a definite pre-dispatch failure
                    # is safe to carry across a worker restart.
                    state = reply.get("state")
                    started = reply.get("dispatch_started")
                    if not ((state == "completed" and started is True)
                            or (state == "failed" and started is False)):
                        raise ConnectionError("手机动作执行结果不确定，已停止直连")
                return reply
            except BaseException:
                self.broken = True
                raise

    def voice_instruction(self):
        if self.voice is None:
            raise ValueError("Voice input requires a voice session")
        return self.voice.next_instruction()


class AppStream(ScrcpyStream):
    """The App forwards scrcpy packet boundaries and bidirectional capture signals unchanged."""

    def __init__(self, sock):
        import av

        self.av = av
        self.decoder = av.CodecContext.create("h264", "r")
        self.decoder.thread_count = 1
        self.keep_yuv = self.capture_signal = True
        self._reply = None
        self._request_id = 0
        self.window = FrameWindow(3)
        self.sock = sock
        self.thread = threading.Thread(
            target=self._read, name="direct-h264", daemon=True
        )
        self.thread.start()

    def close(self):
        self.disconnect()
        self.thread.join(timeout=2)


class AppFeed(VideoFeed):
    def __init__(self, link, options):
        self.link = link
        self.await_action_ack = link.voice is not None
        super().__init__(
            None,
            {"serial": "paired-app"},
            max_fps=60,
            bit_rate=2_000_000,
            yuv_jpeg=options["video_yuv_jpeg"],
            capture_signal=True,
            video_ocr=options["video_ocr"],
            click_luma=bool(options["video_retry_window_ms"] and options["video_ocr"]),
        )

    def _start(self, adb, connection):
        return AppStream(self.link.media)

    def direct_request(self, request):
        if request.get("kind") not in {"video_geometry", "execute"}:
            raise ValueError("Unsupported worker operation")
        if self.failed():
            raise ConnectionError("App stream closed")
        return self.link.request(**request)

    def failed(self):
        return self.link.broken or super().failed()


class AppTransport:
    def __init__(self, source):
        self.source = source

    def request(self, **request):
        reply = self.source.direct_request(request)
        if "fatal" in reply:
            raise ConnectionError(reply["fatal"])
        return reply

    def close(self):
        pass


def mobile_action(args):
    action = args["action"]
    if action in {"click", "long_press", "swipe", "scroll"}:
        result = {"action": action, "coordinate": args["coordinate"]}
        if action in {"swipe", "scroll"}:
            result["coordinate2"] = args["coordinate2"]
        return result
    if action == "type":
        return {"action": action, "text": args["text"]}
    if action == "system_button":
        return {"action": action, "button": args["button"]}
    if action == "open":
        app = args["text"].strip()
        name = normalize_package_name(app)
        packages = NAME_PACKAGE_DICT.get(name, [])
        if name in {
            "计算器",
            "calculator",
            "com.android.calculator2",
            "com.google.android.calculator",
        }:
            packages = [
                "com.miui.calculator",
                "com.android.calculator2",
                "com.google.android.calculator",
            ]
        return {"action": action, "packages": packages or [app], "label": app}
    raise ValueError("Unsupported direct action")


class AppTools(PhoneTools):
    """Reuse observation, OCR alignment, click admission, wait and action timing."""

    def _run(self, *args, **kwargs):
        raise RuntimeError("ADB is disabled in a direct session")

    def preflight(self, *, video_source=None):
        self.prepare_next(video_source)

    def prepare_next(self, video_source):
        if video_source is None:
            raise RuntimeError("Direct sessions require the paired feed")
        self.transport = AppTransport(video_source)
        start = time.monotonic()
        options = {"include_launchers": True} if self.config.launcher_catalog else {}
        g = self.transport.request(kind="video_geometry", **options)
        end = time.monotonic()
        query_us = min((end - start) * 1e6, max(0, g.pop("launcher_query_us", 0)))
        # The phone samples its clock after the package query. Exclude that work
        # from the symmetric network delay estimate used to calculate frame age.
        g["clock_offset_us"] = g["phone_now_us"] - (start + end) * 500000 - query_us / 2
        rows = g.pop("launchers", None)
        self.launchers = LauncherCatalog(rows if options else None)
        self._video_geometry = g
        self._prefetch = ImagePrefetch(
            self.transport, self.config, g, source=video_source
        )
        deadline = time.monotonic() + 30
        while True:
            try:
                _, candidate = self._prefetch.take_candidate()
                if (
                    not self.config.video_ocr
                    or candidate.get("ocr_status") in {"completed", "empty"}
                    or time.monotonic() - start > 8
                ):
                    return
            except NoMatch:
                pass
            if time.monotonic() >= deadline:
                raise TimeoutError("Direct video not ready")
            time.sleep(0.03)

    def observe_video(self, *, candidate=False):
        # Never fall back to ADB or reuse an unconfirmed image after a failed capture.
        start = self._clock()
        for attempt in range(5):
            try:
                if candidate:
                    data, metrics = self._prefetch.take_candidate()
                else:
                    previous_pts = getattr(self, "last_screenshot", {}).get("frame_pts_us")
                    data, metrics = self._take_review_frame(previous_pts)
                break
            except NoMatch:
                if attempt == 4:
                    raise
                self._sleep(0.025)
        self.last_screenshot = dict(
            metrics, direct=True, observation_ms=(self._clock() - start) * 1000
        )
        self._screen_size = metrics["original_width"], metrics["original_height"]
        self._captured_at = start
        return data, self._prefetch.last_observation

    def screenshot(self):
        return self.observe_video()[0]

    def _execute_action(self, args):
        if args["action"] == "wait":
            return super()._execute_action(args)
        request_id = uuid.uuid4().hex
        payload = mobile_action(args)
        if args["action"] in ("swipe", "scroll"):
            payload["swipe_gesture"] = self.config.glide_mode
        if args["action"] == "open":
            match = self.launchers.resolve(args["text"])
            if match == "":
                self.last_execution = ambiguous_open_result()
                return dict(self.last_execution)
            if match:
                payload["packages"] = [match]
        self.last_execution = {"request_id": request_id, "dispatch_started": None}
        start = self._clock()
        reply = self.transport.request(
            kind="execute",
            arguments=payload,
            width=self.screen_size[0],
            height=self.screen_size[1],
        )
        wall = (self._clock() - start) * 1000
        if reply.get("error_code") == "APP_NOT_FOUND":
            self.last_execution = invalid_open_result(args["text"])
            return dict(self.last_execution)
        native = reply["native_total_ms"]
        self.last_execution.update(
            reply,
            implementation="shizuku-direct",
            tool_roundtrip_ms=wall,
            action_latency_ms=wall,
            transport_overhead_ms=max(0, wall - native),
            observation_required=True,
            page_wait={"mode": "model", "native_wait_ms": 0},
        )
        if reply["state"] == "failed" and reply.get("dispatch_started") is False:
            return dict(self.last_execution)
        if reply["state"] != "completed":
            raise PhoneActionError(reply.get("error", "App rejected action"))
        if "swipe_gesture" in payload:
            # Legacy apps ignore this field and always use D. Never repeat a completed swipe.
            actual = reply.get("swipe_gesture", "d")
            self.last_execution["swipe_gesture"] = actual
            if actual != payload["swipe_gesture"]:
                logging.warning("App executed %s instead of %s. Check the installed App version",
                                actual, payload["swipe_gesture"])
        return dict(self.last_execution)
