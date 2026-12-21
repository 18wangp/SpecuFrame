"""Match scrcpy presentation timestamps to a staged DSH tree on the device clock."""
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from io import BytesIO
from pathlib import Path
import base64
import hashlib
import os
import socket
import struct
import subprocess
import threading
import time
import uuid

from typing import TYPE_CHECKING, Union

from PIL import Image

if TYPE_CHECKING:
    from av import VideoFrame

from ..common.images import screenshot_size

SERVER = Path(os.getenv('SPECUFRAME_PHONE_DIR', Path.home()/'.local/share/specuframe/phone')) / 'runtime/scrcpy-5.1.jar'
SHA256 = '7adb82c9634e015df3b34d7eef44a2a0fde4cd2a5d302a886e438e47f15c1739'
SIGNAL_SERVER = SERVER.with_name("scrcpy-5.1-signal.jar")
SIGNAL_SHA256 = '97b33d232a646b72b00493c3ef672e138989f464f380c9f5dd2259766a04b795'
SIGNAL_TAG = (1 << 64) - 1
SIGNAL_PACKET = struct.Struct(">QQQQIII")
MAX_SKEW_US = 50_000
WINDOW_US = 500_000


class NoMatch(RuntimeError):
    """This observation must be retried through the regular capture path."""


@dataclass(frozen=True)
class Frame:
    pts_us: int
    image: Union[Image.Image, "VideoFrame"]
    decoded_ns: int = field(default_factory=time.monotonic_ns, compare=False)

    @property
    def size(self):
        return self.image.width, self.image.height


class FrameWindow:
    def __init__(self, capacity=32):
        self.frames = deque(maxlen=capacity)
        # Timestamp pairs only. The frame itself may have left the three-frame
        # window by the time a phone rejection crosses the control socket.
        self.arrivals = deque(maxlen=2048)
        self.condition = threading.Condition()
        self.epoch = 0
        self.generation = 0
        self.failure = None

    def advance(self):
        with self.condition:
            self.epoch += 1
            self.generation += 1
            self.frames.clear()
            self.condition.notify_all()

    def fail(self, reason):
        with self.condition:
            self.failure = reason
            self.condition.notify_all()

    def push(self, frame):
        with self.condition:
            if self.frames:
                last = self.frames[-1]
                if frame.pts_us < last.pts_us or frame.size != last.size:
                    self.generation += 1
                    self.frames.clear()
            while self.frames and frame.pts_us - self.frames[0].pts_us > WINDOW_US:
                self.frames.popleft()
            self.frames.append(frame)
            self.arrivals.append((frame.decoded_ns, frame.pts_us))
            self.condition.notify_all()

    def latest(self, epoch, timeout=.075):
        """No tree clock to align. Use the most recent frame in this action."""
        with self.condition:
            self.condition.wait_for(lambda: self.frames or self.failure or epoch != self.epoch, timeout)
            if self.failure or epoch != self.epoch or not self.frames:
                raise NoMatch(self.failure or 'no current frame')
            return self.frames[-1]

    def nearest(self, info, timeout=.075):
        begin, end = info['tree_start_us'], info['tree_end_us']
        target = (begin + end) // 2
        floor = info['floor_us']
        if not 0 <= floor <= begin <= end or end-begin > 250_000:
            raise NoMatch('invalid tree interval')
        deadline = time.monotonic() + timeout
        with self.condition:
            while True:
                if self.failure:
                    raise NoMatch(self.failure)
                if self.epoch != info['epoch']:
                    raise NoMatch('action changed')
                remaining = deadline - time.monotonic()
                if (self.frames and self.frames[-1].pts_us >= target) or remaining <= 0:
                    break
                self.condition.wait(remaining)
            candidates = [f for f in self.frames if f.pts_us >= floor and
                          abs(f.pts_us - target) <= MAX_SKEW_US]
            if not candidates:
                raise NoMatch('no fresh frame in this action')
            best = min(candidates, key=lambda f: (abs(f.pts_us-target), -f.pts_us))
            w, h = best.image.size
            if abs(w * info['height'] / (h * info['width']) - 1) > .02:
                raise NoMatch('video geometry changed')
            return best


def _connect(address, serial, name):
    host, port = address.removeprefix('tcp:').rsplit(':', 1)
    sock = socket.create_connection((host, int(port)), timeout=2)
    try:
        sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        for service in ('host:transport:' + serial, 'localabstract:' + name):
            data = service.encode()
            sock.sendall(f'{len(data):04x}'.encode() + data)
            reply = b''
            while len(reply) < 4:
                part = sock.recv(4 - len(reply))
                if not part:
                    raise ConnectionError('scrcpy socket closed')
                reply += part
            if reply != b'OKAY':
                raise ConnectionError('scrcpy socket unavailable')
        sock.settimeout(None)  # An unchanged display may stop producing frames.
        return sock
    except BaseException:
        sock.close()
        raise


class ScrcpyStream:
    """One video-only connection per phone lease. No control channel or frame files."""
    def __init__(self, adb, connection, *, capacity=32, max_fps=30, bit_rate=2_000_000,
                 keep_yuv=False, capture_signal=False):
        self.keep_yuv = keep_yuv
        self.capture_signal = capture_signal
        self._reply = None
        self._request_id = 0
        self.window = FrameWindow(capacity)
        self.sock = self.process = self.thread = None
        self.adb = [adb, '-s', connection['serial']]
        self.env = dict(os.environ, ADB_SERVER_SOCKET=connection['adb_server'])
        sid = uuid.uuid4().hex[:7]
        self.remote = f'/data/local/tmp/ma-video-{sid}.jar'
        server, digest = (SIGNAL_SERVER, SIGNAL_SHA256) if capture_signal else (SERVER, SHA256)
        if hashlib.sha256(server.read_bytes()).hexdigest() != digest:
            raise RuntimeError('Invalid scrcpy 5.1 server digest')
        import av
        self.decoder = av.CodecContext.create('h264', 'r')
        self.decoder.thread_count = 1
        self.av = av
        try:
            subprocess.run(self.adb + ['push', str(server), self.remote], env=self.env,
                           capture_output=True, check=True, timeout=10)
            cmd = (f'CLASSPATH={self.remote} app_process / com.genymobile.scrcpy.Server 5.1 '
                   f'scid={sid} tunnel_forward=true audio=false control=false cleanup=false '
                   'send_device_meta=false send_dummy_byte=false send_stream_meta=false '
                   f'video_codec=h264 video_bit_rate={int(bit_rate)} max_size=1216 '
                   f'max_fps={int(max_fps)} power_on=false')
            if capture_signal:
                # A repeated PTS does not identify a SurfaceTexture input buffer.
                cmd += ' video_codec_options=repeat-previous-frame-after:long=0'
            self.process = subprocess.Popen(self.adb + ['shell', cmd], env=self.env,
                                            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            until = time.monotonic() + 4
            while self.process.poll() is None and time.monotonic() < until:
                try:
                    self.sock = _connect(connection['adb_server'], connection['serial'],
                                         'scrcpy_' + sid.zfill(8))
                    break
                except OSError:
                    time.sleep(.06)
            if not self.sock:
                raise ConnectionError('scrcpy startup failed')
            self.thread = threading.Thread(target=self._read, name='phone-video', daemon=True)
            self.thread.start()
            with self.window.condition:
                self.window.condition.wait_for(lambda: self.window.frames or self.window.failure, 3)
                if self.window.failure or not self.window.frames:
                    raise ConnectionError(self.window.failure or 'no initial video frame')
        except BaseException:
            self.close()
            raise

    def capture_status(self, timeout=.150):
        """Single caller per feed. The reply is ordered with the encoded frames on the same socket."""
        if not self.capture_signal or not self.sock or self.window.failure:
            raise NoMatch("capture signal unavailable")
        self._request_id += 1
        request = self._request_id
        start = time.monotonic()
        try:
            self.sock.sendall(struct.pack('>Q', request))
        except OSError as exc:
            raise NoMatch("capture signal unavailable") from exc
        with self.window.condition:
            self.window.condition.wait_for(lambda: self.window.failure or
                    (self._reply and self._reply[0] == request), timeout)
            elapsed = time.monotonic() - start
            if self.window.failure or not self._reply or self._reply[0] != request or elapsed > timeout:
                raise NoMatch("capture signal timed out")
            _, seq, pts, now, width, height, rotation = self._reply
        if not seq or not 0 < pts <= now:
            raise NoMatch("capture signal invalid")
        return dict(capture_sequence=seq, capture_pts_us=pts, confirmed_us=now, width=width,
                    height=height, rotation=rotation, signal_ms=elapsed*1000)

    def _read(self):
        try:
            with self.sock.makefile('rb') as stream:
                header = b''
                while True:
                    tag, length = struct.unpack('>QI', stream.read(12))
                    if not 0 < length <= 10_000_000:
                        raise ValueError('invalid video packet size')
                    data = stream.read(length)
                    if len(data) != length:
                        raise EOFError()
                    if tag == SIGNAL_TAG and self.capture_signal:
                        with self.window.condition:
                            self._reply = SIGNAL_PACKET.unpack(data)
                            self.window.condition.notify_all()
                        continue
                    if tag & (1 << 62):
                        header = data
                        continue
                    packet = self.av.Packet(header + data)
                    header = b''
                    packet.pts = tag & ((1 << 61) - 1)
                    for frame in self.decoder.decode(packet):
                        if frame.pts is not None:
                            self.window.push(Frame(frame.pts, frame if self.keep_yuv else frame.to_image()))
        except Exception as exc:
            self.window.fail('video ended: ' + type(exc).__name__)

    def disconnect(self):
        if self.sock:
            try:
                self.sock.shutdown(socket.SHUT_RDWR)
            except OSError:
                pass
            self.sock.close()
            self.sock = None

    def close(self):
        self.disconnect()
        if self.thread:
            self.thread.join(timeout=2)
        if self.process:
            try:
                self.process.wait(timeout=1)
            except subprocess.TimeoutExpired:
                self.process.terminate()
                try:
                    self.process.wait(timeout=2)
                except subprocess.TimeoutExpired:
                    self.process.kill()
                    self.process.wait()
        try:
            subprocess.run(self.adb + ['shell', 'rm', '-f', self.remote], env=self.env,
                           capture_output=True, timeout=3)
        except (OSError, subprocess.TimeoutExpired):
            pass


def _jpeg(image):
    out = BytesIO()
    image.save(out, format='JPEG', quality=92)
    return out.getvalue()


def _png(image):
    out = BytesIO()
    image.save(out, format='PNG', compress_level=1)
    return out.getvalue()


def observe(window, transport, caller, config):
    start = time.monotonic()
    epoch = window.epoch
    info = transport.request(kind='video_tree', caller=caller, epoch=epoch,
                             monitor=config.click_change_monitor, ocr=config.ocr_fallback_observation)
    tree_done = time.monotonic()
    if info['epoch'] != epoch:
        raise NoMatch('wrong action response')
    frame = window.nearest(info)
    matched = time.monotonic()
    original = info['width'], info['height']
    size = screenshot_size(*original, config.screenshot_max_pixels, config.screenshot_resize_factor)
    image = frame.image.resize(size, Image.Resampling.BILINEAR)
    request = dict(kind='video_commit', token=info['token'], epoch=epoch, pts_us=frame.pts_us)
    payload = b''
    if info['needs_ocr']:
        payload = _jpeg(image)
    elif config.click_change_monitor:
        payload = _jpeg(image.resize((144, round(144*original[1]/original[0])), Image.Resampling.BILINEAR))
    if payload:
        request['jpeg'] = base64.b64encode(payload).decode('ascii')
    if window.epoch != epoch:
        raise NoMatch('action changed before commit')
    ready = time.monotonic()
    # Only the compact phone copy is lossy. Keep the model input at decoded video quality.
    with ThreadPoolExecutor(max_workers=1, thread_name_prefix='video-png') as encoder:
        future = encoder.submit(_png, image)
        result = transport.request(**request)
        committed = time.monotonic()
        png = future.result()
    done = time.monotonic()
    if window.epoch != epoch or (result['available'] and result['screen'] != info['screen']):
        raise NoMatch('stale published observation')
    ref = result.pop('click_reference_id', None)
    if config.click_change_monitor and not ref:
        raise NoMatch('missing click reference')
    delta = frame.pts_us - (info['tree_start_us'] + info['tree_end_us']) // 2
    timing = dict(action_epoch=epoch, frame_pts_us=frame.pts_us, action_floor_us=info['floor_us'],
                  tree_start_us=info['tree_start_us'], tree_end_us=info['tree_end_us'],
                  frame_tree_delta_ms=delta/1000, tree_rpc_ms=(tree_done-start)*1000,
                  match_wait_ms=(matched-tree_done)*1000, prepare_ms=(ready-matched)*1000, png_tail_ms=(done-committed)*1000,
                  commit_ms=(committed-ready)*1000, return_jpeg_bytes=len(payload))
    metrics = dict(source='scrcpy-h264', frame_codec='video_png', click_reference_id=ref,
                   original_width=original[0], original_height=original[1], width=size[0], height=size[1],
                   png_bytes=len(png), roundtrip_ms=(done-start)*1000, **timing)
    result.update(captured_at=time.time(), roundtrip_ms=metrics['roundtrip_ms'], video=timing)
    return png, result, metrics


def observe_image(window, transport, geometry, config):
    """Image only, including when the phone validates freshness or stores a click reference."""
    start = time.monotonic()
    epoch = window.epoch
    frame = window.latest(epoch)
    selected = time.monotonic()
    original = geometry['width'], geometry['height']
    w, h = frame.image.size
    if abs(w * original[1] / (h * original[0]) - 1) > .02:
        raise NoMatch('video geometry changed')
    size = screenshot_size(*original, config.screenshot_max_pixels, config.screenshot_resize_factor)
    image = frame.image.resize(size, Image.Resampling.BILINEAR)
    request = dict(kind='video_image', pts_us=frame.pts_us, monitor=config.click_change_monitor,
                   width=original[0], height=original[1], rotation=geometry['rotation'])
    if config.click_change_monitor:
        thumbnail = image.resize((144, round(144*original[1]/original[0])), Image.Resampling.BILINEAR)
        request['jpeg'] = base64.b64encode(_jpeg(thumbnail)).decode('ascii')
    ready = time.monotonic()
    if window.epoch != epoch:
        raise NoMatch('action changed before image submission')
    with ThreadPoolExecutor(max_workers=1, thread_name_prefix='video-png') as encoder:
        future = encoder.submit(_png, image)
        result = transport.request(**request)
        committed = time.monotonic()
        png = future.result()
    done = time.monotonic()
    if window.epoch != epoch or frame.pts_us < result['floor_us']:
        raise NoMatch('image belongs to a previous action')
    ref = result.get('click_reference_id')
    if config.click_change_monitor and not ref:
        raise NoMatch('missing click reference')
    return png, dict(source='scrcpy-h264', frame_codec='video_png', image_only=True,
                     click_reference_id=ref, action_epoch=epoch, frame_pts_us=frame.pts_us,
                     action_floor_us=result['floor_us'], frame_age_ms=result['frame_age_ms'],
                     original_width=original[0], original_height=original[1], width=size[0], height=size[1],
                     png_bytes=len(png), match_wait_ms=(selected-start)*1000,
                     prepare_ms=(ready-selected)*1000, commit_ms=(committed-ready)*1000,
                     png_tail_ms=(done-committed)*1000, roundtrip_ms=(done-start)*1000)
