"""Isolate GPU dependencies from the phone/video process. One frame in flight."""
import json
import mmap
from multiprocessing.connection import Pipe
import os
from pathlib import Path
import struct
import subprocess
import time

ROOT = Path(__file__).resolve().parent
# Scrcpy max_size is 1216 on either axis, including after rotation.
SLOT_BYTES = 1216 * 1216 * 3


def screenshot_box(box, frame_size, screenshot_size):
    """Full-frame resize, no crop/letterbox. Round only after model normalization."""
    normalized = []
    for i, value in enumerate(box):
        source, target = frame_size[i % 2], screenshot_size[i % 2]
        pixel = min(target, max(0, value * target / source))
        normalized.append(round(pixel * 1000 / target))
    return normalized


def observation(lines, frame, size):
    text = []
    for value, left, top, right, bottom in lines:
        box = screenshot_box((left, top, right, bottom), frame.size, size)
        if not value.strip() or box[0] >= box[2] or box[1] >= box[3]:
            continue
        bounds = ','.join(map(str, box))
        text.append(f'V{len(text)+1} {json.dumps(value, ensure_ascii=False)} box=[{bounds}]')
    # "available" refers to actionable UI-tree nodes, never OCR labels.
    return dict(source='ocr', available=False, screen=None, text='\n'.join(text), lines=len(text),
                frame_pts_us=frame.pts_us, frame_size=list(frame.size), screenshot_size=list(size))


class VideoOCR:
    def __init__(self):
        from av.video.reformatter import VideoReformatter
        self.convert = VideoReformatter()
        home = Path(os.environ.get('SPECUFRAME_OCR_DIR', Path.home()/'.local/share/specuframe/ocr')).resolve()
        env = dict(os.environ, PYTHONPATH=str(home/'lib'),
                   LD_LIBRARY_PATH=str(home/'lib/tensorrt_libs') + os.pathsep + os.environ.get('LD_LIBRARY_PATH', ''),
                   OMP_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1')
        self.proc = None
        self.pipe, child = Pipe()
        fd = os.memfd_create('video-ocr')
        try:
            os.ftruncate(fd, SLOT_BYTES)
            self.slot = mmap.mmap(fd, SLOT_BYTES)
            self.proc = subprocess.Popen(
                [str(home/'venv/bin/python'), '-B', str(ROOT/'ocr_worker.py'),
                 str(child.fileno()), str(fd), str(home)], env=env, pass_fds=(child.fileno(), fd))
        except BaseException:
            self.close()
            raise
        finally:
            child.close()
            os.close(fd)

    def ready(self, stop):
        deadline = time.monotonic() + 30
        while not stop.is_set():
            if self.pipe.poll(.05):
                if self.pipe.recv_bytes(32) != b'ready':
                    raise RuntimeError('Unexpected video OCR startup response')
                from av import VideoFrame
                from .video_observation import Frame
                # Include lazy ndarray imports, IPC and the detector readback.
                image = VideoFrame(560, 1216, 'yuv420p')
                for plane in image.planes:
                    plane.update(bytes(plane.buffer_size))
                self.recognize(Frame(0, image), (544, 1216), timeout=5)
                return True
            if time.monotonic() > deadline:
                raise TimeoutError('Video OCR startup timed out')
        return False

    def recognize(self, frame, size, *, timeout=.25):
        start = time.monotonic()
        image = self.convert.reformat(frame.image, format='bgr24', threads=1).to_ndarray()
        # Single producer. The slot is not reused until this PTS is acknowledged.
        if not image.flags.c_contiguous:
            image = image.copy()
        view = memoryview(image).cast('B')
        self.slot[:len(view)] = view
        self.pipe.send_bytes(struct.pack('>QII', frame.pts_us, *frame.size))
        if not self.pipe.poll(timeout):
            raise TimeoutError('Video OCR unresponsive')
        pts, lines = json.loads(self.pipe.recv_bytes(1024*1024))
        if pts != frame.pts_us:
            raise ValueError('Video OCR frame mismatch')
        result = observation(lines, frame, size)
        result['ocr_ms'] = (time.monotonic()-start)*1000
        return result

    def close(self):
        self.pipe.close()
        if hasattr(self, 'slot'):
            self.slot.close()
        if self.proc:
            try:
                self.proc.wait(timeout=.2)
            except subprocess.TimeoutExpired:
                self.proc.kill()
                self.proc.wait()


def recognize_screenshot(worker, data):
    """Recognize the actual fallback bytes. The IPC correlation ID is not a video PTS."""
    from hashlib import sha256
    from io import BytesIO
    from av import VideoFrame
    from PIL import Image
    from .video_observation import Frame

    with Image.open(BytesIO(data), formats=['JPEG', 'PNG']) as image:
        size = image.size
        if image.width * image.height > 4096 * 4096:
            raise ValueError("Screenshot too large")
        if image.width * image.height * 3 > SLOT_BYTES:
            image.thumbnail((1216, 1216), Image.Resampling.BILINEAR)
        frame = Frame(time.monotonic_ns(), VideoFrame.from_image(image.convert('RGB')))
    result = worker.recognize(frame, size)
    if (result.pop('frame_pts_us') != frame.pts_us or tuple(result['frame_size']) != frame.size
            or tuple(result['screenshot_size']) != size):
        raise ValueError("Mismatched screenshot OCR")
    result['screenshot_sha256'] = sha256(data).hexdigest()
    return result
