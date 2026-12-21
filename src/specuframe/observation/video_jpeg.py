"""Direct JPEG Q95 encoding of PyAV frames without an intermediate RGB image."""

import ctypes as ct
from ctypes.util import find_library
from functools import lru_cache

_TJSAMP_420 = 2


@lru_cache(maxsize=1)
def _turbojpeg():
    # The turbojpeg wheel links libturbojpeg but its Python API only handles
    # packed pixels. Resolve the planar API from that dependency or a system lib.
    try:
        import turbojpeg
        lib = ct.CDLL(turbojpeg.__file__)
        getattr(lib, 'tjCompressFromYUVPlanes')
    except (ImportError, OSError, AttributeError):
        path = find_library('turbojpeg')
        if not path:
            raise OSError('libturbojpeg unavailable; install requirements-video.txt')
        lib = ct.CDLL(path)
    ptr, integer, size = ct.c_void_p, ct.c_int, ct.c_ulong
    lib.tjInitCompress.argtypes = []
    lib.tjInitCompress.restype = ptr
    lib.tjCompressFromYUVPlanes.argtypes = [
        ptr, ct.POINTER(ptr), integer, ct.POINTER(integer), integer, integer,
        ct.POINTER(ptr), ct.POINTER(size), integer, integer,
    ]
    lib.tjCompressFromYUVPlanes.restype = integer
    lib.tjFree.argtypes = [ptr]
    lib.tjFree.restype = None
    lib.tjDestroy.argtypes = [ptr]
    lib.tjDestroy.restype = integer
    return lib


class YuvJpegEncoder:
    """One compressor and scaler per background worker, released on shutdown."""

    def __init__(self):
        from av.video.reformatter import VideoReformatter

        self._scale = VideoReformatter()
        self._lib = _turbojpeg()
        self._handle = self._lib.tjInitCompress()
        if not self._handle:
            raise RuntimeError('Cannot initialize TurboJPEG')

    def encode(self, frame, width, height):
        if not self._handle:
            raise RuntimeError('JPEG encoder is closed')
        # JPEG expects full-range samples. Keep the reformatted frame alive
        # throughout the native call and pass the actual padded plane strides.
        image = self._scale.reformat(frame, width=width, height=height, format='yuvj420p',
                                     interpolation='BILINEAR', threads=1)
        planes = image.planes
        if (image.format.name != 'yuvj420p' or (image.width, image.height) != (width, height)
                or len(planes) != 3 or any(p.line_size < p.width for p in planes)):
            raise ValueError('Unexpected planar JPEG input')
        buffers = (ct.c_void_p * 3)(*(p.buffer_ptr for p in planes))
        strides = (ct.c_int * 3)(*(p.line_size for p in planes))
        data = ct.c_void_p()
        length = ct.c_ulong()
        try:
            status = self._lib.tjCompressFromYUVPlanes(
                self._handle, buffers, width, strides, height, _TJSAMP_420,
                ct.byref(data), ct.byref(length), 95, 0)
            if status or not data.value or not length.value:
                raise RuntimeError('Planar JPEG compression failed')
            return ct.string_at(data, length.value)
        finally:
            if data.value:
                self._lib.tjFree(data)

    def close(self):
        if self._handle:
            self._lib.tjDestroy(self._handle)
            self._handle = None
