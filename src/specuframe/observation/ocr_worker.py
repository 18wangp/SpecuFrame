"""Single GPU, single outstanding BGR frame. Only the parent owns the shared slot."""
import json
import math
import mmap
from multiprocessing.connection import Connection
from pathlib import Path
import struct
import sys

import cv2
import numpy as np
import torch
import tensorrt as trt


class Engine:
    def __init__(self, runtime, path):
        self.engine = runtime.deserialize_cuda_engine(path.read_bytes())
        if self.engine is None:
            raise RuntimeError(f'Invalid OCR engine {path}')
        self.context = self.engine.create_execution_context()
        self.input, self.output = [self._bind(self.engine.get_tensor_name(i)) for i in range(2)]

    def _bind(self, name):
        if self.engine.get_tensor_dtype(name) != trt.float32:
            raise ValueError(f'Unexpected tensor type for {name}')
        tensor = torch.empty(tuple(self.context.get_tensor_shape(name)), device='cuda', dtype=torch.float32)
        if not self.context.set_tensor_address(name, tensor.data_ptr()):
            raise RuntimeError(f'Cannot bind tensor {name}')
        return tensor

    def __call__(self, image, widths=None):
        self.input.copy_(torch.from_numpy(image).to('cuda').permute(0, 3, 1, 2))
        self.input.mul_(1 / 127.5).sub_(1)
        if widths is not None:
            width = torch.as_tensor(widths, device='cuda')
            padding = torch.arange(image.shape[2], device='cuda')[None, :] >= width[:, None]
            self.input.masked_fill_(padding[:, None, None, :], 0)
        if not self.context.execute_async_v3(stream_handle=torch.cuda.current_stream().cuda_stream):
            raise RuntimeError('TensorRT OCR inference failed')
        return self.output


def boxes_on_frame(scores, width, height):
    """Horizontal DB rectangles in native video coordinates, without dilation."""
    h, w = scores.shape
    mask = cv2.compare(scores, .3, cv2.CMP_GT)
    contours = cv2.findContours(mask, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)[0]
    for contour in contours[:1000]:
        x, y, a, b = cv2.boundingRect(contour)
        if min(a, b) < 4 or cv2.mean(scores[y:y+b, x:x+a])[0] < .5:
            continue
        pad = .8 * (a-1) * (b-1) / (a+b-2)
        left = max(0, round((x-pad)*width/w))
        top = max(0, round((y-pad)*height/h))
        right = min(width-1, round((x+a-1+pad)*width/w))
        bottom = min(height-1, round((y+b-1+pad)*height/h))
        if right-left > 3 and bottom-top > 3:
            yield left, top, right, bottom


def decode(indices, scores, chars):
    last, text, total = -1, [], 0.
    for index, score in zip(indices, scores):
        if index and index != last:
            text.append(chars[index])
            total += score
        last = index
    return ''.join(text) if total >= .5 * len(text) else ''


class Recognizer:
    def __init__(self, root):
        self.chars = json.loads((root/'characters.json').read_text(encoding='utf8'))
        self.logger = trt.Logger(trt.Logger.ERROR)
        self.runtime = trt.Runtime(self.logger)
        self.detector, *self.groups = [
            Engine(self.runtime, root/f'tiny-{name}.plan')
            for name in ('det736', 'rec192', 'recLong', 'recWide')]
        # Warm every fixed shape, including rarely used wide lines.
        for engine in [self.detector] + self.groups:
            n, _, h, w = engine.input.shape
            result = engine(np.zeros((n, h, w, 3), np.uint8), None if engine is self.detector else [w]*n)
            if engine is not self.detector:
                if result.shape[-1] != len(self.chars):
                    raise ValueError('OCR vocabulary mismatch')
                scores, ids = result.max(-1)
                scores.tolist(), ids.tolist()
        torch.cuda.synchronize()

    def __call__(self, image):
        height, width = image.shape[:2]
        h, w = self.detector.input.shape[2:]
        scores = self.detector(cv2.resize(image, (w, h))[None])[0, 0].cpu().numpy()
        groups = [[] for _ in self.groups]
        for box in boxes_on_frame(scores, width, height):
            left, top, right, bottom = box
            length = math.ceil((right-left)*48/(bottom-top))
            for engine, group in zip(self.groups, groups):
                if length <= engine.input.shape[3] or engine is self.groups[-1]:
                    group.append((box, length))
                    break
        lines = []
        for engine, group in zip(self.groups, groups):
            n, _, h, w = engine.input.shape
            for offset in range(0, len(group), n):
                chunk = group[offset:offset+n]
                batch = np.zeros((n, h, w, 3), np.uint8)
                widths = [0]*n
                for i, ((l, t, r, b), length) in enumerate(chunk):
                    widths[i] = min(w, length)
                    cv2.resize(image[t:b, l:r], (widths[i], h), dst=batch[i, :, :widths[i]])
                scores, ids = engine(batch, widths).max(-1)
                for (box, _), indices, probs in zip(chunk, ids.tolist(), scores.tolist()):
                    text = decode(indices, probs, self.chars)
                    if text.strip():
                        lines.append((text, *box))
        return sorted(lines, key=lambda line: (line[2], line[1]))


def main():
    cv2.setNumThreads(1)
    torch.set_num_threads(1)
    with Connection(int(sys.argv[1])) as channel, mmap.mmap(int(sys.argv[2]), 0, access=mmap.ACCESS_READ) as pixels:
        recognize = Recognizer(Path(sys.argv[3]))
        channel.send_bytes(b'ready')
        while True:
            try:
                request = channel.recv_bytes(16)
            except EOFError:
                return
            pts, width, height = struct.unpack('>QII', request)
            image = np.ndarray((height, width, 3), np.uint8, buffer=pixels)
            result = recognize(image)
            del image
            channel.send_bytes(json.dumps((pts, result), ensure_ascii=False).encode())


if __name__ == '__main__':
    main()
