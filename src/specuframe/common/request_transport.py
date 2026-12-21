"""Base64 image caching and JSON encoding without changing model inputs."""
import base64
from hashlib import blake2b
from collections import OrderedDict
import json
from pathlib import Path
from urllib.parse import unquote, urlparse

try:
    import orjson
except ImportError:
    orjson = None


def encode_json(body):
    if orjson is not None:
        return orjson.dumps(body)
    return json.dumps(body, ensure_ascii=False, separators=(',', ':'), allow_nan=False).encode()


class ImageDataCache:
    """Per-client LRU, bounded by encoded bytes; overwritten files invalidate it."""
    def __init__(self, max_bytes=128 * 1024 * 1024):
        self.max_bytes = max_bytes
        self.entries = OrderedDict()
        self.bytes = 0
        self.hits = self.misses = 0

    @staticmethod
    def signature(p):
        s = p.stat()
        return s.st_dev, s.st_ino, s.st_size, s.st_mtime_ns, s.st_ctime_ns

    def data_url(self, url):
        if not url.startswith('file:'):
            return url
        p = Path(unquote(urlparse(url).path))
        key = str(p)
        sig = self.signature(p)
        old = self.entries.pop(key, None)
        if old is not None:
            self.bytes -= len(old[1])
            if old[0] == sig:
                self.entries[key] = old
                self.bytes += len(old[1])
                self.hits += 1
                return old[1]
        self.misses += 1
        mime = 'image/jpeg' if p.suffix.lower() in ('.jpg', '.jpeg') else 'image/png'
        data = f'data:{mime};base64,' + base64.b64encode(p.read_bytes()).decode()
        # Do not cache a file that changed while being read.
        if len(data) <= self.max_bytes and self.signature(p) == sig:
            while self.entries and self.bytes + len(data) > self.max_bytes:
                _, entry = self.entries.popitem(last=False)
                self.bytes -= len(entry[1])
            self.entries[key] = (sig, data)
            self.bytes += len(data)
        return data

    def messages(self, messages):
        # Copy only the containers whose file URL is being replaced. Strings and
        # unmodified history are read-only through request encoding.
        result = []
        for message in messages:
            content = message.get('content')
            if not isinstance(content, list):
                result.append(message)
                continue
            parts = []
            changed = False
            for part in content:
                if part.get('type') == 'image_url':
                    url = part['image_url']['url']
                    new_url = self.data_url(url)
                    if new_url is not url:
                        part = {**part, 'image_url': {**part['image_url'], 'url': new_url}}
                        changed = True
                parts.append(part)
            result.append({**message, 'content': parts} if changed else message)
        return result

    def clear(self):
        self.entries.clear()
        self.bytes = 0


class VllmImageCache:
    """References are local to a client, and only valid after a successful request.

    The immutable data URLs are already shared by ImageDataCache. Use them as
    content keys so a rewritten screenshot cannot reuse the old UUID. Retain
    only the previous successful prompt, not every screenshot in the run.
    """

    def __init__(self, *, namespace=None):
        self.confirmed = {}
        self.namespace = namespace

    def prepare(self, messages):
        from uuid import uuid4

        refs = {}
        encoded = []
        omitted = 0
        for message in messages:
            content = message.get("content")
            if not isinstance(content, list):
                encoded.append(message)
                continue
            parts = []
            for part in content:
                image = part.get("image_url")
                url = image.get("url") if isinstance(image, dict) else None
                if (part.get("type") != "image_url" or not isinstance(url, str)
                        or not url.startswith("data:image/") or "uuid" in part):
                    parts.append(part)
                    continue
                known = self.confirmed.get(url)
                uid = known or refs.get(url)
                if uid is None:
                    # Identity may be shared, but permission to omit bytes is
                    # local to each engine. Never derive IDs from mutable paths.
                    uid = (uuid4().hex if self.namespace is None else
                           blake2b(url.encode("ascii"), key=self.namespace, digest_size=16).hexdigest())
                refs[url] = uid
                if known:
                    omitted += 1
                parts.append(dict(part, uuid=uid, image_url=None if known else image))
            encoded.append(dict(message, content=parts))
        return encoded, refs, omitted

    @staticmethod
    def is_miss(exc):
        # Only a definite pre-inference cache miss is safe to retry here.
        if getattr(exc, "status_code", None) != 400:
            return False
        body = getattr(exc, "body", None)
        if not isinstance(body, dict):
            return False
        error = body.get("error", body)
        return (isinstance(error, dict)
                and "cache miss for image" in str(error.get("message", "")).lower())
