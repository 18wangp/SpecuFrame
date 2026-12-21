"""DSH Files API, durable index, upload sharing/recovery and inline fallback.

Port of llm-deepseek/{files-api,file-store,upload-index,request-files}.ts.
"""

import asyncio
import datetime
import fcntl
import hashlib
import json
import os
import re
import threading
import time
from pathlib import Path
from urllib.parse import quote
import httpx
from .transport import ProviderError, check_response

BETA = "files-api-2025-04-14"


def atomic(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(f".{os.getpid()}.{threading.get_ident()}.tmp")
    with temp.open("w") as f:
        os.chmod(temp, 0o600)
        json.dump(value, f, ensure_ascii=False)
        f.flush()
        os.fsync(f.fileno())
    temp.replace(path)


class FileIndex:
    def __init__(self, path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)

    def transaction(self, fn, *, write=True):
        with self.path.with_suffix(".lock").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            try:
                try:
                    state = json.loads(self.path.read_text())
                    records = state["records"]
                    if state["formatVersion"] != 3 or not isinstance(records, list):
                        raise ValueError()
                    keys = set()
                    for x in records:
                        if (
                            not re.fullmatch("[0-9a-f]{64}", x["scope"])
                            or any(
                                not re.fullmatch("sha256:[0-9a-f]{64}", x[k])
                                for k in ("attachmentId", "variantId")
                            )
                            or not isinstance(x["fileId"], str)
                            or not x["fileId"]
                        ):
                            raise ValueError()
                        if any(
                            type(x[k]) != int or x[k] < 0
                            for k in ("bytes", "createdAt", "expiresAt")
                        ):
                            raise ValueError()
                        key = (x["scope"], x["variantId"])
                        if key in keys:
                            raise ValueError()
                        keys.add(key)
                except (OSError, ValueError, KeyError, TypeError):
                    records = []
                result = fn(records)
                if write:
                    atomic(self.path, dict(formatVersion=3, records=records))
                return result
            finally:
                fcntl.flock(lock, fcntl.LOCK_UN)

    def available(self, scope):
        cutoff = time.time() * 1000 + 3600000
        return self.transaction(
            lambda records: {
                x["variantId"]: x["fileId"] for x in records
                if x["scope"] == scope and x["expiresAt"] > cutoff
            },
            write=False,
        )

    def commit(self, candidate):
        def update(records):
            old = next(
                (
                    x
                    for x in records
                    if x["scope"] == candidate["scope"]
                    and x["variantId"] == candidate["variantId"]
                ),
                None,
            )
            if old and old["expiresAt"] - time.time() * 1000 > 3600000:
                return old.copy(), False
            if old:
                records.remove(old)
            records.append(candidate)
            return candidate, True

        return self.transaction(update)

    def remove(self, scope, used):
        self.transaction(
            lambda r: r.__setitem__(
                slice(None),
                [
                    x
                    for x in r
                    if not (
                        x["scope"] == scope and (x["variantId"], x["fileId"]) in used
                    )
                ],
            )
        )


class Files:
    UPLOAD_LIMIT = 3

    def __init__(self, client, root, endpoint, log):
        self.client, self.api, self.log = (
            client,
            endpoint.removesuffix("/messages"),
            log,
        )
        self.index = FileIndex(Path(root) / "files-v3.json")
        headers = {
            k.lower(): v
            for k, v in client.headers.items()
            if k.lower() in ("authorization", "x-api-key")
        }
        self.scope = hashlib.sha256(
            (
                self.api
                + "\0"
                + json.dumps(sorted(headers.items()), separators=(",", ":"))
            ).encode()
        ).hexdigest()
        self.inflight = {}
        self.upload_slots = asyncio.Semaphore(self.UPLOAD_LIMIT)
        self.backoff_interval = 0
        self.backoff_remaining = 0
        self.cleanup_lock = asyncio.Lock()
        self.available_slots = 0

    async def request(self, method, path, **kwargs):
        response = await self.client.request(
            method,
            self.api + path,
            headers={"anthropic-beta": BETA},
            follow_redirects=False,
            **kwargs,
        )
        check_response(response)
        try:
            return response.json()
        except ValueError as exc:
            raise ProviderError(
                "DeepSeek Files API returned invalid JSON", "INVALID_RESPONSE"
            ) from exc

    def validate(self, data):
        try:
            if (
                not isinstance(data, dict)
                or data.get("type") != "file"
                or not data.get("id")
                or not isinstance(data["id"], str)
                or not data.get("filename")
                or not isinstance(data["filename"], str)
                or not isinstance(data.get("mime_type"), str)
                or type(data.get("size_bytes")) != int
                or data["size_bytes"] < 0
                or not isinstance(data.get("created_at"), str)
            ):
                raise ValueError()
            created = int(
                datetime.datetime.fromisoformat(
                    data["created_at"].replace("Z", "+00:00")
                ).timestamp()
            )
            if created < 0:
                raise ValueError()
            return dict(
                id=data["id"],
                filename=data["filename"],
                bytes=data["size_bytes"],
                created_at=created,
            )
        except (ValueError, TypeError, KeyError):
            raise ProviderError(
                "DeepSeek Files API returned invalid file metadata", "INVALID_RESPONSE"
            )

    async def delete(self, fid):
        result = await self.request("DELETE", "/files/" + quote(fid, safe=""))
        if result.get("id") != fid or result.get("type") != "file_deleted":
            raise ProviderError("Invalid file delete response", "INVALID_RESPONSE")

    async def reclaim(self):
        # Same ownership restriction as DSH; never delete files without dsh- names.
        async with self.cleanup_lock:
            if self.available_slots > 0:
                self.available_slots -= 1
                return True
            owned = []
            after = None
            while True:
                page = await self.request(
                    "GET",
                    "/files",
                    params={"limit": 1000, **({"after_id": after} if after else {})},
                )
                if (
                    not isinstance(page.get("data"), list)
                    or type(page.get("has_more")) != bool
                ):
                    raise ProviderError(
                        "Invalid files list response", "INVALID_RESPONSE"
                    )
                for item in page["data"]:
                    item = self.validate(item)
                    if item["filename"].startswith("dsh-"):
                        owned.append(item)
                owned = sorted(owned, key=lambda x: x["created_at"])[:100]
                last = page.get("last_id")
                if not page["has_more"] or not last or last == after:
                    break
                after = last
            for item in owned:
                await self.delete(item["id"])
            self.available_slots = max(0, len(owned) - 1)
            return bool(owned)

    async def upload(self, v):
        filename = f"dsh-{v['attachmentId'][7:23]}-{v['variantId'][7:15]}.{v['mediaType'].split('/')[1]}"
        reclaimed = False
        for attempt in range(3):
            try:
                raw = await self.request(
                    "POST",
                    "/files",
                    data={
                        "expires_after[anchor]": "created_at",
                        "expires_after[seconds]": "604800",
                    },
                    files={"file": (filename, v["data"], v["mediaType"])},
                )
                raw = self.validate(raw)
                if raw["bytes"] != len(v["data"]):
                    raise ProviderError(
                        "Upload response does not match submitted image",
                        "INVALID_RESPONSE",
                    )
                candidate = dict(
                    scope=self.scope,
                    attachmentId=v["attachmentId"],
                    variantId=v["variantId"],
                    fileId=raw["id"],
                    bytes=raw["bytes"],
                    createdAt=raw["created_at"] * 1000,
                    expiresAt=(raw["created_at"] + 604800) * 1000,
                )
                winner, accepted = self.index.commit(candidate)
                if not accepted:
                    try:
                        await self.delete(candidate["fileId"])
                    except Exception:
                        pass
                self.backoff_interval = self.backoff_remaining = 0
                return winner
            except ProviderError as exc:
                if attempt == 2:
                    raise
                if re.search(
                    "quota|storage|stored files|file count|too many files",
                    exc.detail,
                    re.I,
                ):
                    if reclaimed or not await self.reclaim():
                        raise
                    reclaimed = True
                elif exc.code == "RATE_LIMIT":
                    await asyncio.sleep(max(0.5, exc.retry_after or 0))
                else:
                    raise

    def cached_ids(self, versions):
        available = self.index.available(self.scope)
        return {aid: hit for aid, v in versions.items() if (hit := available.get(v["variantId"]))}

    async def resolve_all(self, versions, *, wait_ms=None, can_inline=None):
        if not versions:
            return {}
        cached = self.cached_ids(versions)
        missing = [(aid, v) for aid, v in versions.items() if aid not in cached]
        if not missing:
            return cached
        if self.backoff_remaining:
            self.backoff_remaining -= 1
            raise ProviderError(
                "DeepSeek Files API upload skipped after a timeout.",
                "FILES_API_SKIPPED",
            )
        sem = asyncio.Semaphore(self.UPLOAD_LIMIT)
        generation = self.backoff_interval

        async def one(aid, v):
            async with sem:

                async def bounded():
                    # Prefetch and foreground requests share the same three slots.
                    async with self.upload_slots:
                        async with asyncio.timeout(20):
                            return await self.upload(v)

                key = v["variantId"]
                task = self.inflight.get(key)
                if task is None:
                    task = asyncio.create_task(bounded())
                    self.inflight[key] = task

                    def done(finished):
                        if self.inflight.get(key) is finished:
                            self.inflight.pop(key)
                        if not finished.cancelled():
                            finished.exception()  # The last waiter may have left.

                    task.add_done_callback(done)
                try:
                    record = await asyncio.shield(task)
                    cached[aid] = record["fileId"]
                except (TimeoutError, httpx.TimeoutException):
                    if self.backoff_interval == generation:
                        self.backoff_interval = max(1, self.backoff_interval * 2)
                        self.backoff_remaining = self.backoff_interval
                    raise

        tasks = [asyncio.create_task(one(aid, v)) for aid, v in missing]
        try:
            if wait_ms is not None and can_inline is not None:
                done, pending = await asyncio.wait(
                    tasks, timeout=wait_ms / 1000, return_when=asyncio.FIRST_EXCEPTION
                )
                for task in done:
                    task.result()
                if pending and can_inline(versions.keys() - cached.keys()):
                    # Cancel just these waiters. Shielded uploads keep filling the cache.
                    for task in pending:
                        task.cancel()
                    await asyncio.gather(*pending, return_exceptions=True)
                    return cached
            await asyncio.gather(*tasks)
        except BaseException:
            for task in tasks:
                task.cancel()
            await asyncio.gather(*tasks, return_exceptions=True)
            raise
        return cached

    def invalidate(self, versions, ids, detail):
        if not re.search(
            r"\bfile(?:[_ -]?(?:id|api|not[_ -]?found|deleted|expired))?", detail, re.I
        ):
            return False
        if not re.search(
            r"expired|not[_ -]?found|deleted|do(?:es)? not exist|not created under (?:this|your) account|invalid.{0,20}file[_ -]?(?:id|api)|file[_ -]?(?:id|api).{0,20}invalid",
            detail,
            re.I,
        ):
            return False
        exact = {
            aid: fid
            for aid, fid in ids.items()
            if re.search(r"(?<![\w-])" + re.escape(fid) + r"(?![\w-])", detail)
        }
        selected = exact or ids
        self.index.remove(
            self.scope,
            {(versions[aid]["variantId"], fid) for aid, fid in selected.items()},
        )
        return True

    @staticmethod
    def image_error_message(history, versions, ids, message, detail):
        """request-files.ts: attribute rejection to normalized wire occurrences."""
        if not (
            re.search(
                r"(?:unsupported|invalid|cannot read|failed to (?:decode|process)).{0,40}image",
                detail,
                re.I,
            )
            or re.search(
                r"image.{0,40}(?:unsupported|invalid|cannot be decoded)", detail, re.I
            )
        ):
            return message
        candidates = []
        for index, item in enumerate(history, 1):
            image = 0
            for block in item["content"]:
                if block["type"] != "image":
                    continue
                image += 1
                aid = "sha256:" + block["source"]["sha256"]
                v = versions[aid]
                fact = (
                    f'"{aid}" at message {index}, image {image} '
                    f'({v["mediaType"]}, 8-bit {"sRGBA" if v["hasAlpha"] else "sRGB"}, {v["width"]}x{v["height"]})'
                )
                candidates.append((ids.get(aid), fact))
        exact = next(
            (
                fact
                for fid, fact in candidates
                if fid and re.search(r"(?<![\w-])" + re.escape(fid) + r"(?![\w-])", detail)
            ),
            None,
        )
        target = exact or (candidates[0][1] if len(candidates) == 1 else None)
        prefix = (
            f"DeepSeek rejected normalized image {target}: {message}. "
            if target
            else f"DeepSeek rejected a normalized request image: {message}. Candidate images: "
            + "; ".join(f for _, f in candidates)
            + ". "
        )
        return (
            prefix
            + "The provider rejected bytes already normalized by the harness; PNG, JPEG, WebP, and GIF remain supported input formats."
        )
