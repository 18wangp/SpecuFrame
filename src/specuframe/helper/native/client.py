"""Python-owned DSH helper profile: persistent Messages loop, Files and web tools.

The synchronous PlannerAgent interface is retained; one owned asyncio loop runs
HTTP, cancellable parallel tools and image upload, without a Node IPC relay.
"""

from __future__ import annotations
import asyncio
import base64
import copy
import fcntl
import inspect
import json
import os
import threading
import time
from pathlib import Path
import httpx
from ...common.images import screenshot_name, validate_screenshot
from ...common.protocol import append_jsonl, read_jsonl
from ..prompts import review_system_prompt
from ..ordinary import ordinary_plan
from .context import system_text, runtime_text, clock_text
from .files import Files, atomic, BETA
from .images import ImageStore
from .stream import Translation, events
from .transport import check_response, retry_delay, ProviderError
from .web import TOOLS, WebTools
from .background_web import BackgroundWeb
from .qwen import review_format, unwrap_review
from .result_tools import RESULT_NAMES, help_tool, read_plan


def messages_endpoint(url):
    url = url.rstrip("/")
    if url.endswith("/messages"):
        return url
    if url in {"https://api.deepseek.com", "https://api.deepseek.com/v1"}:
        return "https://api.deepseek.com/anthropic/v1/messages"
    return url + ("/messages" if url.endswith("/v1") else "/v1/messages")


class PythonHelperClient:
    LIMITS = {"web_search": 2, "web_fetch": 1}
    FORMAT = 2

    def __init__(
        self, config, *, http_client=None, public_client=None, system_prompt=None, continuous=False,
        result_tools=False,
    ):
        self.config = config
        self.continuous = continuous
        # Only applied on the wire. Do not log device inventory in the session
        # checkpoint or make a changed set of installed apps prevent resumption.
        self.launcher_prompt = ""
        self.result_tools = result_tools
        if result_tools and not (continuous and config.provider == "deepseek"
                                 and config.prompt_profile == "general" and config.verification_mode == "delegate"):
            raise ValueError("Helper result tools require a delegated live DeepSeek session")
        self._parent = None
        self.superseded_by = None
        self.system_prompt = system_prompt or review_system_prompt(config, result_tools=result_tools)
        # DSH's workspace and file presentation rules do not apply to phone reviews.
        self.system = (self.system_prompt if config.prompt_profile == "general"
                       else system_text(self.system_prompt))
        self.model = config.model
        self.max_tokens = config.max_tokens
        self.endpoint = messages_endpoint(config.base_url)
        self.use_files = config.provider == "deepseek"
        key = os.getenv(config.api_key_env, "").strip()
        if not key and http_client is None:
            raise ValueError("Missing helper credential: " + config.api_key_env)
        self.root = config.work_dir / "python-helper"
        self.root.mkdir(parents=True, exist_ok=True)
        self.owner = (self.root / "session.lock").open("a")
        try:
            fcntl.flock(self.owner, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            self.owner.close()
            raise RuntimeError("Python helper session already has a live owner")
        self.log_lock = threading.Lock()
        self.predict_lock = threading.Lock()
        self.state_path = self.root / "session.json"
        try:
            state = self._recover()
            if state and (
                state.get("format") != self.FORMAT
                or state.get("model") != self.model
                # Live prompts are rebuilt from Dialogue. An empty parent journal
                # contains only web accounting and can survive a protocol change.
                or (state.get("system") != self.system and (not continuous or state.get("messages")))
                or state.get("endpoint") != self.endpoint
            ):
                raise ValueError(
                    "Session belongs to a different helper implementation/model/system/endpoint; use a new work directory"
                )
            self.history = state.get("messages", [])
            self.used = state.get("web_used", dict.fromkeys(self.LIMITS, 0))
            self.tool_state = state.get("tool_state", {})
            if set(self.used) != set(self.LIMITS) or any(
                type(v) != int or v < 0 for v in self.used.values()
            ):
                raise ValueError("Invalid web budget state")
            self.round = state.get("round", 0)
            self.last_user = state.get("last_user")
            self.last_clock = state.get("last_clock")
            self.last_message_time = state.get("last_message_time")
            self.runtime_added = state.get("runtime_added", False)
            self.images = ImageStore(self.root / "images")
            self.initial = True  # The step-zero marker is also used in historical timing reports.
            self.final = False
            self.closed = False
            self.last_metrics = self.last_response = None
            self.active = None
            self.loop = asyncio.new_event_loop()
            self.thread = threading.Thread(
                target=self._serve, name="python-helper-io", daemon=True
            )
            self.thread.start()
            headers = {
                "x-api-key": key,
                "authorization": "Bearer " + key,
                "anthropic-version": "2023-06-01",
                "user-agent": "deepseek-harness/0.0.1",
            }
            if config.provider == "qwen":
                # DashScope accepts one authentication scheme per request.
                headers.pop("authorization")
                headers["user-agent"] = "SpecuFrame/0.1"
            asyncio.run_coroutine_threadsafe(
                self._setup(http_client, public_client, headers), self.loop
            ).result()
            self.log(
                "configuration.jsonl",
                dict(
                    model=self.model,
                    endpoint=self.endpoint,
                    system=self.system,
                    tools=self._planning_tools(),
                    async_web=config.async_web,
                    prefetch_wait_ms=config.prefetch_wait_ms,
                    result_tools=result_tools,
                    image_policy=("dsh-normalization-and-request-image-v7-files-first"
                                  if self.use_files else "inline-base64"),
                    format=self.FORMAT,
                    at=time.time(),
                ),
            )
        except BaseException:
            if hasattr(self, "loop"):
                self.loop.call_soon_threadsafe(self.loop.stop)
                self.thread.join()
            self.owner.close()
            raise

    def _recover(self):
        # Journal commit is authoritative; ignore only an interrupted final write.
        journal = self.root / "session-events.jsonl"
        state = None
        if journal.exists():
            raw = journal.read_bytes()
            lines = raw.splitlines(keepends=True)
            valid = 0
            for i, line in enumerate(lines):
                if not line.endswith(b"\n") and i == len(lines) - 1:
                    break
                entry = json.loads(line)
                state = entry["state"]
                valid += len(line)
            if valid < len(raw):
                with journal.open("r+b") as f:
                    f.truncate(valid)
        if state is not None:
            return state
        return (
            json.loads(self.state_path.read_text()) if self.state_path.exists() else {}
        )

    def _serve(self):
        asyncio.set_event_loop(self.loop)
        self.loop.run_forever()
        self.loop.run_until_complete(self.loop.shutdown_asyncgens())
        self.loop.run_until_complete(self.loop.shutdown_default_executor())
        self.loop.close()

    async def _setup(self, http, public, headers):
        def adopt(client, default):
            if client is None:
                return httpx.AsyncClient(**default)
            if isinstance(client, httpx.AsyncClient):
                return client
            if isinstance(client._transport, httpx.MockTransport):
                result = httpx.AsyncClient(
                    transport=client._transport,
                    headers=client.headers,
                    timeout=self.config.timeout,
                )
                client.close()
                return result
            raise TypeError("Supply an AsyncClient (or a test MockTransport client)")

        # Leave custom gateways, other providers and public web requests alone.
        direct = (self.use_files and self.config.direct_api
                  and httpx.URL(self.endpoint).host == "api.deepseek.com")
        self.http = adopt(
            http,
            dict(
                headers=headers,
                trust_env=not direct,
                limits=httpx.Limits(keepalive_expiry=30),
                timeout=httpx.Timeout(self.config.timeout),
                follow_redirects=False,
            ),
        )
        self.public = adopt(public, dict(timeout=30, follow_redirects=False))
        self.files = Files(self.http, self.root, self.endpoint, self.log) if self.use_files else None
        self._claimed_images = set()
        self._prefetch = None
        self._promotions = set()
        self._inline_image = None
        self.background_web = BackgroundWeb()
        self.web = WebTools(
            self.http,
            self.public,
            # Never forward a DashScope credential to a DeepSeek search override.
            messages_endpoint(os.getenv("DEEPSEEK_SEARCH_BASE_URL", self.config.base_url))
            if self.config.provider == "deepseek" else self.endpoint,
            self.model,
            self.log,
            web_budget_enabled=self.config.web_budget_enabled,
        )

    def log(self, name, row):
        with self.log_lock:
            append_jsonl(self.root / name, row)

    def fork_review(self):
        # History is append-only. Share transport, image caches and task-wide
        # tool accounting, but keep speculative messages off the main journal.
        branch = copy.copy(self)
        branch._parent = self
        branch.history = list(self.history)
        branch.last_metrics = branch.last_response = None
        return branch

    def commit_review(self, branch):
        self.history = branch.history
        self.last_user = branch.last_user
        self.last_clock = branch.last_clock
        self.last_message_time = branch.last_message_time
        self.runtime_added = branch.runtime_added
        self.last_metrics, self.last_response = branch.last_metrics, branch.last_response
        self.save("review/commit")

    def save(self, kind="checkpoint"):
        if self._parent is not None:
            if kind.startswith("tool/"):
                self._parent.save(kind)
            return
        state = dict(
            format=self.FORMAT,
            model=self.model,
            endpoint=self.endpoint,
            system=self.system,
            messages=self.history,
            web_used=self.used,
            tool_state=self.tool_state,
            round=self.round,
            last_user=self.last_user,
            last_clock=self.last_clock,
            last_message_time=self.last_message_time,
            runtime_added=self.runtime_added,
        )
        with (self.root / "session-events.jsonl").open("a") as f:
            os.chmod(f.name, 0o600)
            f.write(
                json.dumps(
                    dict(kind=kind, time=time.time(), state=state), ensure_ascii=False
                )
                + "\n"
            )
            f.flush()
            os.fsync(f.fileno())
        atomic(self.state_path, state)

    def set_review_context(self, *, initial, final=False):
        self.initial, self.final = bool(initial), bool(final)

    @property
    def _classic_initial(self):
        return self.initial and not self.continuous and self.config.prompt_profile == "classic"

    def _planning_tools(self):
        if self.final:
            return []
        tools = [] if self.config.async_web else TOOLS
        if self.result_tools:
            return [*tools, help_tool(self.config.advice_mode == "always", async_web=self.config.async_web)]
        return tools

    def start_image_prefetch(self):
        """Watch published observations even while a previous review is streaming."""
        if self.use_files and self._prefetch is None:
            self._prefetch = asyncio.run_coroutine_threadsafe(self._watch_images(), self.loop)

    def prefetch_step(self, step, screenshot):
        """Schedule an immutable, committed observation on the transport loop."""
        def schedule():
            if self.closed:
                return
            task = asyncio.create_task(self._prefetch_image(step - 1, {"screenshot": screenshot}))
            self._promotions.add(task)
            task.add_done_callback(self._promotions.discard)

        if self.use_files and not self.closed:
            self.loop.call_soon_threadsafe(schedule)

    async def _promote_image(self, version):
        """Warm the file index for the next review, without editing saved history."""
        try:
            if not self.files.backoff_remaining:
                await self.files.resolve_all({version["attachmentId"]: version})
        except Exception as exc:
            self.log("prefetch.jsonl", dict(event="promotion_failed", error=str(exc)))

    async def _prefetch_image(self, n, obs):
        started = time.perf_counter()
        try:
            expected = self.config.work_dir / screenshot_name(n+1, obs["screenshot"])
            url = expected.as_uri()
            if url in self._claimed_images:
                return
            await asyncio.to_thread(validate_screenshot, obs["screenshot"], expected_path=expected)
            if url in self._claimed_images:
                return
            # Only populate content-addressed caches. The foreground still
            # reads and hashes the current file, and owns all conversation state.
            block = await asyncio.to_thread(self.images.admit, url)
            version = await asyncio.to_thread(self.images.version, block["source"])
            if url in self._claimed_images or self.files.backoff_remaining:
                return
            await self.files.resolve_all({version["attachmentId"]: version})
        except Exception as exc:
            self.log("prefetch.jsonl", dict(event="failed", step=n+1, error=str(exc)))
        else:
            self.log("prefetch.jsonl", dict(event="ready", step=n+1, at=time.time(),
                     elapsed_ms=(time.perf_counter()-started)*1000))

    async def _watch_images(self):
        offset = 0
        path = self.config.work_dir / "observations.jsonl"
        pending = set()
        # Bound decoding as well as uploads. Files.resolve_all also enforces
        # the global limit across prefetch, foreground reviews and promotions.
        async with asyncio.TaskGroup() as group:
            while True:
                try:
                    observations, offset = read_jsonl(path, offset)
                except (OSError, ValueError) as exc:
                    self.log("prefetch.jsonl", dict(event="watch_failed", error=str(exc)))
                    return
                for obs in observations:
                    if obs.get("initial"):
                        continue
                    if obs.get("final"):
                        return
                    n = obs.get("after_step")
                    if type(n) is not int or n < 0:
                        continue
                    if len(pending) >= self.files.UPLOAD_LIMIT:
                        _, pending = await asyncio.wait(pending, return_when=asyncio.FIRST_COMPLETED)
                    pending.add(group.create_task(self._prefetch_image(n, obs)))
                await asyncio.sleep(self.config.poll_interval)

    def close(self):
        if self.closed:
            return
        self.closed = True
        if self.active:
            self.active.cancel()

        async def shutdown():
            tasks = [t for t in asyncio.all_tasks() if t is not asyncio.current_task()]
            for task in tasks:
                task.cancel()
            await asyncio.gather(*tasks, return_exceptions=True)
            await self.http.aclose()
            await self.public.aclose()

        try:
            asyncio.run_coroutine_threadsafe(shutdown(), self.loop).result()
        finally:
            self.loop.call_soon_threadsafe(self.loop.stop)
            self.thread.join()
            self.owner.close()

    async def _content(self, content, *, claim=True):
        if isinstance(content, str):
            return [dict(type="text", text=content)]
        urls = [b["image_url"]["url"] for b in content if b["type"] == "image_url"]
        if len(urls) > 20:
            raise ValueError("DSH accepts at most 20 new images in one prompt")
        total = 0
        for url in urls:
            if url.startswith("file://"):
                from urllib.parse import urlparse, unquote

                total += Path(unquote(urlparse(url).path)).stat().st_size
            elif url.startswith("data:image/"):
                total += (len(url.split(",", 1)[1]) * 3) // 4
        if total > 200 * 1024**2:
            raise ValueError("New prompt images exceed the 200 MiB admission limit")
        if claim and self._prefetch is not None:
            self._claimed_images.update(url for url in urls if url.startswith("file://"))
        sem = asyncio.Semaphore(4)

        async def one(b):
            if b["type"] == "text":
                return dict(type="text", text=b["text"])
            if b["type"] != "image_url":
                raise ValueError("Unsupported helper input block: " + b["type"])
            async with sem:
                return await asyncio.to_thread(self.images.admit, b["image_url"]["url"])

        return await asyncio.gather(*(one(b) for b in content))

    def _append_evidence(self, blocks):
        ready = self.background_web.unseen(self.history) if self.config.async_web else []
        if blocks == self.last_user and not ready:
            return []
        old = self.last_user or []
        i = 0
        while i < min(len(old), len(blocks)) and old[i] == blocks[i]:
            i += 1
        new = blocks[i:] if i and i >= len(old) - 1 and self.history else blocks
        if ready:
            new = [*ready, *(new or blocks)]
        self.history.append(dict(role="user", content=new))
        self.last_user = blocks
        self.save("user/message")
        return new

    def _contexts(self, step):
        if self.continuous:
            return  # The direct session owns user messages, including the initial one.
        if not self.runtime_added and self.config.prompt_profile == "classic":
            self.history.append(
                dict(
                    role="user",
                    content=[dict(type="text", text=runtime_text(self.root))],
                )
            )
            self.runtime_added = True
        now = time.time()
        if (
            self.last_clock is None
            or now < self.last_clock
            or now - self.last_clock >= 600
        ):
            previous = self.last_message_time if step == 1 else self.last_clock
            self.history.append(
                dict(
                    role="user",
                    content=[
                        dict(
                            type="text",
                            text=clock_text(now, self.round, step, previous,
                                            general=self.config.prompt_profile == "general"),
                        )
                    ],
                )
            )
            self.last_clock = now
        self.save("context/pre-step")

    async def _versions(self, history=None):
        history = self.history if history is None else history
        sources = {}
        for m in history:
            for b in m["content"]:
                if b["type"] == "image":
                    sources["sha256:" + b["source"]["sha256"]] = b["source"]
        versions = {
            k: await asyncio.to_thread(self.images.version, v)
            for k, v in sources.items()
        }
        occurrences = [
            versions["sha256:" + b["source"]["sha256"]]
            for m in history
            for b in m["content"]
            if b["type"] == "image"
        ]
        if (
            len(occurrences) > 600
            or sum(v["bytes"] for v in occurrences) > 128 * 1024**2
        ):
            raise ProviderError(
                "DeepSeek request images exceed 600 images or 128 MiB",
                "IMAGE_OFFLOAD_REQUIRED",
            )
        return versions

    def _wire(self, versions, ids, *, history=None):
        inline_image = self._inline_image if history is None else None
        history = self.history if history is None else history
        messages = []
        inline_bytes = 0
        for m in history:
            content = []
            for b in m["content"]:
                if b["type"] == "image":
                    src = b["source"]
                    aid = "sha256:" + src["sha256"]
                    v = versions[aid]
                    # Desktop file paths and editing instructions only apply to DSH.
                    if self.config.prompt_profile != "general":
                        content.append(dict(type="text", text=self.images.handle(src, v)))
                    if ids is not None and aid in ids and b is not inline_image:
                        source = dict(type="file", file_id=ids[aid])
                    else:
                        data = base64.b64encode(v["data"]).decode()
                        inline_bytes += len(data)
                        source = dict(
                            type="base64", media_type=v["mediaType"], data=data
                        )
                    content.append(dict(type="image", source=source))
                elif b["type"] == "text" and not b.get("text"):
                    continue
                elif b["type"] == "tool_result":
                    item = copy.deepcopy(b)
                    if isinstance(item["content"], str):
                        item["content"] = (
                            [dict(type="text", text=item["content"])]
                            if item["content"]
                            else []
                        )
                    content.append(item)
                else:
                    content.append(copy.deepcopy(b))
            if not content:
                continue
            if not self.continuous and messages and messages[-1]["role"] == m["role"]:
                messages[-1]["content"].extend(content)
            else:
                messages.append(dict(role=m["role"], content=content))
        if inline_bytes > 20 * 1024**2:
            raise ProviderError(
                "Inline fallback exceeds the 20 MiB request image budget; no image was silently dropped",
                "IMAGE_OFFLOAD_REQUIRED",
            )
        pending = set()
        for m in messages:
            if m["role"] == "assistant":
                calls = [b["id"] for b in m["content"] if b["type"] == "tool_use"]
                pending = set(calls)
                if len(pending) != len(calls):
                    raise ProviderError(
                        "DeepSeek Messages duplicate tool call id", "INVALID_REQUEST"
                    )
            else:
                results = [b for b in m["content"] if b["type"] == "tool_result"]
                for r in results:
                    if r["tool_use_id"] not in pending:
                        raise ProviderError(
                            "Tool result has no matching call", "INVALID_REQUEST"
                        )
                    pending.remove(r["tool_use_id"])
                if pending:
                    raise ProviderError(
                        "Tool calls need immediate results", "INVALID_REQUEST"
                    )
                m["content"] = results + [
                    b for b in m["content"] if b["type"] != "tool_result"
                ]
        if pending:
            raise ProviderError("History ends with unresolved tools", "INVALID_REQUEST")
        return messages

    async def _stream(self, body, *, verification_metrics=None, on_text=None):
        started = time.perf_counter()
        drain_ms = drain_ok = None
        first = last = None
        advisory = self.result_tools and verification_metrics is None
        tr = Translation(recover_help=ordinary_plan if advisory else None)
        chunks = []
        content_types, requested_tools = [], []
        error = None
        encoded = json.dumps(
            body, ensure_ascii=False, separators=(",", ":"), allow_nan=False
        ).encode()
        serialize_ms = (time.perf_counter() - started) * 1000
        headers = {"content-type": "application/json"}
        if self.use_files:
            headers["anthropic-beta"] = BETA
        try:
            async with self.http.stream(
                "POST",
                self.endpoint,
                content=encoded,
                headers=headers,
                follow_redirects=False,
            ) as response:
                if not response.is_success:
                    await response.aread()
                    check_response(response)
                lines = response.aiter_lines()
                async for event in events(response, lines):
                    now = time.perf_counter()
                    if verification_metrics is None:
                        chunks.append(dict(elapsed_ms=(now - started) * 1000, event=event))
                    if tr.accept(event):
                        first = first or now
                        last = now
                    if verification_metrics is not None and event["type"] == "content_block_start":
                        # Count validated starts, including truncated tools dropped at message_stop.
                        block = tr.blocks[event["index"]]
                        content_types.append(block["type"])
                        if block["type"] == "tool_use":
                            name = block["name"]
                            known = name in self.LIMITS or (self.result_tools and name in RESULT_NAMES)
                            requested_tools.append(name if known else "unknown")
                    if on_text is not None:
                        block = event.get("content_block") or event.get("delta") or {}
                        if block.get("type") in ("text", "text_delta") and block.get("text"):
                            on_text(block["text"])
                    if tr.complete:
                        # Read trailing SSE lines to release a reusable HTTP connection.
                        # Do not make a valid response wait for an unbounded stream.
                        done = time.perf_counter()
                        try:
                            async with asyncio.timeout(0.05):
                                async for _ in lines:
                                    pass
                            drain_ok = True
                        except (TimeoutError, httpx.HTTPError):
                            drain_ok = False
                        drain_ms = (time.perf_counter() - done) * 1000
                        break
            return tr.finish()
        except BaseException as exc:
            error = dict(type=type(exc).__name__)
            if verification_metrics is None:
                error.update(code=getattr(exc, "code", None), message=str(exc))
            elif isinstance(exc, ProviderError):
                error.update(code=exc.code, status=exc.status)
            raise
        finally:
            usage = tr.usage
            out = usage.get("output_tokens", 0)
            metrics = dict(
                request_ms=(time.perf_counter() - started) * 1000,
                request_serialization_ms=serialize_ms,
                drain_ms=drain_ms, drain_ok=drain_ok,
                request_bytes=len(encoded),
                ttft_ms=(first - started) * 1000 if first else None,
                output_ms=(last - first) * 1000 if first and last else None,
                tpot_estimate_ms=(
                    (last - first) * 1000 / (out - 1)
                    if first and last and out > 1
                    else None
                ),
                prompt_tokens=sum(
                    usage.get(k, 0)
                    for k in (
                        "input_tokens",
                        "cache_read_input_tokens",
                        "cache_creation_input_tokens",
                    )
                ),
                completion_tokens=out,
                usage=usage,
                stop_reason=tr.stop,
                completed=tr.complete,
                response_id=tr.response_id,
                error=error,
            )
            if verification_metrics is not None:
                # A failed stream may never report usage. Missing counts are unknown.
                if "input_tokens" not in usage:
                    metrics["prompt_tokens"] = None
                metrics["completion_tokens"] = usage.get("output_tokens")
                metrics.update(
                    content_types=content_types,
                    tool_use_requested=bool(requested_tools) or tr.stop == "tool_use",
                    requested_tools=requested_tools,
                )
                verification_metrics.update(metrics)
            else:
                self.calls.append(metrics)
                self.log(
                    "model_calls.jsonl",
                    dict(
                        review=self.round,
                        call=len(self.calls),
                        metrics=metrics,
                        stream=chunks,
                    ),
                )

    def _can_inline(self, versions, missing):
        """Limit the Base64 fallback, counting repeated image occurrences."""
        extra = total = 0
        for message in self.history:
            for block in message["content"]:
                if block["type"] != "image":
                    continue
                aid = "sha256:" + block["source"]["sha256"]
                v = versions[aid]
                size = 4 * ((v["bytes"] + 2) // 3)
                if block is self._inline_image:
                    total += size
                elif aid in missing:
                    extra += size
        return extra <= 2 * 1024**2 and total + extra <= 20 * 1024**2

    async def _request(self, effort):
        versions = await self._versions()
        files = versions
        if self._inline_image is not None:
            aid = "sha256:" + self._inline_image["source"]["sha256"]
            if versions[aid]["bytes"] > 15 * 1024**2:
                self._inline_image = None  # Base64 would exceed the 20 MiB limit.
            else:
                self._promote_version = versions[aid]
                # Earlier occurrences of identical pixels still need their file ID.
                if not any(b is not self._inline_image and b["type"] == "image"
                           and b["source"]["sha256"] == self._inline_image["source"]["sha256"]
                           for m in self.history for b in m["content"]):
                    files = {k: v for k, v in versions.items() if k != aid}
        stale_retried = False
        attempt = 0
        while True:
            ids = None
            pending_inline = set()
            if self.use_files and files:
                t = time.perf_counter()
                try:
                    if self.continuous and self.config.prefetch_images and self._inline_image is not None:
                        ids = await self.files.resolve_all(
                            files, wait_ms=self.config.prefetch_wait_ms,
                            can_inline=lambda missing: self._can_inline(versions, missing),
                        )
                        pending_inline = files.keys() - ids.keys()
                    else:
                        ids = await self.files.resolve_all(files)
                except Exception as exc:
                    # Preserve the uploaded history if a single file fails.
                    try:
                        ids = self.files.cached_ids(files)
                    except OSError:
                        ids = {}
                    self.log(
                        "files-events.jsonl",
                        dict(
                            kind="inline-fallback",
                            error=str(exc),
                            code=getattr(exc, "code", None),
                        ),
                    )
                self.upload_ms += (time.perf_counter() - t) * 1000
            prep = time.perf_counter()
            body = dict(
                model=self.model,
                max_tokens=self.max_tokens,
                stream=True,
                system=self.system + self.launcher_prompt,
                messages=self._wire(versions, ids),
                thinking={"type": "disabled" if effort == "off" else "enabled"},
            )
            if tools := self._planning_tools():
                body["tools"] = tools
            if effort != "off":
                body["output_config"] = {"effort": effort}
            elif self.result_tools and tools:
                body["tool_choice"] = {"type": "any"}
            # Only the JSON planning protocol uses a schema. The delegated
            # finish stream is built separately and must remain plain text.
            if (self.config.provider == "qwen" and self.model == "qwen3.8-flash"
                    and self.config.prompt_profile == "general" and not self.final):
                body.setdefault("output_config", {})["format"] = review_format(
                    advice_required=self.config.advice_mode == "always", async_web=self.config.async_web
                )
            self.wire_ms += (time.perf_counter() - prep) * 1000
            logged = copy.deepcopy(body)
            logged["system"] = self.system
            for m in logged["messages"]:
                for b in m["content"]:
                    if b["type"] == "image" and b["source"]["type"] == "base64":
                        b["source"][
                            "data"
                        ] = "<image bytes stored in immutable local image store>"
            self.log(
                "requests.jsonl",
                dict(
                    review=self.round,
                    call=len(self.calls) + 1,
                    pending_inline=len(pending_inline),
                    body=logged,
                    image_versions=[
                        {
                            k: v[k]
                            for k in (
                                "attachmentId",
                                "variantId",
                                "mediaType",
                                "width",
                                "height",
                                "bytes",
                            )
                        }
                        for v in versions.values()
                    ],
                ),
            )
            # Let an in-flight stream drain. Do not launch further calls for
            # an obsolete branch (including provider retries or tool turns).
            if self.superseded_by:
                raise RuntimeError("Review superseded")
            try:
                assistant, stop = await self._stream(body)
                if stop == "end_turn" and "format" in body.get("output_config", {}):
                    texts = [block for block in assistant["content"] if block["type"] == "text"]
                    if len(texts) == 1:
                        texts[0]["text"] = unwrap_review(
                            texts[0]["text"],
                            advice_required=self.config.advice_mode == "always",
                        )
                return assistant, stop
            except Exception as exc:
                if self.superseded_by:
                    raise
                if (
                    ids is not None
                    and isinstance(exc, ProviderError)
                    and self.files.invalidate(versions, ids, exc.detail)
                ):
                    if not stale_retried:
                        stale_retried = True
                        continue
                if (
                    ids is not None
                    and isinstance(exc, ProviderError)
                    and exc.status == 400
                ):
                    exc.args = (
                        self.files.image_error_message(
                            self.history, versions, ids, str(exc), exc.detail
                        ),
                    )
                delay = retry_delay(exc, attempt)
                if delay is None:
                    raise
                self.log(
                    "retries.jsonl",
                    dict(
                        review=self.round,
                        attempt=attempt + 1,
                        delay_ms=delay * 1000,
                        code=getattr(exc, "code", type(exc).__name__),
                    ),
                )
                await asyncio.sleep(delay)
                attempt += 1

    async def _tool_results(self, calls, deadline):
        semaphore = asyncio.Semaphore(10)

        async def limited(call):
            async with semaphore:
                return await one(call)

        async def one(call):
            cid = call["id"]
            previous = self.tool_state.get(cid)
            if previous and previous.get("result"):
                return previous["result"]
            name = call["name"]
            start = time.perf_counter()
            error = False
            try:
                if name not in self.LIMITS:
                    raise ValueError("Unknown helper tool: " + str(name))
                if not previous:
                    if (
                        self.config.web_budget_enabled
                        and self.used[name] >= self.LIMITS[name]
                    ):
                        raise ValueError(
                            f"Task-wide {name} budget exhausted ({self.used[name]}/{self.LIMITS[name]}). No network request was sent. Do not retry this tool. Continue reviewing and planning with the existing web evidence and phone screenshots."
                        )
                    self.used[name] += 1
                    self.tool_state[cid] = dict(status="started", call=call)
                    self.save("tool/start")
                result = self.web.run(
                    name, call["input"], min(deadline, time.monotonic() + 30)
                )
                content = await result if inspect.isawaitable(result) else result
            except Exception as exc:
                error = True
                content = f"{type(exc).__name__}: {exc}"
            result = dict(
                type="tool_result", tool_use_id=cid, content=content, is_error=error
            )
            self.tool_state[cid] = dict(status="completed", call=call, result=result)
            self.last_message_time = time.time()
            self.save("tool/result")
            self.log(
                "tools.jsonl",
                dict(
                    review=self.round,
                    name=name,
                    arguments=call["input"],
                    result=result,
                    elapsed_ms=(time.perf_counter() - start) * 1000,
                    web_used=dict(self.used),
                ),
            )
            return result

        tasks = [asyncio.create_task(limited(call)) for call in calls]
        try:
            results = await asyncio.gather(*tasks)
        except BaseException:
            for t in tasks:
                t.cancel()
            await asyncio.gather(*tasks, return_exceptions=True)
            self._recover_tool_tail()
            raise
        self.history.append(dict(role="user", content=results))
        self.save("tool/results-attached")

    def _recover_tool_tail(self):
        """DSH session/repair.ts: report unknown outcomes; never blindly replay."""
        if not self.history or self.history[-1]["role"] != "assistant":
            return
        calls = [b for b in self.history[-1]["content"] if b["type"] == "tool_use"]
        if not calls:
            return
        results = []
        for call in calls:
            saved = self.tool_state.get(call["id"], {})
            result = saved.get("result")
            if result is None:
                content = (
                    "The tool call was interrupted after it was recorded, but no result was durably recorded. Its outcome is unknown. Decide whether to retry from the tool semantics: retry only if the operation is read-only or idempotent; if it may have side effects, first verify external state or ask the user. Do not retry blindly."
                    if saved
                    else "The tool call was interrupted before the Harness recorded it as started. Retry it if it is still needed."
                )
                result = dict(
                    type="tool_result",
                    tool_use_id=call["id"],
                    content=content,
                    is_error=True,
                )
                self.tool_state[call["id"]] = dict(
                    status="recovered", call=call, result=result
                )
            results.append(result)
        self.history.append(dict(role="user", content=results))
        self.save("tool/recovery")

    def predict(self, messages):
        if self.closed:
            raise RuntimeError("Python helper is closed")
        with self.predict_lock:
            self.active = asyncio.run_coroutine_threadsafe(
                self._predict(messages), self.loop
            )
            try:
                return self.active.result()
            finally:
                self.active = None

    async def _predict(self, messages):
        if not messages or messages[-1]["role"] != "user":
            raise ValueError("Expected new helper user evidence")
        started = time.perf_counter()
        deadline = time.monotonic() + self.config.timeout
        self.last_metrics = self.last_response = None
        self.calls = []
        self._inline_image = self._promote_version = None
        self.round += 1
        if self._parent is not None:
            self._parent.round = self.round
        self.wire_ms = self.upload_ms = 0
        prepare_ms = tool_ms = 0
        thinking = self.config.enable_thinking and (
            self._classic_initial
            or (
                self.config.final_enable_thinking
                if self.final
                else self.config.review_enable_thinking
            )
        )
        effort = self.config.reasoning_effort if thinking else "off"
        if thinking and not effort:
            raise ValueError("Missing reasoning_effort for " + self.config.provider)
        try:
            async with asyncio.timeout(self.config.timeout):
                prep = time.perf_counter()
                blocks = await self._content(messages[-1]["content"])
                prepare_ms = (time.perf_counter() - prep) * 1000
                self._recover_tool_tail()
                new_blocks = self._append_evidence(blocks)
                if self.use_files and self.config.inline_last_image and not self._classic_initial:
                    self._inline_image = next(
                        (b for b in reversed(new_blocks) if b["type"] == "image"), None
                    )
                step = 0
                while True:
                    step += 1
                    self._contexts(step)
                    assistant, stop = await self._request(effort)
                    self.history.append(assistant)
                    self.last_message_time = time.time()
                    self.save("assistant/message")
                    self.last_response = dict(
                        content=assistant["content"], stop_reason=stop
                    )
                    calls = [b for b in assistant["content"] if b["type"] == "tool_use"]
                    reply_text = "".join(b["text"] for b in assistant["content"] if b["type"] == "text")
                    web_only = calls and all(b["name"] in self.LIMITS for b in calls)
                    standalone_web = not self.final and not self.config.async_web
                    if self.result_tools and not (standalone_web and web_only and stop == "tool_use"):
                        output = read_plan(assistant, stop)
                        # Pair the terminal call for future turns. The acknowledgement
                        # never triggers another model request.
                        if calls:
                            assistant["content"] = [dict(calls[0], input=output)]
                            self.history.append(dict(role="user", content=[
                                dict(type="tool_result", tool_use_id=calls[0]["id"], content="已接收")
                            ]))
                        else:
                            assistant["content"] = [dict(type="text", text=json.dumps(output, ensure_ascii=False))]
                    elif calls and stop != "max_tokens":
                        if not standalone_web:
                            raise ValueError("Unexpected tool request")
                        if self.superseded_by:
                            raise RuntimeError("Review superseded")
                        t = time.perf_counter()
                        await self._tool_results(calls, deadline)
                        tool_ms += (time.perf_counter() - t) * 1000
                        continue
                    else:
                        if not self._classic_initial and not self.final and stop == "max_tokens":
                            raise ValueError("Incomplete ordinary review")
                        output = reply_text
                    if self.config.async_web and not self.final and stop != "max_tokens":
                        self.background_web.submit(self, calls[0]["input"] if calls else reply_text)
                    if (self._promote_version is not None and not self.final
                            and not (self.continuous and self.config.prefetch_images)):
                        task = asyncio.create_task(self._promote_image(self._promote_version))
                        self._promotions.add(task)
                        task.add_done_callback(self._promotions.discard)
                    return output
        finally:
            self.last_metrics = dict(
                provider=self.config.provider,
                harness="python",
                reasoning_effort=effort,
                review_latency_ms=(time.perf_counter() - started) * 1000,
                runtime_setup_ms=0,
                content_prepare_ms=prepare_ms,
                wire_prepare_ms=self.wire_ms,
                files_resolve_ms=self.upload_ms,
                inline_last_image=self._inline_image is not None,
                tool_ms=tool_ms,
                model_calls=self.calls,
                web_used=dict(self.used),
                prompt_tokens=sum(c["prompt_tokens"] for c in self.calls),
                completion_tokens=sum(c["completion_tokens"] for c in self.calls),
            )
            self.log(
                "reviews.jsonl",
                dict(
                    review=self.round,
                    initial=self.initial,
                    final=self.final,
                    metrics=self.last_metrics,
                ),
            )
