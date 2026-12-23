"""OpenAI-compatible vLLM, native tool calls, per-engine image acknowledgements."""

import asyncio
import base64
import json
import os
from time import monotonic
import httpx

from ..common.actions import validate_tool_call
from ..common.helper_text import without_web_links
from ..common.request_transport import ImageDataCache, VllmImageCache, encode_json
from ..common.tool_schema import get_tools, history_call_messages
from ..prompts.executor import VIDEO_OCR_GUIDANCE, observation_parts, system_prompt
from ..executor.pool import Pool


def tool_result(row):
    result = row.get("result", {})
    return result.get("error") or result.get("state", "unknown")


def messages(system, history):
    out = [dict(role="system", content=system)]
    for row in history:
        kind = row["kind"]
        if kind == "step":
            n, frame = row["step"], row["frame"]
            parts = observation_parts(frame["screenshot"], f"Step {n}", frame.get("ui_tree"))
            out.append(dict(role="user", content=parts))
            out.extend(
                history_call_messages(
                    dict(
                        step_id=n,
                        tool_call=dict(name="mobile_use", arguments=row["action"]),
                        model_tool_result=tool_result(row),
                    )
                )
            )
        else:
            prefix = {"review": "Help: ", "reply": "Helper: ", "summary": "历史摘要："}
            text = without_web_links(row["text"]) if kind == "review" else row["text"]
            if text:
                out.append(dict(role="user", content=prefix.get(kind, "") + text))
    return out


def current(request):
    frame = request.observation.data
    mime = "image/jpeg" if frame.image.startswith(b"\xff\xd8") else "image/png"
    url = "data:" + mime + ";base64," + base64.b64encode(frame.image).decode("ascii")
    parts = [
        dict(type="text", text=f"Step {request.step.step_id}"),
        dict(type="image_url", image_url=dict(url=url)),
    ]
    if frame.tree:
        label = (
            "OCR"
            if frame.tree.get("source") == "ocr"
            else ("Text observation" if frame.tree.get("source") == "image_only" else "UI tree")
        )
        parts.append(dict(type="text", text=label + " for this step:\n" + frame.tree["text"]))
    return dict(role="user", content=parts)


def _followup_instruction(step):
    """All candidates for the first step after a new turn see the same reminder."""
    if step.instruction_id <= 1:
        return None
    for row in reversed(step.history):
        if row["kind"] == "step":
            break
        if row["kind"] == "user":
            # The recorded boundary survives compaction.
            if (row.get("instruction") == step.instruction_id
                    and row.get("after") == step.step_id - 1):
                return row["text"]
            break
    return None


class Qwen:
    def __init__(self, cfg, session, apps="", transport=None):
        self.cfg, self.e = cfg, cfg.executor
        self.trace = session.trace
        self.pool = Pool(self.e.instances)
        if (
            len(set(url.rstrip("/") for url in self.e.endpoints)) != self.e.instances
            or len(self.e.endpoints) != self.e.instances
        ):
            raise ValueError("Configure one distinct endpoint per executor instance")
        self.system = "\n".join(
            (system_prompt(cfg.helper.enabled), VIDEO_OCR_GUIDANCE, cfg.preferences, apps)
        ).strip()
        self.tools = get_tools(
            delegate=cfg.helper.enabled, prompt_profile="general", completion_tool="answer"
        )
        key = os.getenv(self.e.api_key_env)
        headers = {"Authorization": "Bearer " + key} if key else {}
        self.http = httpx.AsyncClient(
            headers=headers, timeout=self.e.timeout, trust_env=False, transport=transport
        )
        self.images = ImageDataCache()
        salt = os.urandom(24)
        self.refs = [
            VllmImageCache(namespace=salt if cfg.cache.shared else os.urandom(24))
            for _ in self.e.endpoints
        ]
        self.prefix = {}
        self.seen = {}
        self.baseline = {}

    async def counters(self, index):
        base = self.e.endpoints[index].rstrip("/").removesuffix("/v1")
        metrics = (await self.http.get(base + "/metrics", timeout=4)).raise_for_status().text
        # Process counters may include other clients. Do not attribute them to any one request.
        data = {}
        for line in metrics.splitlines():
            if not line or line.startswith("#"):
                continue
            name = line.split("{", 1)[0].split()[0].lower()
            if "lmcache" not in name and "external_prefix_cache" not in name:
                continue
            if not name.endswith(("_total", "_sum", "_count")):
                continue
            if not any(
                token in name
                for token in ("hit", "retrieve", "transfer", "lookup", "load", "query", "queries")
            ):
                continue
            try:
                value = float(line.rsplit("}", 1)[-1].split()[0 if "}" in line else 1])
            except (IndexError, ValueError):
                continue
            data[name] = data.get(name, 0) + value
        return data

    async def check(self):
        async def probe(index, base):
            response = await self.http.get(base.rstrip("/") + "/models")
            rows = response.raise_for_status().json()["data"]
            row = next((r for r in rows if r["id"] == self.e.model), None)
            if row is None:
                raise RuntimeError(f"Wrong executor model on instance {index}")
            if self.cfg.cache.shared:
                # Only query the inference server's own metrics, never forward a key elsewhere.
                self.baseline[index] = await self.counters(index)
                if not self.baseline[index]:
                    raise RuntimeError(f"No KV connector metrics on instance {index}")
            return row.get("root"), row.get("max_model_len")

        rows = await asyncio.gather(*(probe(i, url) for i, url in enumerate(self.e.endpoints)))
        if self.cfg.cache.shared and (len(rows) < 2 or len(set(rows)) != 1):
            raise RuntimeError("Shared cache requires compatible executor replicas")

    def score(self, lane, history):
        def estimate(index):
            old = self.prefix.get(index, ())
            total = 0
            for a, b in zip(old, history):
                if a != b:
                    # The real receipt adds timing and transport metadata to an
                    # optimistic step. Only its rendered text is in the prefix.
                    if (
                        a["kind"] != "step"
                        or b["kind"] != "step"
                        or tool_result(a) != tool_result(b)
                        or dict(a, result=b.get("result")) != b
                    ):
                        return total
                total += 900 if a["kind"] == "step" else len(a.get("text", "")) // 2 + 3
            if len(history) > len(old) and index in self.seen:
                row = history[len(old)]
                if row["kind"] == "step" and self.seen[index] == (row["step"], row.get("frame_id")):
                    total += 900
            return total

        local = estimate(lane)
        best = max(map(estimate, self.prefix), default=0) if self.cfg.cache.shared else 0
        return max(local, best), local

    async def _send(self, lane, history, request=None):
        started = monotonic()
        rows = messages(self.system, history)
        if request:
            rows.append(current(request))
            if request.feedback:
                rows.append(dict(role="user", content=request.feedback))
            instruction = _followup_instruction(request.step)
            if instruction:
                rows.append(dict(role="user", content="用户最新指令：" + instruction))
        elif rows[-1]["role"] == "tool":
            rows.pop()  # Receipt is not known yet.
        rows = self.images.messages(rows)
        cache = self.refs[lane]
        url = self.e.endpoints[lane].rstrip("/") + "/chat/completions"
        for attempt in range(2):
            wire, refs, omitted = cache.prepare(rows)
            body = dict(
                model=self.e.model,
                tools=self.tools,
                messages=wire,
                stream=True,
                stream_options=dict(include_usage=True),
                chat_template_kwargs=dict(enable_thinking=False),
                max_tokens=512 if request else 1,
            )
            if request:
                body.update(temperature=1.0, top_p=0.95, top_k=20, min_p=0.0,
                            presence_penalty=0.0, repetition_penalty=1.0)
            else:
                body.update(temperature=0, add_generation_prompt=False)
            name, arguments, finish = "", "", None
            usage, first = {}, None
            async with self.http.stream(
                "POST", url, content=encode_json(body), headers={"Content-Type": "application/json"}
            ) as response:
                if response.status_code == 400 and omitted and not attempt:
                    if b"cache miss for image" in (await response.aread()).lower():
                        cache.confirmed.clear()
                        continue
                response.raise_for_status()
                async for line in response.aiter_lines():
                    if not line.startswith("data:"):
                        continue
                    raw = line[5:].strip()
                    if raw == "[DONE]":
                        break
                    chunk = json.loads(raw)
                    usage = chunk.get("usage") or usage
                    for choice in chunk.get("choices", []):
                        finish = choice.get("finish_reason") or finish
                        for call in choice.get("delta", {}).get("tool_calls") or []:
                            if call.get("index", 0):
                                raise ValueError("Multiple tool calls")
                            first = first or monotonic()
                            fn = call.get("function", {})
                            name += fn.get("name") or ""
                            if (
                                request
                                and request.on_terminal
                                and fn.get("name")
                                and name in ("answer", "interact")
                            ):
                                await request.on_terminal(name)
                            arguments += fn.get("arguments") or ""
            if not finish or (request and finish not in ("stop", "tool_calls")):
                raise ValueError("Incomplete inference")
            if not request and usage.get("completion_tokens") != 1:
                raise ValueError("Warmup not confirmed by engine")
            cache.confirmed = refs
            self.prefix[lane] = history
            if request:
                self.seen[lane] = (request.step.step_id, request.observation.frame_id)
            else:
                self.seen.pop(lane, None)
            now = monotonic()
            stats = dict(
                tokens=usage.get("prompt_tokens", 0),
                output_tokens=usage.get("completion_tokens"),
                cached=(usage.get("prompt_tokens_details") or {}).get("cached_tokens"),
                refs=omitted,
                duration_ms=(now - started) * 1000,
                ttft_ms=((first or now) - started) * 1000,
            )
            if not request:
                self.trace("prefill", lane=lane, **stats)
                return
            schema = next(
                (t["function"] for t in self.tools if t["function"]["name"] == name), None
            )
            if not schema:
                raise ValueError("Unadvertised tool")
            args = json.loads(arguments)
            params = schema["parameters"]
            if (
                not isinstance(args, dict)
                or set(params.get("required", [])) - args.keys()
                or (args.keys() - params.get("properties", {}).keys())
            ):
                raise ValueError("Invalid tool arguments")
            call = validate_tool_call(
                dict(name=name, arguments=args), directional_swipe=False, short_interact=False
            )
            return call["arguments"], stats

    async def predict(self, request):
        return await self._send(request.instance, request.step.history, request)

    async def warm(self, lane, history):
        async with self.pool.locks[lane], asyncio.timeout(self.e.timeout):
            await self._send(lane, history)

    async def close(self):
        try:
            for i, before in self.baseline.items():
                try:
                    after = await self.counters(i)
                    delta = {
                        key: after[key] - v
                        for key, v in before.items()
                        if key in after and after[key] >= v
                    }
                    self.trace("external_cache", lane=i, scope="server", delta=delta)
                except httpx.HTTPError:
                    self.trace("external_cache_unavailable", lane=i)
        finally:
            await self.http.aclose()
