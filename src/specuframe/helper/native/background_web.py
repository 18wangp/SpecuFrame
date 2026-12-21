"""One instruction's asynchronous web evidence, owned by the Helper event loop."""

import asyncio
import inspect
import json
import time

from ..ordinary import ordinary_plan


def _web_requests(raw):
    if isinstance(raw, str):
        value = raw.strip()
        if value.startswith("```") and value.endswith("```"):
            value = value[3:-3].removeprefix("json").strip()
        try:
            raw = json.loads(value)
        except ValueError:
            return
    if not isinstance(raw, dict):
        return
    if not ("web_search" in raw or "web_fetch" in raw):
        return
    # Only launch a lookup alongside usable advice or a summary.
    ordinary_plan(raw)
    search = raw.get("web_search")
    queries = search.get("queries") if isinstance(search, dict) else None
    if (isinstance(queries, list) and 1 <= len(queries) <= 10
            and all(isinstance(q, str) and q.strip() for q in queries)):
        yield "web_search", {"queries": list(dict.fromkeys(q.strip() for q in queries))}
    fetch = raw.get("web_fetch")
    url = fetch.get("url") if isinstance(fetch, dict) else None
    if isinstance(url, str) and url.strip():
        yield "web_fetch", {"url": url.strip()}


class BackgroundWeb:
    def __init__(self):
        self.pending = {}
        self.ready = {}
        self.closed = False

    def close(self):
        self.closed = True
        self.ready.clear()
        for task in self.pending.values():
            task.cancel()

    def submit(self, client, raw):
        if self.closed or client.superseded_by:
            return
        for name, args in _web_requests(raw):
            key = name + " " + json.dumps(args, ensure_ascii=False)
            if key in self.pending or key in self.ready:
                continue
            if client.config.web_budget_enabled and client.used[name] >= client.LIMITS[name]:
                continue
            client.used[name] += 1
            self.pending[key] = asyncio.create_task(self._run(client, client.round, key, name, args))

    async def _run(self, client, review, key, name, args):
        started = time.monotonic()
        try:
            result = client.web.run(name, args, started + 30)
            content = await result if inspect.isawaitable(result) else result
        except Exception as exc:
            result = dict(content=f"{type(exc).__name__}: {exc}", is_error=True)
        else:
            result = dict(content=content, is_error=False)
            if not self.closed:
                self.ready[key] = f"联网结果（外部资料） {key}\n{content}"
        finally:
            self.pending.pop(key, None)
        client.log("tools.jsonl", dict(
            review=review, name=name, arguments=args, result=result, background=True,
            elapsed_ms=(time.monotonic() - started) * 1000, web_used=dict(client.used),
        ))

    def unseen(self, history):
        # Never consume on read. A speculative review can be discarded while
        # another branch needs exactly the same evidence for a stop decision.
        if not self.ready:
            return []
        seen = {block["text"] for row in history if row["role"] == "user"
                for block in row["content"] if block["type"] == "text"}
        return [dict(type="text", text=t) for t in self.ready.values() if t not in seen]
