"""Port of DSH web-search-deepseek, web-fetch-http and tool-web execution.

HTML conversion is the unmodified pinned DSH/Turndown/GFM implementation,
executed in-process by QuickJS. Transport limits follow the DSH profile.
"""

import asyncio
import codecs
import re
import time
from ada_url import URL
import httpx
from .render import DshRenderer
from .transport import check_response

TOOLS = [
    dict(
        name="web_fetch",
        description="Fetch the content of a specific HTTP(S) URL and return it decoded to text.",
        input_schema=dict(
            type="object",
            properties={
                "url": dict(type="string", description="The HTTP(S) URL to fetch.")
            },
            required=["url"],
        ),
    ),
    dict(
        name="web_search",
        description="Search the web for current information. Returns an optional summary answer and a list of source URLs.",
        input_schema=dict(
            type="object",
            properties={
                "queries": dict(
                    type="array",
                    description="1–10 search queries; their results are merged.",
                    items={"type": "string"},
                )
            },
            required=["queries"],
        ),
    ),
]


def search_sources(response):
    blocks = response.get("content", [])
    results = [b for b in blocks if b.get("type") == "web_search_tool_result"]
    if not results:
        raise ValueError(
            "DeepSeek returned no web_search_tool_result blocks; the request may not have triggered native web search"
        )
    snippets = {}
    for b in blocks:
        if b.get("type") == "text":
            for c in b.get("citations", []):
                if c.get("url") and c.get("cited_text"):
                    snippets.setdefault(c["url"], c["cited_text"])
    sources = []
    seen = set()
    for b in results:
        if not isinstance(b.get("content", []), list):
            raise ValueError(
                "DeepSeek native web search returned an error instead of result blocks"
            )
        for r in b.get("content", []):
            if (
                r.get("type") != "web_search_result"
                or not r.get("url")
                or r["url"] in seen
            ):
                continue
            seen.add(r["url"])
            s = {"url": r["url"]}
            for k, v in [
                ("title", r.get("title")),
                ("snippet", r.get("snippet") or snippets.get(r["url"])),
                ("publishedAt", r.get("page_age")),
            ]:
                if v:
                    s[k] = v
            sources.append(s)
    return sources


def merge_results(groups):
    seen = set()
    out = []
    for rank in range(max(map(len, groups), default=0)):
        for g in groups:
            if rank < len(g) and g[rank]["url"] not in seen:
                seen.add(g[rank]["url"])
                out.append(g[rank])
    return dict(
        sources=out[:10], truncated=len(out) > 10 or any(len(g) > 10 for g in groups)
    )


def format_sources(groups):
    result = merge_results(groups)
    return DshRenderer().search(result), result["sources"]


def valid_url(url):
    if (
        not isinstance(url, str)
        or len(url.encode("utf-16-le", "surrogatepass")) // 2 > 2048
    ):
        raise ValueError("URL exceeds the maximum length of 2048")
    p = URL(url)
    if p.protocol not in ("http:", "https:") or not p.hostname:
        raise ValueError("Only http and https are allowed")
    if p.username or p.password:
        raise ValueError("credentials in URLs are not allowed")
    return p.protocol, p.hostname, p.port


def decode_body(data, content_type, truncated):
    # WHATWG encoding labels, including its Latin-1 -> Windows-1252 mapping.
    import webencodings

    match = re.search(r';\s*charset\s*=\s*"?([^";]+)"?', content_type, re.I)
    label = match[1].strip().lower() if match else "utf-8"
    encoding = webencodings.lookup(label)
    fatal = False
    if encoding is None:
        if any(
            (e := webencodings.lookup(x)) is not None and e.name == "utf-8"
            for x in re.split(r"[\s,]+", label)
        ):
            encoding = webencodings.lookup("utf-8")
            fatal = True
        else:
            raise ValueError(f'unsupported charset "{label}"')
    # TextDecoder uses a leading BOM in preference to its default encoding.
    if data.startswith(codecs.BOM_UTF8):
        data = data[3:]
        name = "utf-8"
    elif data.startswith(codecs.BOM_UTF16_LE):
        data = data[2:]
        name = "utf-16-le"
    elif data.startswith(codecs.BOM_UTF16_BE):
        data = data[2:]
        name = "utf-16-be"
    else:
        name = encoding.codec_info.name
    decoder = codecs.getincrementaldecoder(name)(
        errors="strict" if fatal else "replace"
    )
    return decoder.decode(data, final=not (fatal and truncated))


class WebTools:
    def __init__(self, api, public, endpoint, model, log, *, web_budget_enabled=True):
        self.web_budget_enabled = web_budget_enabled
        self.api, self.public, self.endpoint, self.model, self.log = (
            api,
            public,
            endpoint,
            model,
            log,
        )
        self.renderer = DshRenderer()

    async def run(self, name, args, deadline):
        if not isinstance(args, dict):
            raise ValueError("Tool arguments must be an object")
        async with asyncio.timeout(max(0.001, min(30, deadline - time.monotonic()))):
            if name == "web_search":
                q = args.get("queries")
                if (
                    not isinstance(q, list)
                    or not 1 <= len(q) <= 10
                    or any(not isinstance(x, str) or not x.strip() for x in q)
                ):
                    raise ValueError("queries must contain 1–10 non-empty strings")
                queries = list(dict.fromkeys(q))
                tasks = [asyncio.create_task(self.search(query)) for query in queries]
                try:
                    groups = await asyncio.gather(*tasks)
                except BaseException:
                    for task in tasks:
                        task.cancel()
                    await asyncio.gather(*tasks, return_exceptions=True)
                    raise
                return self.renderer.search(merge_results(groups))
            if name == "web_fetch":
                url = args.get("url")
                if not isinstance(url, str) or not url.strip():
                    raise ValueError("url must be a non-empty string")
                return self.renderer.fetch(await self.fetch(url))
            raise ValueError("Unknown web tool: " + name)

    async def search(self, query):
        search_tool = dict(type="web_search_20250305", name="web_search")
        if self.web_budget_enabled:
            search_tool["max_uses"] = 5
        body = dict(
            model=self.model,
            max_tokens=4096,
            messages=[
                dict(
                    role="user",
                    content=[
                        dict(
                            type="text",
                            text="Perform a web search for the query: " + query,
                        )
                    ],
                )
            ],
            tools=[search_tool],
            thinking={"type": "disabled"},
        )
        start = time.perf_counter()
        self.log("search_dispatch.jsonl", dict(endpoint=self.endpoint, body=body))
        response = await self.api.post(
            self.endpoint,
            json=body,
            headers={
                "user-agent": "deepseek-harness/0.0.1",
                "accept": "application/json",
            },
            follow_redirects=False,
        )
        check_response(response)
        data = response.json()
        self.log(
            "search_requests.jsonl",
            dict(
                query=query,
                request_ms=(time.perf_counter() - start) * 1000,
                response=data,
            ),
        )
        return search_sources(data)

    async def fetch(self, url):
        origin = valid_url(url)
        url = URL(url).href
        for hop in range(6):
            # No API credentials or cookie persistence, as in the anonymous DSH fetcher.
            request = self.public.build_request(
                "GET",
                url,
                headers={
                    "user-agent": "deepseek-harness/0.0.1 (+https://github.com/deepseek-ai)",
                    "accept": "text/html,application/xhtml+xml,text/*;q=0.9,application/json;q=0.8",
                },
            )
            for h in ("authorization", "x-api-key", "cookie"):
                request.headers.pop(h, None)
            response = await self.public.send(
                request, stream=True, follow_redirects=False
            )
            try:
                if response.status_code in (301, 302, 303, 307, 308):
                    if hop == 5:
                        raise ValueError("exceeded the maximum of 5 redirects")
                    location = response.headers.get("location")
                    if location is None:
                        raise ValueError("redirect response without a Location header")
                    target = URL(location, url).href
                    if valid_url(target) != origin:
                        raise ValueError(
                            "cross-origin redirect is not followed automatically; retry against that URL directly"
                        )
                    url = target
                    continue
                ct = response.headers.get("content-type", "")
                mime = ct.split(";", 1)[0].strip().lower()
                if not (
                    mime.startswith("text/")
                    or mime in ("application/json", "application/xml")
                    or mime.endswith(("+xml", "+json"))
                ):
                    raise ValueError(f'unsupported content type "{ct or "unknown"}"')
                try:
                    declared = float(response.headers.get("content-length", "nan"))
                except ValueError:
                    declared = float("nan")
                if declared > 5_000_000:
                    raise ValueError("response exceeds the maximum of 5000000 bytes")
                data = bytearray()
                truncated = False
                async for chunk in response.aiter_bytes():
                    remaining = 5_000_000 - len(data)
                    if len(chunk) > remaining:
                        data.extend(chunk[:remaining])
                        truncated = True
                        break
                    data.extend(chunk)
                text = decode_body(bytes(data), ct, truncated)
                units = text.encode("utf-16-le", "surrogatepass")
                if len(units) > 200_000:
                    text = units[:200_000].decode("utf-16-le", "surrogatepass")
                    truncated = True
                return dict(
                    url=str(response.url),
                    statusCode=response.status_code,
                    body=dict(
                        kind=(
                            "html"
                            if mime in ("text/html", "application/xhtml+xml")
                            else "text"
                        ),
                        content=text,
                    ),
                    truncated=truncated,
                )
            finally:
                await response.aclose()
