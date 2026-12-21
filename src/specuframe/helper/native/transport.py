"""DSH llm-deepseek transport classification and llm/retry-policy port."""

import email.utils
import re
import math
import random
import time
import httpx


class ProviderError(RuntimeError):
    def __init__(
        self,
        message,
        code,
        *,
        status=None,
        retry_after=None,
        detail="",
        request_id=None,
    ):
        super().__init__(message)
        self.code, self.status, self.retry_after, self.detail, self.request_id = (
            code,
            status,
            retry_after,
            detail,
            request_id,
        )


def retry_after(headers):
    value = headers.get("retry-after", "")
    try:
        delay = (
            float(value)
            if re.fullmatch(r"\d+(?:\.\d+)?", value)
            else email.utils.parsedate_to_datetime(value).timestamp() - time.time()
        )
    except (ValueError, TypeError, OverflowError):
        try:
            delay = email.utils.parsedate_to_datetime(value).timestamp() - time.time()
        except (TypeError, ValueError, OverflowError):
            return None
    return delay if math.isfinite(delay) and delay > 0 else None


def provider_error(raw, status=None, headers=None):
    headers = headers or {}
    error = raw.get("error", {}) if isinstance(raw, dict) else {}
    if not isinstance(error, dict):
        error = {}
    message = (
        error.get("message")
        or f'DeepSeek Messages request failed ({status or "stream error"})'
    )
    detail = " ".join(
        str(error[k])
        for k in ("type", "code", "message")
        if isinstance(error.get(k), str)
    )
    typ = error.get("type")
    quota = any(
        re.search(p, detail, re.I)
        for p in (
            r"\binsufficient[\s_-]+(?:quota|balance|credits?)\b",
            r"\b(?:quota|usage[\s_-]+limit)[\s_-]+(?:exceeded|exhausted|reached)\b",
            r"\bexceed(?:ed|s)?[\s_-]+(?:(?:your|the)[\s_-]+)?(?:current[\s_-]+)?quota\b",
            r"\b(?:balance|credits?)[\s_-]+(?:exhausted|depleted)\b",
            r"\bout[\s_-]+of[\s_-]+(?:credits?|budget)\b",
        )
    )
    context = any(
        re.search(p, detail, re.I)
        for p in (
            r"(?:^|[^a-z0-9])context[\s_-](?:length|window)[\s_-](?:exceed(?:ed|s)?|overflow(?:ed)?|limit[\s_-]exceeded)(?:$|[^a-z0-9])",
            r"\b(?:maximum|max)(?:\s+(?:allowed|supported))?\s+context\s+(?:length|window)\b",
            r"\b(?:request|prompt|input|messages?)\s+(?:is\s+|are\s+)?too\s+(?:large|long)\s+for\s+(?:(?:this|the)\s+)?(?:model(?:'s)?\s+)?context(?:\s+window)?\b",
            r"\b(?:input|prompt|request)\s+(?:is\s+)?too\s+(?:long|large)\s+for\s+(?:this|the)\s+model\b",
            r"\b(?:input|prompt|request|messages?)\b.{0,40}\b(?:exceed(?:s|ed)?|overflows?|is\s+larger\s+than)\b.{0,40}\b(?:the\s+)?(?:model(?:'s)?\s+)?context(?:\s+(?:length|window))?\b",
        )
    )
    if status in (401, 403) or typ in ("authentication_error", "permission_error"):
        code = "AUTH"
    elif quota or status == 402:
        code = "QUOTA"
    elif status == 429 or typ == "rate_limit_error":
        code = "RATE_LIMIT"
    elif context:
        code = "CONTEXT_WINDOW_EXCEEDED"
    elif status in (400, 413) or typ == "invalid_request_error":
        code = "INVALID_REQUEST"
    elif (status is not None and status >= 500) or typ in (
        "api_error",
        "overloaded_error",
    ):
        code = "SERVER"
    else:
        code = "SERVER" if status is None else f"HTTP_{status}"
    return ProviderError(
        message,
        code,
        status=status,
        retry_after=retry_after(headers),
        detail=detail,
        request_id=next(
            (
                headers[k]
                for k in ("request-id", "x-request-id", "x-deepseek-request-id")
                if k in headers
            ),
            None,
        ),
    )


def check_response(response):
    if response.is_success:
        return
    try:
        raw = response.json()
    except ValueError:
        raw = {}
    raise provider_error(raw, response.status_code, response.headers)


RETRYABLE = {
    "EMPTY_RESPONSE",
    "INVALID_TOOL_ARGUMENTS",
    "RATE_LIMIT",
    "SERVER",
    "TIMEOUT",
    "TRANSPORT",
}


def retry_delay(error, attempt, rng=random.random):
    """Five eligible retries; DSH 500ms exponential, 10s cap, ±10% jitter."""
    code = getattr(error, "code", None)
    if isinstance(error, httpx.TimeoutException):
        code = "TIMEOUT"
    elif isinstance(error, httpx.TransportError):
        code = "TRANSPORT"
    if attempt >= 5 or code not in RETRYABLE:
        return None
    provider = getattr(error, "retry_after", None)
    if provider is not None and provider > 10:
        return None
    local = min(10, 0.5 * 2**attempt) * (1 + (rng() * 2 - 1) * 0.1)
    return provider if provider is not None else min(10, local)


def wait_delay(seconds, deadline, cancel=None):
    if time.monotonic() + seconds >= deadline:
        raise TimeoutError("Helper review deadline exceeded")
    if cancel is not None:
        if cancel.wait(seconds):
            raise RuntimeError("Helper cancelled")
    else:
        time.sleep(seconds)
