"""DSH sse.ts + translate.ts state machine, retaining native replay blocks."""

import copy
import json
from .transport import ProviderError, provider_error


def malformed(message):
    raise ProviderError("DeepSeek Messages stream: " + message, "MALFORMED_RESPONSE")


def string(value):
    if not isinstance(value, str):
        malformed("expected a string field")
    return value


def obj(value):
    if not isinstance(value, dict):
        malformed("expected an object field")
    return value


class Translation:
    def __init__(self, *, recover_help=None):
        self.recover_help = recover_help
        self.blocks = {}
        self.open = set()
        self.partial = {}
        self.usage = {}
        self.started = False
        self.complete = False
        self.stop = None
        self.refusal = None
        self.response_id = None

    def usage_update(self, value):
        for k, v in obj(value).items():
            if k in (
                "input_tokens",
                "output_tokens",
                "cache_read_input_tokens",
                "cache_creation_input_tokens",
            ):
                if type(v) != int or not 0 <= v <= 2**53 - 1:
                    malformed("invalid " + k)
                self.usage[k] = v

    def accept(self, event):
        event = obj(event)
        typ = event.get("type")
        emitted = False
        if typ == "error":
            raise provider_error(event)
        if typ == "message_start":
            if self.started:
                malformed("duplicate message_start")
            msg = obj(event.get("message"))
            self.usage_update(msg.get("usage"))
            self.response_id = msg.get("id")
            self.started = True
            return False
        if typ not in (
            "content_block_start",
            "content_block_delta",
            "content_block_stop",
            "message_delta",
            "message_stop",
        ):
            return False
        if not self.started:
            malformed("event precedes message_start")
        if typ.startswith("content_block_"):
            idx = event.get("index")
            if type(idx) != int or not 0 <= idx <= 2**53 - 1:
                malformed("invalid block index")
        if typ == "content_block_start":
            if idx in self.blocks or self.stop is not None:
                malformed("block starts after settlement or repeats an index")
            b = copy.deepcopy(obj(event.get("content_block")))
            kind = b.get("type")
            if kind == "text":
                b = {"type": kind, "text": string(b.get("text"))}
                emitted = bool(b["text"])
            elif kind == "thinking":
                b = {
                    "type": kind,
                    "thinking": string(b.get("thinking")),
                    **(
                        {"signature": string(b["signature"])}
                        if "signature" in b
                        else {}
                    ),
                }
                emitted = bool(b["thinking"])
            elif kind == "tool_use":
                b = {
                    "type": kind,
                    "id": string(b.get("id")),
                    "name": string(b.get("name")),
                    "input": obj(b.get("input")),
                }
                if not b["id"] or not b["name"]:
                    malformed("empty tool identity")
                self.partial[idx] = ""
            else:
                raise ProviderError(
                    "DeepSeek Messages does not support response block " + str(kind),
                    "UNSUPPORTED_CONTENT",
                )
            self.blocks[idx] = b
            self.open.add(idx)
        elif typ in ("content_block_delta", "content_block_stop"):
            if idx not in self.open:
                malformed("delta/stop without an open block")
            b = self.blocks[idx]
            if typ == "content_block_stop":
                self.open.remove(idx)
            else:
                d = obj(event.get("delta"))
                kind = d.get("type")
                field = {
                    "text_delta": "text",
                    "thinking_delta": "thinking",
                    "signature_delta": "signature",
                }.get(kind)
                expected = {
                    "text_delta": "text",
                    "thinking_delta": "thinking",
                    "signature_delta": "thinking",
                    "input_json_delta": "tool_use",
                }.get(kind)
                if expected != b["type"]:
                    malformed("unsupported delta " + str(kind) + " for " + b["type"])
                if kind == "input_json_delta":
                    value = string(d.get("partial_json"))
                    self.partial[idx] += value
                    emitted = bool(value)
                elif field:
                    value = string(d.get(field))
                    b[field] = b.get(field, "") + value
                    emitted = bool(value) and kind != "signature_delta"
                else:
                    malformed("unsupported delta " + str(kind))
        elif typ == "message_delta":
            d = obj(event.get("delta"))
            reason = d.get("stop_reason")
            if reason == "refusal":
                self.refusal = d.get("stop_details", {})
            elif reason is not None:
                if reason not in (
                    "end_turn",
                    "stop_sequence",
                    "tool_use",
                    "max_tokens",
                ):
                    malformed("unsupported stop reason " + str(reason))
                self.stop = reason
            if "usage" in event:
                self.usage_update(event["usage"])
        else:
            if self.refusal is not None:
                raise ProviderError(
                    "DeepSeek refused to answer under its content safety review"
                    + (
                        ": " + str(self.refusal.get("explanation"))
                        if isinstance(self.refusal, dict)
                        and self.refusal.get("explanation")
                        else ""
                    ),
                    "CONTENT_REFUSED",
                )
            if self.stop is None or self.open:
                malformed("message_stop without settled blocks and stop reason")
            if not self.blocks and self.stop in ("end_turn", "stop_sequence"):
                raise ProviderError(
                    "DeepSeek Messages returned no content", "EMPTY_RESPONSE"
                )
            remove = []
            for idx, partial in self.partial.items():
                if not partial:
                    continue
                try:
                    self.blocks[idx]["input"] = obj(json.loads(partial))
                except (ValueError, ProviderError):
                    # Only a settled advisory call may recover its arguments.
                    # Keep SSE framing, web tools and delivery decisions strict.
                    if (self.recover_help and self.stop == "tool_use"
                            and self.blocks[idx]["name"] == "help" and len(self.partial) == 1):
                        self.blocks[idx]["input"] = self.recover_help(partial)
                        continue
                    if self.stop != "max_tokens":
                        malformed("tool input is invalid JSON")
                    remove.append(
                        idx
                    )  # Shared DSH assembler drops incomplete truncated tool calls.
            for idx in remove:
                self.blocks.pop(idx)
            self.complete = True
        return emitted

    def finish(self):
        if not self.complete:
            raise ProviderError(
                "DeepSeek Messages stream ended before message_stop", "STREAM_CLOSED"
            )
        return dict(role="assistant", content=list(self.blocks.values())), self.stop


async def events(response, lines=None):
    """EventSource framing: dispatch on blank lines, discard unterminated tail."""
    data = []
    event_type = None
    async for line in (response.aiter_lines() if lines is None else lines):
        if not line:
            if data:
                try:
                    event = json.loads("\n".join(data))
                except ValueError:
                    malformed("invalid SSE JSON")
                obj(event)
                if not isinstance(event.get("type"), str) or (
                    event_type is not None and event.get("type") != event_type
                ):
                    malformed("SSE event and data type disagree")
                yield event
            data = []
            event_type = None
        elif not line.startswith(":"):
            field, _, value = line.partition(":")
            if value.startswith(" "):
                value = value[1:]
            if field == "data":
                data.append(value)
            elif field == "event":
                event_type = value
