"""Single-writer append-only session. Incomplete submissions are never replayed."""

import json
import re
import uuid
from pathlib import Path

from .common.protocol import append_jsonl
from .telemetry import Trace


class Session:
    def __init__(self, root, key=None):
        self.key = key or uuid.uuid4().hex
        if not re.fullmatch(r"[a-zA-Z0-9_-]{1,128}", self.key):
            raise ValueError("Invalid session id")
        self.directory = Path(root).expanduser().resolve() / self.key
        self.directory.mkdir(mode=0o700, parents=True, exist_ok=True)
        self.log = self.directory / "session.jsonl"
        self.trace = Trace(self.directory / "trace.jsonl")
        self.events = []
        self.steps = []
        self.turns = []
        self.receipts = {}
        self.instruction = 0
        self.reviews = []
        if self.log.exists():
            with self.log.open(encoding="utf-8") as stream:
                for line in stream:
                    self._apply(json.loads(line))

    def _apply(self, event):
        self.events.append(event)
        kind = event["kind"]
        if kind == "user":
            self.instruction = event["instruction"]
            self.turns.append(
                dict(
                    instruction=event["text"], client_id=event["client_id"], status="pending", reply=""
                )
            )
        elif kind == "step":
            if event["step"] != len(self.steps) + 1:
                raise ValueError("Non-contiguous steps")
            self.steps.append(event)
        elif kind == "receipt":
            self.receipts[event["step"]] = event["result"]
        elif kind == "review":
            self.reviews.append(event)
        elif kind == "reply":
            self.turns[event["instruction"] - 1].update(status=event["status"], reply=event["text"])

    def append(self, kind, **fields):
        event = dict(instruction=self.instruction, after=len(self.steps))
        event.update(fields, kind=kind)
        append_jsonl(self.log, event)
        self._apply(event)
        return event

    def user(self, text, client_id=None):
        if not text.strip():
            raise ValueError("Empty instruction")
        if client_id and any(t["client_id"] == client_id for t in self.turns):
            return None
        self.append(
            "user", text=text, client_id=client_id or uuid.uuid4().hex, instruction=self.instruction + 1
        )
        return self.instruction

    def record(self, check, frame, **fields):
        return self.append(
            "step",
            step=len(self.steps) + 1,
            action=dict(check.action),
            source=check.request.step.step_id,
            request_id=check.request.request_id,
            frame=frame,
            **fields
        )

    def receipt(self, step, result):
        if step not in self.receipts:
            self.append(
                "receipt", step=step, instruction=self.steps[step - 1]["instruction"], result=result
            )

    def reply(self, text, status="answer"):
        self.append("reply", text=text, status=status)
        return self.turns[-1]

    def history(self, through=0, summary=""):
        # Receipts for an interrupted action attach to the original step.
        rows = []
        if through:
            rows.append(dict(kind="summary", text=summary, through=through))
        for event in self.events:
            if event["kind"] not in ("user", "reply", "review", "step"):
                continue
            if event["kind"] == "reply" and not event.get("text"):
                continue
            if event["kind"] == "review" and not (event.get("text") or event.get("summary")):
                continue
            if event.get("after", 0) < through and not (
                event["kind"] == "user" and event["instruction"] == self.instruction
            ):
                continue
            if event["kind"] == "step":
                result = self.receipts.get(event["step"], {"state": "unknown"})
                rows.append(dict(event, result=result))
            else:
                rows.append(event)
        return tuple(rows)
