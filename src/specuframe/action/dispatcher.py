"""One irreversible boundary. Never retry a missing phone acknowledgement."""

import asyncio
from time import monotonic


class Dispatcher:
    def __init__(self, device, session):
        self.device, self.session = device, session
        self.pending = None

    async def drain(self):
        if self.pending:
            await asyncio.shield(self.pending)

    def submit(self, check, current):
        if self.pending and not self.pending.done():
            raise RuntimeError("Device already in flight")
        self.pending = asyncio.create_task(self._dispatch(check, current))
        return self.pending

    async def _dispatch(self, check, current):
        step = check.current.step_id
        kind = check.action["action"]
        result = dict(state="cancelled", dispatch_started=False)
        try:
            if current():
                self.session.trace(
                    "dispatch", step=step, kind=kind, instruction=check.current.instruction_id
                )
                result = (
                    dict(state="completed", dispatch_started=False)
                    if kind == "wait"
                    else await self.device.execute(check, current)
                )
        except Exception as err:
            result = dict(state="unknown", error=type(err).__name__)
        self.session.receipt(step, result)
        self.session.trace("receipt", step=step, state=result.get("state", "unknown"))
        return result


class Refresh(Exception):
    """A negative acknowledgement invalidated the speculative suffix."""


async def confirmed(receipt):
    """Only a definite refusal before dispatch is safe to replan automatically."""
    result = await asyncio.shield(receipt)
    if result.get("state") != "completed":
        if result.get("state") in {"failed", "cancelled"} and result.get("dispatch_started") is False:
            raise Refresh
        raise RuntimeError("Device result uncertain. Inspect screen before continuing.")


async def ready(device, check, receipt, trace=None):
    await confirmed(receipt)
    if check.action["action"] == "wait":
        until = check.request.observation.data.captured_at + check.action["time"]
        await asyncio.sleep(max(0, until - monotonic()))
    else:
        start = monotonic()
        reason = await device.settle(check)
        if trace is not None and check.action["action"] == "click" and reason:
            trace("click_settle", step=check.current.step_id, reason=reason,
                  duration_ms=(monotonic() - start) * 1000)
