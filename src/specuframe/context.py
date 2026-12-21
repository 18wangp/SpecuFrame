"""Prefix scheduling and immutable compression checkpoints, one per instruction."""

import asyncio
from collections import deque
from dataclasses import dataclass
from statistics import median
from time import monotonic


@dataclass(frozen=True)
class View:
    through: int = 0
    summary: str = ""


class Context:
    def __init__(self, cfg, model, session):
        self.cfg, self.model, self.session = cfg, model, session
        self.owner = session.instruction
        self.trace = session.trace
        self.all = tuple(range(cfg.executor.instances))
        self.active = self.all
        self.view = View()
        self.target = None
        self.epoch = 0
        self.metrics = {}
        self.costs = deque(maxlen=5)
        self.last = 0
        self.considered = 0
        self.prefills = {}
        self.preparing = {}
        self.batch = 0
        self.returning = False
        self.sync = False
        for row in session.events:
            if row["kind"] == "compact":
                self.metrics.clear()
                self.view = View(row["through"], row["summary"])
                self.last = row["after"]
                self.considered = self.view.through
            elif row["kind"] == "compaction_end":
                self.last = row["after"]
            elif row["kind"] == "usage":
                self.metrics[row["after"]] = row["tokens"]
                if row.get("duration_ms"):
                    self.costs.append(row["duration_ms"])

    def history(self, view=None):
        v = view or self.view
        return self.session.history(v.through, v.summary)

    def prediction_history(self, pending_step=None):
        """Project only the live action into the executor's immutable input."""
        rows = self.history()
        if pending_step is None or pending_step in self.session.receipts:
            return rows
        for i in range(len(rows) - 1, -1, -1):
            row = rows[i]
            if row["kind"] != "step":
                continue
            if row["step"] == pending_step and row["instruction"] == self.owner:
                self.trace("optimistic_receipt", step=pending_step, epoch=self.epoch)
                projected = dict(row, result={"state": "completed"})
                return rows[:i] + (projected,) + rows[i + 1:]
            break
        return rows

    def _switch(self):
        self.view = self.target
        self.epoch += 1
        self.session.append("compact", through=self.view.through, summary=self.view.summary)
        self.metrics.clear()
        self.trace("switch", through=self.view.through, epoch=self.epoch)

    def trigger(self):
        """Evaluate the newest summary once, at a step boundary."""
        c = self.cfg.context
        n = len(self.session.steps)
        if self.metrics.get(n, 0) >= c.max_input_tokens and not self.target:
            through = n - 4
            if through <= self.view.through:
                raise RuntimeError("Required context exceeds model limit")
            self.trace("truncate", through=through)
            self.target = View(through, f"第 {through} 步及以前的记录已省略。")
            self._switch()
            self.finish()
            return
        if self.target or self.cfg.compaction == "off":
            return
        n = len(self.session.steps)
        for review in reversed(self.session.reviews):
            through = review["through"]
            if not review.get("summary") or through > n:
                continue
            if through <= self.considered:
                return
            self.considered = through
            if self.last and n + 1 - self.last < c.min_compaction_gap:
                return
            saved = self.metrics.get(through, 0) - 2500
            remaining = self.metrics.get(n, 0) - saved
            if saved <= 0 or remaining < 0 or not self.costs:
                return
            cost = max(1, remaining * c.ms_per_1k / 1000 / max(1, median(self.costs)))
            if saved / cost >= c.gain_per_step:
                self.start(View(through, review["summary"]))
            return

    def _prepare(self, group):
        prefix = self.history(self.target)
        self.preparing = {lane: asyncio.create_task(self._prepare_lane(lane, prefix)) for lane in group}
        self.trace("prepare", group=group, batch=self.batch, through=self.target.through)

    async def _prepare_lane(self, lane, prefix):
        previous = self.prefills.get(lane)
        if previous:
            await previous
        await self.model.warm(lane, prefix)

    def start(self, view):
        if self.target:
            raise RuntimeError("Compaction already in flight")
        self.target = view
        if self.cfg.compaction == "sync" or len(self.all) == 1:
            # Switch the shared history immediately. Only the optional barrier
            # requires one prediction per replica before dispatch.
            self.sync = self.cfg.wait_for_sync
            self._switch()
            self.finish()
        else:
            split = (len(self.all) + 1) // 2
            self.active = self.all[:split]
            self.batch = 1
            self._prepare(self.all[split:])

    def finish(self):
        self.session.append("compaction_end", instruction=self.owner)
        self.target = None
        self.last = len(self.session.steps)
        self.batch = 0
        self.returning = False
        self.active = self.all

    async def _warm(self, lane, prefix):
        try:
            await self.model.warm(lane, prefix)
        except Exception as e:
            # No device effects. Send the full history on the next request.
            self.trace("prefill_failed", instance=lane, error=type(e).__name__)

    async def settle(self):
        """Only invoked AFTER the next action wins. Never await P(i) at i+1 start."""
        start = monotonic()
        await asyncio.gather(*self.prefills.values())
        self.prefills.clear()
        self.trace("prefill_wait", step=len(self.session.steps), wait_ms=(monotonic() - start) * 1000)
        if self.preparing and any(t.done() for t in self.preparing.values()):
            group_start = monotonic()
            results = await asyncio.gather(*self.preparing.values(), return_exceptions=True)
            self.trace("compression_wait", batch=self.batch, wait_ms=(monotonic() - group_start) * 1000)
            self.preparing.clear()
            if any(isinstance(r, BaseException) for r in results):
                self.trace("compression_aborted", batch=self.batch)
                self.finish()
                return
            self.returning = True
            if self.cfg.executor.prefill == "ahead":
                return
        if self.returning:
            self.returning = False
            if self.batch == 1:
                former = self.active
                self.active = tuple(i for i in self.all if i not in former)
                self._switch()
                self.batch = 2
                self._prepare(former)
            else:
                self.finish()

    def launch(self, winner):
        if self.cfg.executor.prefill == "off":
            return
        self.trace(
            "prefill_batch",
            step=len(self.session.steps),
            winner=winner,
            lanes=[i for i in (self.all if self.returning else self.active) if i != winner],
        )
        for lane in (self.all if self.returning else self.active):
            if lane != winner:
                view = self.view if lane in self.active else self.target
                self.prefills[lane] = asyncio.create_task(self._warm(lane, self.history(view)))

    def usage(self, n, tokens, duration):
        self.costs.append(duration)
        if tokens:
            self.metrics[n] = tokens
            self.session.append("usage", tokens=tokens, duration_ms=duration)

    async def close(self):
        if self.target:
            self.trace("compression_aborted", batch=self.batch)
            self.session.append("compaction_end", instruction=self.owner)
        tasks = [*self.prefills.values(), *self.preparing.values()]
        for job in tasks:
            job.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)
