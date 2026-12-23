"""Session ownership, interruptible decisions and a single commit path."""

import asyncio
from dataclasses import replace
from time import monotonic

from .action.dispatcher import Dispatcher, Refresh, confirmed, ready
from .candidates import Step
from .context import Context
from .executor.pool import RequestClock
from .executor.scheduler import Scheduler
from .helper.board import Board


class Runtime:
    def __init__(self, cfg, session, device, model, validator, helper=None):
        if cfg.helper.enabled != (helper is not None):
            raise ValueError("Helper configuration and adapter disagree")
        self.cfg, self.session, self.device = cfg, session, device
        self.model, self.validator, self.helper = model, validator, helper
        self.board = Board(cfg.helper, helper, session)
        self.dispatcher = Dispatcher(device, session)
        self.current = None
        self.jobs = set()
        self.generation = 0
        # Share launch timing and request IDs, never pending candidates or feedback.
        self.clock = RequestClock(cfg.executor.request_interval_ms)

    def stop(self):
        self.generation += 1
        if self.current and not self.current.done():
            self.current.cancel()
            self.session.trace("interrupt", instruction=self.session.instruction)
            if self.session.turns[-1]["status"] == "pending":
                self.session.reply("", "interrupted")
        self.board.reset(None)

    def start(self, text, client_id=None):
        if not text.strip():
            raise ValueError("Empty instruction")
        if client_id and any(t["client_id"] == client_id for t in self.session.turns):
            return None
        self.stop()
        owner = self.session.user(text, client_id)
        self.session.trace("instruction", instruction=owner)
        self.board.reset(owner)
        link = getattr(self.device, "link", None)
        voice = link.voice if link else None
        self.current = asyncio.create_task(
            self._run(owner, self.generation, voice, voice.active if voice else None)
        )
        self.jobs.add(self.current)
        self.current.add_done_callback(self.jobs.discard)
        return self.current

    async def close(self):
        self.stop()
        await asyncio.gather(*self.jobs, return_exceptions=True)
        await self.dispatcher.drain()
        await self.board.close()

    async def _run(self, owner, generation, voice, turn):
        s = self.session

        def valid():
            return (
                generation == self.generation
                and s.instruction == owner
                and (voice is None or (voice.active == turn and not voice.interruption()))
            )

        def guard():
            if not valid():
                raise asyncio.CancelledError

        ctx = Context(self.cfg, self.model, s)
        scheduler = Scheduler(self.cfg, self.model, ctx, self.device, self.validator, clock=self.clock)

        def offer(step, observation):
            # Reviews use the session log, never the executor's projected receipt.
            pending = self.dispatcher.pending
            if pending is None or pending.done():
                self.board.offer(step, observation)
                return

            def after_receipt(task):
                if not valid() or task.cancelled() or task.exception() is not None:
                    return
                if task.result().get("state") == "completed":
                    self.board.offer(step, observation)

            pending.add_done_callback(after_receipt)

        async def invalidate():
            ctx.epoch += 1
            scheduler.reset_previous()
            s.trace("receipt_invalidated", step=len(s.steps), epoch=ctx.epoch)
            await scheduler.cancel_workers()

        limit = len(s.steps) + self.cfg.executor.max_steps
        review = None
        prefetch = getattr(self.helper, "prefetch_step", None) if self.cfg.helper.prefetch_images else None

        def record(check, terminal):
            n = check.current.step_id
            frame = check.latest if check.late or terminal else check.request.observation
            saved = frame.data.save(s.directory, n)
            if check.late:
                saved["source_frame"] = check.request.observation.data.save(
                    s.directory, n, source=True
                )
            saved["metrics"] = {
                k: frame.data.metrics[k]
                for k in (
                    "source",
                    "frame_pts_us",
                    "frame_age_at_read_ms",
                    "ocr_status",
                    "observation_ms",
                    "video_fallback",
                )
                if k in frame.data.metrics
            }
            s.record(
                check,
                saved,
                frame_id=frame.frame_id,
                original_frame=check.request.observation.frame_id,
                reference_frame=check.latest.frame_id,
                lane=check.request.instance,
            )
            if terminal:
                s.receipt(n, dict(state="review", dispatch_started=False))
            elif prefetch and "screenshot" in saved:
                prefetch(n, saved)
            return saved

        def begin_review(check):
            nonlocal review
            guard()
            number = check.current.step_id
            # Snapshot before committing the signal so it appears exactly once.
            history = s.history()
            frame = record(check, terminal=True)
            s.trace(
                "review_start", step=number, request=check.request.request_id,
                kind=check.action["action"],
            )
            review = asyncio.create_task(
                self.helper.review(history, check.action, frame, number < limit)
            )

        if self.helper:
            scheduler.on_first = offer
            scheduler.on_review = begin_review
        gate = None
        try:
            prior = self.dispatcher.pending
            prior_gate = prior is not None and not prior.done()
            if prior_gate:
                gate = asyncio.create_task(confirmed(prior))
            while True:
                guard()
                if gate and (
                    gate.done() or len(s.steps) >= limit or (not prior_gate and not scheduler.continuous)
                ):
                    try:
                        await gate
                    except Refresh:
                        await invalidate()
                    gate = None
                    prior_gate = False
                    guard()
                self.board.publish()
                ctx.trigger()
                n = len(s.steps) + 1
                if n > limit:
                    if not self.helper:
                        return s.reply("已达到本轮执行步数上限。", "step_limit")
                    obs = await self.device.reference(None, n - 1)
                    verdict = await self.helper.review(
                        s.history(),
                        dict(action="finish"),
                        obs.data.save(s.directory, n),
                        False,
                        limit=True,
                    )
                    guard()
                    return s.reply(verdict["text"], "step_limit")
                pending_step = n - 1 if scheduler.continuous and gate and not prior_gate else None
                step = Step(s.key, owner, n, ctx.prediction_history(pending_step), ctx.epoch)
                started = monotonic()
                try:
                    check, stats = await scheduler.decide(
                        step, None, gate, receipt=self.dispatcher.pending if gate else None
                    )
                except Refresh:
                    await invalidate()
                    gate = None
                    prior_gate = False
                    continue
                guard()
                gate = None
                prior_gate = False
                action = dict(check.action)
                kind = action["action"]
                if kind == "wait":
                    action["time"] = min(
                        action.get("time", 0.8), self.cfg.device.model_wait_cap_ms / 1000
                    )
                    check = replace(check, action=action)
                terminal = kind in {"answer", "finish", "interact"}
                if not (terminal and self.helper):
                    record(check, terminal)
                tokens = stats.get("context_tokens", stats.get("tokens"))
                ctx.usage(n, tokens, (monotonic() - started) * 1000)
                if terminal:
                    await scheduler.cancel_workers()
                    if not self.helper:
                        return s.reply(
                            action.get("text", ""), "handoff" if kind == "interact" else "answer"
                        )
                    await ctx.settle()
                    guard()
                    ctx.launch(check.request.instance)
                    verdict = await review
                    review = None
                    guard()
                    if verdict["decision"] != "continue":
                        return s.reply(verdict["text"], verdict["decision"])
                    if n >= limit:
                        raise RuntimeError("Continuation rejected at step limit")
                    if prefetch and "screenshot" in s.steps[-1]["frame"]:
                        prefetch(n, s.steps[-1]["frame"])
                    self.board.applied = n
                    self.board.ready.clear()
                    s.append(
                        "review", through=n, text=verdict["text"], summary=verdict.get("summary", "")
                    )
                    ctx.epoch += 1
                    continue
                receipt = self.dispatcher.submit(check, valid)
                gate = asyncio.create_task(ready(self.device, check, receipt, s.trace))
                await ctx.settle()
                guard()
                ctx.launch(check.request.instance)
        except Exception as e:
            if valid():
                s.trace("failed", error=type(e).__name__)
                s.reply("执行中止，请核对当前页面。", "interrupted")
            raise
        finally:
            if gate:
                gate.cancel()
                await asyncio.gather(gate, return_exceptions=True)
            if review is not None:
                review.cancel()
                await asyncio.gather(review, return_exceptions=True)
            await scheduler.cancel_workers()
            await ctx.close()
            if valid():
                self.board.reset(None)
            if s.turns[owner - 1]["status"] == "pending" and owner == s.instruction:
                s.reply("", "interrupted")
