"""Globally spaced launches, serial admission and one winner for any number of replicas."""

import asyncio
from dataclasses import dataclass, replace
from functools import partial
from time import monotonic
from .pool import RequestClock
from ..candidates import POINT_ACTIONS, Request, Check, LatePolicy, reject_reason
from ..validation.page import PageRetries


# Reject only the first otherwise valid repeat per step across all instances.
_REPEAT_LIMIT = 2


class _DiscardTerminal(asyncio.CancelledError):
    """Close an ineligible stream at its tool name without waiting for admission."""


@dataclass
class _Terminal:
    """Only the admission loop can release this worker to consume its body."""

    name: str
    worker: asyncio.Task
    proceed: asyncio.Event
    delegated: bool = False


class Scheduler:
    def __init__(self, cfg, model, context, device, validator, *, clock=None):
        self.e = cfg.executor
        self.model, self.ctx, self.device = model, context, device
        self.validator = validator
        self.trace = context.trace
        self.active = {}
        self.results = asyncio.Queue(maxsize=max(8, self.e.instances * 2))
        self.resume = asyncio.Event()
        self.on_first = None
        self.on_review = None
        self.window = cfg.device.video_retry_window_ms / 1000
        self.clock = clock if clock is not None else RequestClock(self.e.request_interval_ms)
        self.current = None
        self.previous = None
        factory = getattr(validator, "feedback_tracker", None)
        self.feedback = None
        if factory and self.e.repeat_recovery:
            self.feedback = factory(recovery=True)
        elif factory and self.e.repeat_feedback:
            self.feedback = factory()
        self.click_factory = getattr(validator, "click_window", None)
        if self.click_factory and cfg.device.click_retry:
            self.click_factory = partial(self.click_factory, click_retry=True)
        self.assess_load = (getattr(validator, "assess_load", None)
                            if cfg.device.check_load_after_wait else None)
        self.load_cutoff = None
        cycle_factory = getattr(validator, "cycle_tracker", None)
        self.cycles = cycle_factory() if cycle_factory else None
        self.dynamic_click = cfg.device.dynamic_click
        self.clicks = None
        self.settling = False
        self.continuous = self.e.execution == "SF-S2"
        self.late_policy = LatePolicy.REVALIDATE if self.e.reuse_cross_step else LatePolicy.DISCARD
        self.producer = None
        self.changed = asyncio.Event()

    def _discard_reason(self, request, streaming=False):
        if request.before_receipt:
            return "before_receipt"
        if (self.continuous and self.late_policy == LatePolicy.DISCARD
                and request.step is not self.current):
            return "stale_terminal" if streaming else "discarded"
        return None

    async def _infer(self, request, model_step):
        i = request.instance
        terminal = None
        started = monotonic()

        async def announce(name):
            nonlocal terminal
            if terminal is not None or name not in ("answer", "interact"):
                raise ValueError("Invalid terminal announcement")
            self.trace(
                "terminal_name", request=request.request_id, step=request.step.step_id, kind=name
            )
            reason = self._discard_reason(request, streaming=True)
            if reason:
                raise _DiscardTerminal(reason)
            proposal = _Terminal(name, asyncio.current_task(), asyncio.Event())
            stats = {"name_ms": (monotonic() - started) * 1000}
            await self.results.put((request, proposal, stats, self.current))
            terminal = proposal
            await proposal.proceed.wait()

        try:
            async with self.model.pool.locks[i]:
                async with asyncio.timeout(self.e.timeout):
                    # Admission, review and recording must retain the canonical Step identity.
                    model_request = replace(request, step=model_step, on_terminal=announce)
                    action, stats = await self.model.predict(model_request)
                    if terminal and (
                        action.get("action") != terminal.name
                        or not isinstance(action.get("text"), str)
                        or not action["text"].strip()
                    ):
                        raise ValueError("Invalid terminal body")
            result = (action, stats)
        except _DiscardTerminal as exc:
            self._result(request, self.current or request.step,
                         dict(name_only=True, name_ms=(monotonic() - started) * 1000))
            self.trace("reject", request=request.request_id, reason=str(exc))
            return
        except asyncio.CancelledError:
            if not (terminal and terminal.delegated):
                self.trace("cancel", request=request.request_id, lane=i)
            raise
        except Exception as exc:
            result = (None, {"error": type(exc).__name__})
        # The announcement already owns this request's queue position.
        if terminal:
            return result
        reason = self._discard_reason(request)
        if reason:
            # Never enter the queue, even on model error. Keep the replica free
            # while admission waits for the device and the page to settle.
            self._result(request, self.current or request.step, result[1])
            self.trace("reject", request=request.request_id, reason=reason)
            return
        await self.results.put((request, *result, self.current))

    def _choose(self, eligible, step):
        for i, t in list(self.active.items()):
            if t.done():
                del self.active[i]
        score = self.model.score if self.e.prefill == "off" else lambda i, history: 0

        return self.model.pool.choose(
            eligible, self.active, self.ctx.prefills, lambda i: score(i, step.history)
        )

    def _prediction_view(self, step, obs, eligible):
        if not self.feedback or not eligible:
            return step, "", 0
        if not self.e.repeat_recovery:
            return step, self.feedback.hint(obs.data), 0
        count = self.feedback.count(obs.data)
        hint = self.feedback.describe(count) if self.e.repeat_feedback else ""
        return step, hint, count

    async def _produce(self, step, first, sync, receipt=None):
        initial = True
        deadline = None
        round_id = 1
        unsent = set(self.ctx.active)
        pool_start = None
        while self.current is step:
            await self.clock.wait()
            pool_start = pool_start or monotonic()
            self.changed.clear()
            eligible = unsent if sync else self.ctx.active
            lane = self._choose(eligible, step)
            if lane is None:
                # Pool, cache and cancelled leases may belong to a previous step.
                try:
                    async with asyncio.timeout(0.005):
                        await self.changed.wait()
                except TimeoutError:
                    pass
                continue
            wait_start = monotonic()
            pool_wait = (wait_start - pool_start) * 1000
            pool_start = None
            eligible_for_checks = not self.settling
            obs = first if first is not None else await self.device.observe(step.step_id - 1)
            if deadline and monotonic() >= deadline and not sync:
                round_id += 1
                self.trace("reobserve", step=step.step_id, round_id=round_id)
                deadline = None
            if deadline is None and self.window:
                deadline = monotonic() + self.window
            first = None
            if self.current is not step:
                return
            # Sample after observation, at launch. The separate gate still
            # delays validation until the page wait has finished.
            before_receipt = False
            if receipt is not None:
                eligible_for_checks = (
                    receipt.done() and not receipt.cancelled() and receipt.exception() is None
                    and receipt.result().get("state") == "completed"
                )
                before_receipt = not eligible_for_checks
            if initial and not before_receipt:
                if self.on_first:
                    self.on_first(step, obs)
                initial = False
            model_step, hint, count = self._prediction_view(step, obs, eligible_for_checks)
            cycle_hint = ""
            if eligible_for_checks and self.e.repeat_feedback and self.cycles and not hint:
                cycle_hint = self.cycles.hint(obs.data)
            request = Request(
                self.clock.sequence + 1, lane, step, obs,
                feedback=hint or cycle_hint, repeat_count=count,
                omitted_steps=len(step.history) - len(model_step.history),
                before_receipt=before_receipt,
            )
            if self.clicks and eligible_for_checks:
                self.clicks.observe(request)
            self.trace(
                "request",
                pool_wait_ms=pool_wait,
                step=step.step_id,
                request=request.request_id,
                lane=lane,
                frame=obs.frame_id,
                before_receipt=before_receipt,
                repeat_feedback=hint or None,
                cycle_feedback=cycle_hint or None,
                repeat_count=count,
                omitted_steps=request.omitted_steps,
                epoch=step.epoch,
                round_id=round_id,
                instruction=step.instruction_id,
                observe_ms=(monotonic() - wait_start) * 1000,
                age_ms=getattr(obs.data, "metrics", {}).get("frame_age_at_read_ms"),
                estimated_prefix=self.model.score(lane, model_step.history),
            )
            self.clock.launched()
            self.active[lane] = asyncio.create_task(self._infer(request, model_step))
            self.active[lane].add_done_callback(lambda _: self.changed.set())
            if sync and not before_receipt:
                unsent.remove(lane)
                if not unsent:
                    return
            if self.e.execution == "serial":
                await self.resume.wait()
                self.resume.clear()

    def _result(self, request, step, stats):
        self.trace(
            "result",
            request=request.request_id,
            lane=request.instance,
            source=request.step.step_id,
            step=step.step_id,
            **stats,
        )

    def _after_wait(self, check, diagnostics):
        if self.load_cutoff is not None:
            # Peers already in flight can still return actions based on the old screen.
            last_request, reference = self.load_cutoff
            req = check.request
            if req.request_id <= last_request and req.observation.frame_id < reference:
                return "stale_after_wait"
            return None
        result = self.assess_load(check)
        if result is not None:
            diagnostics["load_after_wait"] = result
            if result["expanded"]:
                self.load_cutoff = self.clock.sequence, check.latest.frame_id
                return "loaded_after_wait"
        return None

    async def _validate(self, step, request, action, arrival, proposal, retries=None):
        retry_after = retries.reference_for(action) if retries else None
        rejected = retries.count if retry_after is not None else 0
        check = None
        if proposal and request.step is not step:
            reason = "stale_terminal"
        elif arrival is not step and arrival is not None:
            reason = "already_decided"
        elif request.step is not step and self.late_policy == LatePolicy.DISCARD:
            reason = "discarded"
        else:
            before_check = monotonic()
            try:
                latest = await self.device.reference(request, step.step_id - 1)
            except TimeoutError:
                latest = None
            reference_done = monotonic()
            check = Check(request, action, step, latest, self.previous, retry_after, rejected)
            validate = self.validator.validate
            diagnostics = {}
            current_point = request.step is step and action["action"] in POINT_ACTIONS
            if self.click_factory and current_point:
                validate = partial(validate, clicks=self.clicks, diagnostics=diagnostics)
            reason = (
                "no_reference"
                if latest is None
                else reject_reason(
                    check,
                    self.late_policy,
                    validate,
                    self.validator.allow_reuse,
                )
            )
            if (reason is None and self.assess_load and current_point
                    and (self.previous or {}).get("action") == "wait"):
                reason = self._after_wait(check, diagnostics)
            if (reason is None and request.step is step and request.repeat_count
                    and self.feedback.repeats(check)):
                self.repeat_attempts += 1
                diagnostics["repeat_attempt"] = self.repeat_attempts
                if self.repeat_attempts < _REPEAT_LIMIT:
                    reason = "stalled_repeat"
                else:
                    diagnostics["repeat_fallback"] = True
            validated = monotonic()
            exemption = getattr(self.validator, "page_exemption", None)
            self.trace(
                "validate",
                step=step.step_id,
                request=request.request_id,
                late=check.late,
                kind=action["action"],
                click_rule=self.clicks.rule if self.clicks else None,
                streaming=bool(proposal),
                retry_after=retry_after.frame_id if retry_after else None,
                page_exemption=exemption(check) if reason is None and exemption else None,
                reference_ms=(reference_done - before_check) * 1000,
                compare_ms=(validated - reference_done) * 1000,
                duration_ms=(validated - before_check) * 1000,
                **diagnostics,
            )
        return check, reason

    async def _stop_producer(self):
        self.producer.cancel()
        await asyncio.gather(self.producer, return_exceptions=True)

    async def _finish_terminal(self, proposal, check, sync):
        """The caller has selected the only winner. Never race its text with another action."""
        request = check.request

        def abort(reason):
            self.trace(
                "terminal_abort",
                instruction=request.step.instruction_id,
                request=request.request_id,
                reason=reason,
            )

        try:
            proposal.proceed.set()
            if not sync:
                await self._stop_producer()
                await self.cancel_workers(keep=proposal.worker)
            action, stats = await proposal.worker
        except asyncio.CancelledError:
            abort("interrupt")
            raise
        self._result(request, check.current, stats)
        if action is None:
            abort(stats["error"])
        return action, stats

    async def decide(self, step, first, gate=None, *, receipt=None):
        """Keep the worker tasks alive across decisions in continuous mode."""
        self.resume.clear()
        self.current = step
        self.repeat_attempts = 0
        self.load_cutoff = None
        self.clicks = self.click_factory() if self.dynamic_click and self.click_factory else None
        self.settling = gate is not None
        sync = self.ctx.sync
        pending = set(self.ctx.active) if sync else set()
        if not self.continuous:
            self.clock.reset()
        if not self.continuous or self.late_policy != LatePolicy.DISCARD:
            receipt = None
        self.producer = asyncio.create_task(self._produce(step, first, sync, receipt))
        winner = None
        errors = 0
        retries = 0
        page_retries = PageRetries()
        try:
            # The producer runs independently. A negative acknowledgement must
            # interrupt even a model that has not returned a single token yet.
            if gate is not None:
                await gate
                self.settling = False
            self.ctx.sync = False
            while not winner or pending:
                if self.producer.done():
                    await self.producer
                try:
                    async with asyncio.timeout(0.1):
                        request, action, stats, arrival = await self.results.get()
                except TimeoutError:
                    continue
                same = request.step is step
                if same and sync:
                    pending.discard(request.instance)
                if self.clicks:
                    self.clicks.rule = None
                proposal = action if isinstance(action, _Terminal) else None
                if proposal:
                    action = {"action": proposal.name}
                else:
                    self._result(request, step, stats)
                # A queued peer may have finished before the previous winner.
                # It must not consume this step's validation or retry budget.
                reason = self._discard_reason(request, streaming=bool(proposal))
                if reason:
                    if proposal:
                        proposal.worker.cancel()
                    self.trace("reject", request=request.request_id, reason=reason)
                    continue
                if winner:
                    # Only a synchronized batch can have outstanding peers here.
                    # Finish its work without starting another admission.
                    if proposal:
                        if same and not self.on_review:
                            proposal.proceed.set()
                            _, stats = await proposal.worker
                            self._result(request, step, stats)
                        else:
                            proposal.worker.cancel()
                    if action is not None or winner[0].action["action"] in ("answer", "interact"):
                        continue
                if action is None:
                    self.resume.set()
                    if same:
                        if self.clicks:
                            self.clicks.rejected = None
                        page_retries.clear()
                        errors += 1
                        if sync or errors >= self.e.max_errors:
                            raise RuntimeError(f"Prediction failed: {stats['error']}")
                    continue
                retry = page_retries if same else None
                check, reason = await self._validate(step, request, action, arrival, proposal, retry)
                if same:
                    if self.clicks and (reason != "validation_failed" or self.clicks.rule is None):
                        self.clicks.rejected = None
                    page_retries.record(check, reason)
                if reason is None:
                    self.trace(
                        "accept",
                        step=step.step_id,
                        request=request.request_id,
                        lane=request.instance,
                        late=check.late,
                        streaming=bool(proposal),
                        instruction=step.instruction_id,
                    )
                    if self.on_review and action["action"] in ("answer", "interact", "finish"):
                        # A delegated stop is a signal. Start review before draining
                        # other workers, even if a compression barrier is active.
                        check = replace(check, action={"action": action["action"]})
                        self.on_review(check)
                        if proposal:
                            proposal.delegated = True
                            proposal.worker.cancel()
                            self._result(request, step, dict(stats, name_only=True))
                    elif proposal:
                        body, stats = await self._finish_terminal(proposal, check, sync)
                        if body is None:
                            errors += 1
                            if errors >= self.e.max_errors:
                                raise RuntimeError(f"Prediction failed: {stats['error']}")
                            # No other old candidate can inherit this step.
                            await self._stop_producer()
                            await self.cancel_workers()
                            self.resume.clear()
                            if sync:
                                pending = set(self.ctx.active)
                            self.producer = asyncio.create_task(self._produce(step, None, sync))
                            continue
                        check = replace(check, action=body)
                    winner = (check, stats)
                    continue
                if proposal:
                    proposal.worker.cancel()
                self.trace("reject", request=request.request_id, reason=reason)
                self.resume.set()
                retries += 1
                if sync and not pending:
                    sync = False
                    await self.producer
                    self.producer = asyncio.create_task(self._produce(step, None, False))
                if retries >= 64:
                    raise RuntimeError("No admissible action in 64 attempts")
            self.previous = winner[0].action
            if self.feedback:
                self.feedback.record(winner[0])
            if self.cycles:
                cycle = self.cycles.record(winner[0])
                if cycle:
                    self.trace("action_cycle", instruction=step.instruction_id,
                               step=step.step_id, **cycle)
            return winner
        finally:
            self.current = None
            self.clicks = None
            await self._stop_producer()
            if not self.continuous:
                await self.cancel_workers()

    def reset_previous(self):
        self.previous = None
        if self.feedback:
            self.feedback.clear()
        if self.cycles:
            self.cycles.clear()

    async def cancel_workers(self, *, keep=None):
        cancelled = {i: t for i, t in self.active.items() if t is not keep}
        for worker in cancelled.values():
            if not worker.cancelling():
                worker.cancel()
        await asyncio.gather(*cancelled.values(), return_exceptions=True)
        for i in cancelled:
            del self.active[i]
        while not self.results.empty():
            self.results.get_nowait()
