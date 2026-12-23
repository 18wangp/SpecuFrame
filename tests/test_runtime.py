import asyncio
from dataclasses import replace
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch
from specuframe.config import Settings, ExecutorConfig, HelperConfig, ContextConfig
from specuframe.runtime import Runtime
from specuframe.context import Context, View
from specuframe.candidates import Step
from specuframe.session import Session
from specuframe.executor.scheduler import Scheduler
from specuframe.helper.board import Board
from specuframe.replay import Model, Device, Helper

CLICK = dict(action="click", coordinate=[222, 333])
OTHER = dict(action="click", coordinate=[888, 777])
ANSWER = dict(action="answer", text="ok")


class TestRuntime(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        directory = TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.session = Session(directory.name)
        self.device = Device()
        self.cfg = Settings(executor=ExecutorConfig(request_interval_ms=2), helper=HelperConfig(enabled=False))

    def runtime(self, actions, helper=None):
        cfg = replace(self.cfg, helper=replace(self.cfg.helper, enabled=helper is not None))
        self.model = Model(cfg, actions)
        rt = Runtime(cfg, self.session, self.device, self.model, self.device, helper)
        self.addAsyncCleanup(rt.close)
        return rt

    async def test_stop_before_commit(self):
        rt = self.runtime([])
        entered = asyncio.Event()

        async def predict(req):
            if req.step.instruction_id == 1:
                entered.set()
                await asyncio.Future()
            return ANSWER, {}

        self.model.predict = predict
        old = rt.start("first")
        await entered.wait()
        new = rt.start("second")
        self.assertEqual((await new)["reply"], "ok")
        self.assertTrue(old.cancelled())
        self.assertEqual(self.device.actions, [])
        self.assertEqual(len(self.session.steps), 1)
        self.assertEqual(self.session.steps[0]["instruction"], 2)

    async def test_interrupt_after_write_and_resume(self):
        write = dict(action="type", text="only once")
        rt = self.runtime([write, CLICK, ANSWER])
        sent, ack = asyncio.Event(), asyncio.Event()

        async def execute(check, current):
            self.device.actions.append(check.action)
            sent.set()
            await ack.wait()
            return dict(state="completed", dispatch_started=True)

        self.device.execute = execute
        old = rt.start("write", "first")
        await sent.wait()
        new = rt.start("then click", "second")
        self.assertIsNone(rt.start("duplicate", "second"))
        ack.set()
        await new
        self.assertTrue(old.cancelled())
        resumed = Session(self.session.directory.parent, self.session.key)
        self.assertEqual(self.device.actions, [write, CLICK])
        self.assertEqual(resumed.receipts[1]["state"], "completed")
        self.assertEqual(len(resumed.receipts), 3)
        self.assertIsNone(resumed.user("duplicate", "first"))
        self.assertEqual(
            [e["text"] for e in resumed.history() if e["kind"] == "user"], ["write", "then click"]
        )

    async def test_uncertain_receipt_not_replayed(self):
        rt = self.runtime([CLICK, ANSWER])

        async def lost(check, current):
            self.device.actions.append(check.action)
            raise ConnectionError

        self.device.execute = lost
        with self.assertRaisesRegex(RuntimeError, "uncertain"):
            await rt.start("click")
        self.assertEqual(self.session.receipts[1]["state"], "unknown")
        self.assertEqual(self.device.actions, [CLICK])

    async def test_interrupt_handoff(self):
        helper = Helper()
        entered = asyncio.Event()

        async def review(history, action, frame, can_continue):
            if action["action"] == "interact":
                entered.set()
                await asyncio.Future()
            return dict(decision="answer", text="new")

        helper.review = review
        rt = self.runtime([dict(action="interact", text="接管"), ANSWER], helper)
        old = rt.start("one")
        await entered.wait()
        await rt.start("two")
        self.assertTrue(old.cancelled())
        self.assertEqual([t["reply"] for t in self.session.turns], ["", "new"])

    async def test_review_can_return_and_enforce_limit(self):
        helper = Helper()

        async def review(history, action, frame, can_continue, limit=False):
            return (
                dict(decision="continue", text="go")
                if can_continue
                else dict(decision="answer", text="limit")
            )

        helper.review = review
        self.cfg = replace(self.cfg, executor=replace(self.cfg.executor, max_steps=2))
        rt = self.runtime([ANSWER, CLICK], helper)
        self.assertEqual((await rt.start("one"))["reply"], "limit")
        self.assertEqual(self.device.actions, [CLICK])
        self.assertEqual([r["text"] for r in self.session.reviews], ["go"])

    async def test_prefetch_only_committed_screens_and_returned_review(self):
        for enabled in (True, False):
            with self.subTest(enabled=enabled):
                self.session = Session(self.session.directory.parent)
                self.cfg = replace(self.cfg, helper=replace(self.cfg.helper, prefetch_images=enabled))
                helper = Helper()
                uploads = []
                helper.prefetch_step = lambda n, frame: uploads.append(n)

                async def review(history, action, frame, can_continue):
                    if action["action"] == "interact":
                        return dict(decision="continue", text="继续")
                    return dict(decision="answer", text="完成")

                helper.review = review
                rt = self.runtime([CLICK, dict(action="interact", text="申请"), ANSWER], helper)
                self.device.validate = lambda c: c.request.request_id != 1
                with patch(
                    "specuframe.observation.frame.Frame.save",
                    return_value={"screenshot": {"path": "test"}},
                ):
                    await asyncio.wait_for(rt.start("test"), 2)
                self.assertEqual(uploads, [1, 2] if enabled else [])

    async def test_prefill_overlaps_next_inference(self):
        rt = self.runtime([CLICK, OTHER, ANSWER])
        warm, release = asyncio.Event(), asyncio.Event()

        async def slow(lane, history):
            async with self.model.pool.locks[lane]:
                warm.set()
                await release.wait()

        self.model.warm = slow
        job = rt.start("click twice")
        await warm.wait()
        async with asyncio.timeout(1):
            while len(self.device.actions) < 2:
                await asyncio.sleep(0.001)
        self.assertFalse(job.done())
        self.assertFalse(any(r.step.step_id == 3 for r in self.model.requests))
        release.set()
        await job
        self.assertEqual(self.device.actions, [CLICK, OTHER])

    async def test_synchronous_group_waits_for_all(self):
        self.cfg = replace(self.cfg, context=ContextConfig(compaction="sync"))
        self.session.user("one")
        model = Model(self.cfg, [CLICK])
        ctx = Context(self.cfg, model, self.session)
        ctx.start(View())
        scheduler = Scheduler(self.cfg, model, ctx, self.device, self.device)
        winner, _ = await scheduler.decide(Step("s", 1, 1, ctx.history(), ctx.epoch), None)
        self.assertEqual({r.instance for r in model.requests}, {0, 1})
        self.assertEqual(len([r for r in self.session.trace.rows if r["event"] == "accept"]), 1)
        self.assertTrue(all(r.step is winner.current for r in model.requests))

    def seed_compression(self):
        self.session.user("first")
        self.session.append("step", step=1, action=CLICK)
        self.session.append("usage", tokens=50000, duration_ms=500)
        self.session.append("review", through=1, summary="progress")

    async def test_sf_s2_compression_continues_with_a_busy_replica(self):
        self.cfg = replace(
            self.cfg, executor=ExecutorConfig(execution="SF-S2", prefill="off", request_interval_ms=1)
        )
        self.seed_compression()
        rt = self.runtime([])
        busy, release, advanced = asyncio.Event(), asyncio.Event(), asyncio.Event()
        requests = []

        async def predict(req):
            requests.append(req)
            if req.step.step_id == 2:
                if req.instance == 0:
                    busy.set()
                    await release.wait()
                else:
                    await busy.wait()
                return OTHER, {}
            advanced.set()
            await release.wait()
            return ANSWER, {}

        self.model.predict = predict
        async with asyncio.timeout(2):
            job = rt.start("next")
            await advanced.wait()
            self.assertEqual(self.device.actions, [OTHER])
            slow, fast = requests[:2]
            # With a short launch interval a request can start before the last result wins.
            following = next(r for r in requests if r.step.step_id == 3)
            self.assertEqual([slow.instance, fast.instance, following.instance], [0, 1, 1])
            self.assertEqual(len({r.observation.frame_id for r in requests}), len(requests))
            self.assertIs(slow.step.history, fast.step.history)
            self.assertEqual(fast.step.history[0]["text"], "progress")
            self.assertEqual(following.step.history[0]["text"], "progress")
            self.assertEqual(following.step.history[-1]["action"], OTHER)
            self.assertEqual(following.step.step_id, 3)
            self.assertFalse(any(r["event"] == "cancel" for r in self.session.trace.rows))
            release.set()
            await job
        self.assertEqual(self.device.actions, [OTHER])
        self.assertEqual(self.model.prefills, [])

    async def test_sf_s1_resets_global_interval_at_each_step(self):
        self.cfg = replace(self.cfg, executor=ExecutorConfig(request_interval_ms=3000))
        rt = self.runtime([CLICK, OTHER, ANSWER])
        await asyncio.wait_for(rt.start("two steps"), 1)
        self.assertEqual(self.device.actions, [CLICK, OTHER])
        self.assertEqual([r.step.step_id for r in self.model.requests], [1, 2, 3])

    async def test_sf_s2_preserves_global_interval_across_steps(self):
        self.cfg = replace(
            self.cfg, executor=ExecutorConfig(
                execution="SF-S2", prefill="off", request_interval_ms=50
            )
        )
        rt = self.runtime([CLICK, ANSWER])
        await asyncio.wait_for(rt.start("two steps"), 1)
        launches = [r for r in self.session.trace.rows if r["event"] == "request"]
        self.assertEqual([r["step"] for r in launches], [1, 2])
        self.assertGreaterEqual(launches[1]["ms"] - launches[0]["ms"], 49)

    async def test_sf_s2_session_clock_survives_interruption_and_follow_up(self):
        self.cfg = replace(self.cfg, executor=ExecutorConfig(
            execution="SF-S2", prefill="off", request_interval_ms=80
        ))
        rt = self.runtime([])
        started = asyncio.Event()
        cancelled = asyncio.Event()
        histories = []

        async def predict(request):
            histories.append(request.step.history)
            if request.step.instruction_id == 1:
                started.set()
                try:
                    await asyncio.Future()
                finally:
                    cancelled.set()
            return ANSWER, {}

        self.model.predict = predict
        async with asyncio.timeout(2):
            old = rt.start("first")
            await started.wait()
            new = rt.start("second")
            await cancelled.wait()
            await new
            await rt.start("follow up")
        self.assertTrue(old.cancelled())
        self.assertEqual(self.device.actions, [])
        launches = [r for r in self.session.trace.rows if r["event"] == "request"]
        self.assertEqual([r["instruction"] for r in launches], [1, 2, 3])
        self.assertEqual([r["request"] for r in launches], [1, 2, 3])
        for a, b in zip(launches, launches[1:]):
            self.assertGreaterEqual(b["ms"] - a["ms"], 79)
        self.assertEqual([x["text"] for x in histories[-1] if x["kind"] == "user"],
                         ["first", "second", "follow up"])

    async def test_global_interval_covers_retries_and_busy_replicas(self):
        for mode in ("SF-S1", "SF-S2"):
            with self.subTest(mode=mode):
                cfg = replace(
                    self.cfg, executor=ExecutorConfig(
                        execution=mode, prefill="off", request_interval_ms=30
                    )
                )
                device, model = Device(), Model(cfg, [])
                scheduler = Scheduler(cfg, model, Context(cfg, model, self.session), device, device)
                calls = []
                both_busy, release = asyncio.Event(), asyncio.Event()
                loop = asyncio.get_running_loop()

                async def predict(req):
                    calls.append((req, loop.time()))
                    if req.request_id <= 2:
                        if req.request_id == 2:
                            both_busy.set()
                        await release.wait()
                        return CLICK, {}
                    if req.request_id == 3:
                        await asyncio.Future()
                    return OTHER, {}

                model.predict = predict
                device.validate = lambda check: check.action == OTHER
                async with asyncio.timeout(2):
                    try:
                        job = asyncio.create_task(scheduler.decide(Step("s", 1, 1, ()), None))
                        await both_busy.wait()
                        # Two slots elapse. No frames should be sampled for queued work.
                        await asyncio.sleep(0.070)
                        self.assertEqual(device.sequence, 2)
                        release.set()
                        winner, _ = await job
                        self.assertEqual(winner.request.request_id, 4)
                    finally:
                        job.cancel()
                        await asyncio.gather(job, return_exceptions=True)
                        await scheduler.cancel_workers()
                self.assertEqual(len(calls), 4)
                self.assertEqual(len({r.observation.frame_id for r, _ in calls}), 4)
                self.assertTrue(all(r.step is calls[0][0].step for r, _ in calls))
                for (_, start), (_, end) in zip(calls, calls[1:]):
                    self.assertGreaterEqual(end - start, 0.028)
                self.assertNotEqual(calls[2][0].instance, calls[3][0].instance)

    async def test_no_extra_delay_after_a_slow_return(self):
        self.cfg = replace(
            self.cfg, executor=ExecutorConfig(instances=1, request_interval_ms=200)
        )
        rt = self.runtime([ANSWER])
        self.device.validate = lambda check: check.request.request_id > 1
        loop = asyncio.get_running_loop()
        times = []

        async def predict(req):
            if req.request_id == 1:
                await asyncio.sleep(0.25)
            times.append(loop.time())
            return ANSWER, {}

        self.model.predict = predict
        await asyncio.wait_for(rt.start("retry"), 2)
        self.assertLess(times[1] - times[0], 0.15)

    async def test_sf_s2_compression_waits_for_every_replica_before_dispatch(self):
        self.cfg = replace(
            self.cfg, context=ContextConfig(wait_for_sync=True), executor=ExecutorConfig(
                execution="SF-S2", instances=4, request_interval_ms=1, prefill="off"
            )
        )
        self.seed_compression()
        rt = self.runtime([])
        release = asyncio.Event()
        batch = []

        async def predict(req):
            if req.step.step_id == 2:
                batch.append(req)
                if len(batch) == 4:
                    await release.wait()
                return OTHER, {}
            return ANSWER, {}

        self.model.predict = predict
        async with asyncio.timeout(2):
            job = rt.start("next")
            while len(batch) < 4 or not any(
                r["event"] == "accept" for r in self.session.trace.rows
            ):
                await asyncio.sleep(0.001)
            self.assertEqual(self.device.actions, [])
            self.assertEqual({r.instance for r in batch}, set(range(4)))
            self.assertEqual(len({r.observation.frame_id for r in batch}), 4)
            self.assertTrue(all(r.step.history == batch[0].step.history for r in batch))
            self.assertEqual(batch[0].step.history[0]["text"], "progress")
            release.set()
            await job
        self.assertEqual(self.device.actions, [OTHER])
        self.assertEqual(self.model.prefills, [])
        self.assertFalse(any(r["event"] == "prepare" for r in self.session.trace.rows))

    async def test_two_batches_and_suffix(self):
        for count in (1, 2, 3, 4):
            cfg = replace(self.cfg, executor=replace(self.cfg.executor, instances=count))
            model = Model(cfg, [])
            ctx = Context(cfg, model, self.session)
            view = View(0, "summary")
            ctx.start(view)
            if count == 1:
                self.assertTrue(ctx.sync)
                continue
            first = ctx.active
            self.assertEqual(len(first), (count + 1) // 2)
            for batch in (1, 2):
                await asyncio.gather(*ctx.preparing.values())
                await ctx.settle()
                ctx.launch(ctx.active[0])
                self.assertEqual(len(ctx.prefills), count - 1)
                self.assertEqual(ctx.batch, batch)
                await ctx.settle()
                if batch == 1:
                    self.assertFalse(set(first).intersection(ctx.active))
            self.assertEqual(ctx.active, tuple(range(count)))
            self.assertEqual(ctx.view, view)
            await ctx.close()

    async def test_no_prefill_prefix_ranking(self):
        cfg = replace(self.cfg, executor=replace(self.cfg.executor, prefill="off"))
        model = Model(cfg, [ANSWER])
        model.score = lambda lane, history: lane
        ctx = Context(cfg, model, self.session)
        scheduler = Scheduler(cfg, model, ctx, self.device, self.device)
        await scheduler.decide(Step("s", 1, 1, ()), None)
        self.assertEqual(model.requests[0].instance, 1)
        ctx.launch(0)
        self.assertFalse(ctx.prefills)

    async def test_review_order_and_coalescing(self):
        self.session.user("one")
        helper = Helper()
        waits = {i: asyncio.Event() for i in range(0, 10, 2)}
        called = []

        async def ordinary(history, n, obs, owner):
            called.append(n)
            await waits[n].wait()
            return dict(planning_advice=str(n))

        helper.ordinary = ordinary
        board = Board(
            HelperConfig(review_interval_steps=2, max_parallel_reviews=2), helper, self.session
        )
        self.addAsyncCleanup(board.close)
        board.reset(1)
        for n in (0, 2, 4, 6):
            board.offer(Step("s", 1, n + 1, ()), None)
        waits[2].set()
        waits[6].set()
        async with asyncio.timeout(1):
            while len(board.ready) < 2:
                await asyncio.sleep(0.001)
        self.assertEqual(called, [0, 2, 6])
        self.assertFalse(self.session.reviews)
        board.publish()
        waits[0].set()
        await asyncio.gather(*board.jobs)
        board.publish()
        self.assertEqual([r["through"] for r in self.session.reviews], [6])

    async def test_wait_cap_and_history_tail(self):
        rt = self.runtime([dict(action="wait", time=5), CLICK, ANSWER])
        rt.cfg = replace(rt.cfg, device=replace(rt.cfg.device, model_wait_cap_ms=10))
        await rt.start("one")
        self.assertEqual(self.session.steps[0]["action"]["time"], 0.01)
        view = self.session.history(1, "progress")
        self.assertEqual([r["step"] for r in view if r["kind"] == "step"], [2, 3])
        self.assertIn("one", [r.get("text") for r in view])
        self.assertEqual(len(self.session.steps), 3)

    async def test_sf_s2_reuse_switch(self):
        for reuse in (False, True):
            cfg = replace(
                self.cfg,
                executor=ExecutorConfig(
                    execution="SF-S2", prefill="off", reuse_cross_step=reuse, request_interval_ms=1
                ),
            )
            device = Device()
            device.allow_reuse = lambda check: True
            model = Model(cfg, [])
            sent, second = asyncio.Event(), asyncio.Event()

            async def ordered(r):
                if r.step.step_id == 1 and r.instance == 0:
                    await sent.wait()
                    return CLICK, {}
                if r.step.step_id == 1:
                    sent.set()
                    await second.wait()
                    return OTHER, {}
                second.set()
                await asyncio.sleep(0.02)
                return OTHER, {}

            model.predict = ordered
            scheduler = Scheduler(cfg, model, Context(cfg, model, self.session), device, device)
            try:
                await scheduler.decide(Step("s", 1, 1, ()), None)
                check, _ = await scheduler.decide(Step("s", 1, 2, ()), None)
                self.assertEqual(check.late, reuse)
            finally:
                await scheduler.cancel_workers()

    async def test_rejected_candidate_keeps_history_until_commit(self):
        rt = self.runtime([], Helper())
        other = asyncio.Event()

        async def predict(req):
            self.model.requests.append(req)
            if req.step.step_id > 1:
                return ANSWER, {}
            if req.instance == 0:
                await other.wait()
                return CLICK, {}
            other.set()
            await asyncio.sleep(0.002)
            return OTHER, {}

        self.model.predict = predict
        self.device.validate = lambda check: check.action != CLICK
        async with asyncio.timeout(1):
            await rt.start("choose")
        self.assertEqual(self.device.actions, [OTHER])
        first = [r for r in self.model.requests if r.step.step_id == 1]
        self.assertGreaterEqual(len(first), 2)
        self.assertTrue(all(r.step.history is first[0].step.history for r in first))
        self.assertEqual(self.session.steps[0]["lane"], 1)
        self.assertEqual(len(self.session.reviews), 1)
        self.assertFalse(any(r["kind"] == "review" for r in first[0].step.history))
        second = next(r for r in self.model.requests if r.step.step_id == 2)
        self.assertEqual(sum(r["kind"] == "review" for r in second.step.history), 1)
        self.assertEqual(
            next(r for r in second.step.history if r["kind"] == "step")["result"]["state"], "completed"
        )

    async def test_advice_while_stopped_does_not_cross_turn(self):
        helper = Helper()
        release, entered = asyncio.Event(), asyncio.Event()
        called = []

        async def ordinary(history, through, observation, owner):
            called.append(owner)
            entered.set()
            await release.wait()
            return dict(planning_advice=str(owner))

        helper.ordinary = ordinary
        rt = self.runtime([CLICK, ANSWER], helper)
        old = rt.start("first")
        await entered.wait()
        new = rt.start("second")
        release.set()
        await new
        self.assertTrue(old.cancelled())
        self.assertEqual(called, [1, 2])
        self.assertEqual([r["text"] for r in self.session.reviews], ["2"])

    async def test_serial_rejection_does_not_speculate(self):
        self.cfg = replace(
            self.cfg, executor=ExecutorConfig(instances=1, execution="serial", request_interval_ms=0)
        )
        rt = self.runtime([ANSWER])
        seen = []

        async def reference(req, n):
            await asyncio.sleep(0.005)
            seen.append(len(self.model.requests))
            return await self.device.observe(n)

        self.device.reference = reference
        self.device.validate = lambda check: len(seen) > 1
        await rt.start("one")
        self.assertEqual(seen, [1, 2])
        self.assertEqual(len(self.session.steps), 1)

    async def test_continuous_uses_receipt_gate(self):
        self.cfg = replace(
            self.cfg, executor=ExecutorConfig(execution="SF-S2", prefill="off", request_interval_ms=1)
        )
        rt = self.runtime([CLICK, OTHER, ANSWER])
        release = asyncio.Event()

        async def execute(check, current):
            self.device.actions.append(check.action)
            await release.wait()
            return dict(state="completed", dispatch_started=True)

        self.device.execute = execute
        job = rt.start("two")
        async with asyncio.timeout(1):
            while not any(r.step.step_id == 2 for r in self.model.requests):
                await asyncio.sleep(0.001)
        self.assertEqual(self.device.actions, [CLICK])
        release.set()
        await job
        self.assertEqual(self.device.actions, [CLICK, OTHER])

    async def test_receipt_cutoff_uses_launch_even_when_result_arrives_after_settle(self):
        for reuse in (False, True):
            with self.subTest(reuse=reuse):
                cfg = Settings(executor=ExecutorConfig(
                    execution="SF-S2", instances=1, prefill="off",
                    request_interval_ms=1, reuse_cross_step=reuse,
                ))
                model, device = Model(cfg, []), Device()
                self.session.user("test")
                ctx = Context(cfg, model, self.session)
                ctx.sync = True
                sch = Scheduler(cfg, model, ctx, device, device)
                receipt = asyncio.get_running_loop().create_future()
                settled = asyncio.Event()
                validated = []
                device.validate = lambda check: validated.append(check.action) or True

                async def predict(req):
                    model.requests.append(req)
                    if len(model.requests) == 1:
                        receipt.set_result(dict(state="completed"))
                        await settled.wait()
                        return OTHER, {}
                    return CLICK, {}

                async def gate():
                    await receipt
                    settled.set()

                model.predict = predict
                try:
                    async with asyncio.timeout(1):
                        winner, _ = await sch.decide(Step("s", 1, 2, ()), None, gate(), receipt=receipt)
                finally:
                    await sch.cancel_workers()
                self.assertEqual(winner.action, OTHER if reuse else CLICK)
                self.assertEqual(validated, [winner.action])
                self.assertEqual([r.before_receipt for r in model.requests],
                                 [False] if reuse else [True, False])

    async def test_early_terminal_and_error_release_lane_before_receipt(self):
        self.cfg = replace(self.cfg, executor=ExecutorConfig(
            execution="SF-S2", instances=1, prefill="off", request_interval_ms=1, max_errors=1
        ))
        rt = self.runtime([], Helper())
        release = asyncio.Event()
        early = []

        async def execute(check, current):
            await release.wait()
            return dict(state="completed", dispatch_started=True)

        async def predict(req):
            if req.step.step_id == 1:
                return CLICK, {}
            if req.before_receipt:
                early.append(req.request_id)
                if len(early) == 1:
                    await req.on_terminal("interact")
                release.set()
                raise ValueError("discard before counting prediction errors")
            return ANSWER, {}

        self.device.execute = execute
        self.model.predict = predict
        await asyncio.wait_for(rt.start("test"), 1)
        rows = self.session.trace.rows
        self.assertGreaterEqual(len(early), 2)
        self.assertEqual([r["request"] for r in rows if r.get("reason") == "before_receipt"], early)
        self.assertEqual([r["kind"] for r in rows if r["event"] == "review_start"], ["answer"])
        self.assertFalse(any(r["event"] == "validate" and r["request"] in early for r in rows))

    def continuous_runtime(self, actions=(), helper=None):
        self.cfg = replace(
            self.cfg,
            executor=ExecutorConfig(execution="SF-S2", prefill="off", request_interval_ms=0),
        )
        return self.runtime(actions, helper)

    async def test_projection_is_private_until_the_real_receipt(self):
        helper = Helper()
        reviews = []
        rt = self.continuous_runtime([CLICK, ANSWER], helper)
        rt.board.cfg = replace(rt.board.cfg, review_interval_steps=1)
        release = asyncio.Event()

        async def execute(check, current):
            await release.wait()
            return dict(state="completed", dispatch_started=True, native_total_ms=42)

        async def ordinary(history, through, observation, owner):
            if through:
                reviews.append(history)
            return {}

        self.device.execute = execute
        helper.ordinary = ordinary
        job = rt.start("one")
        async with asyncio.timeout(1):
            while len([r for r in self.model.requests if r.step.step_id == 2]) < 2:
                await asyncio.sleep(0.001)
        speculative = [r for r in self.model.requests if r.step.step_id == 2]
        self.assertTrue(all(r.step is speculative[0].step for r in speculative))
        self.assertEqual(speculative[0].step.history[-1]["result"], {"state": "completed"})
        self.assertNotIn(1, self.session.receipts)
        restored = Session(self.session.directory.parent, self.session.key)
        self.assertEqual(restored.history()[-1]["result"]["state"], "unknown")
        self.assertFalse(reviews)
        self.assertEqual(len(self.session.steps), 1)
        release.set()
        await asyncio.wait_for(job, 1)
        self.assertEqual(reviews[0][-1]["result"]["native_total_ms"], 42)
        self.assertEqual(self.session.receipts[1]["native_total_ms"], 42)
        self.assertEqual(speculative[0].step.history[-1]["result"], {"state": "completed"})

    async def test_refusal_discards_queued_and_running_predictions(self):
        rt = self.continuous_runtime()
        started = asyncio.Event()
        cancelled = asyncio.Event()
        attempts = []
        fresh = []

        async def execute(check, current):
            attempts.append(check.action)
            await started.wait()
            return dict(state="failed", dispatch_started=False, error="not sent")

        async def predict(req):
            if req.step.step_id == 1:
                return CLICK, {}
            last = req.step.history[-1]
            if req.step.epoch:
                fresh.append(req)
                return ANSWER, {}
            self.assertEqual(last["result"]["state"], "completed")
            if req.instance == 0:
                return OTHER, {}
            started.set()
            try:
                await asyncio.Future()
            finally:
                cancelled.set()

        self.device.execute = execute
        self.model.predict = predict
        result = await asyncio.wait_for(rt.start("one"), 1)
        self.assertTrue(cancelled.is_set())
        self.assertEqual(result["reply"], "ok")
        self.assertEqual(attempts, [CLICK])
        self.assertTrue(fresh)
        self.assertEqual(fresh[0].step.step_id, 2)
        self.assertEqual(fresh[0].step.history[-1]["result"]["error"], "not sent")
        self.assertEqual(self.session.receipts[1]["state"], "failed")
        self.assertEqual(self.session.steps[-1]["action"], ANSWER)
        self.assertEqual(sum(x["event"] == "receipt_invalidated" for x in self.session.trace.rows), 1)

    async def test_negative_receipt_interrupts_before_any_prediction_returns(self):
        rt = self.continuous_runtime()
        entered = asyncio.Event()
        cancelled = asyncio.Event()

        async def execute(check, current):
            await entered.wait()
            return dict(state="failed", dispatch_started=False)

        async def predict(req):
            if req.step.step_id == 1:
                return CLICK, {}
            if req.step.epoch:
                return ANSWER, {}
            entered.set()
            try:
                await asyncio.Future()
            finally:
                cancelled.set()

        self.device.execute = execute
        self.model.predict = predict
        await asyncio.wait_for(rt.start("click"), 1)
        self.assertTrue(cancelled.is_set())
        self.assertEqual(self.session.receipts[1]["state"], "failed")

    async def test_uncertain_receipt_blocks_optimistic_commit(self):
        rt = self.continuous_runtime([CLICK, OTHER, ANSWER])

        async def execute(check, current):
            self.device.actions.append(check.action)
            while not any(r.step.step_id == 2 for r in self.model.requests):
                await asyncio.sleep(0)
            raise ConnectionError

        self.device.execute = execute
        with self.assertRaisesRegex(RuntimeError, "uncertain"):
            await asyncio.wait_for(rt.start("one"), 1)
        self.assertEqual(self.device.actions, [CLICK])
        self.assertEqual(self.session.receipts[1]["state"], "unknown")
        self.assertEqual(len(self.session.steps), 1)

    async def test_new_instruction_never_projects_an_old_action(self):
        rt = self.continuous_runtime([CLICK, ANSWER])
        sent, release = asyncio.Event(), asyncio.Event()

        async def execute(check, current):
            sent.set()
            await release.wait()
            return dict(state="completed", dispatch_started=True)

        self.device.execute = execute
        old = rt.start("one")
        await asyncio.wait_for(sent.wait(), 1)
        job = rt.start("two")
        async with asyncio.timeout(1):
            while not any(r.step.instruction_id == 2 for r in self.model.requests):
                await asyncio.sleep(0)
        new = next(r for r in self.model.requests if r.step.instruction_id == 2)
        self.assertEqual(new.step.history[-2]["result"]["state"], "unknown")
        release.set()
        await asyncio.wait_for(job, 1)
        self.assertTrue(old.cancelled())
        self.assertEqual(self.session.receipts[1]["state"], "completed")

    async def test_switch_retains_new_instructions_and_trajectory(self):
        rt = self.runtime([CLICK, OTHER, ANSWER])
        await rt.start("one")
        ctx = Context(self.cfg, self.model, self.session)
        ctx.start(View(1, "progress"))
        self.session.user("two")
        await asyncio.gather(*ctx.preparing.values())
        await ctx.settle()
        ctx.launch(0)
        await ctx.settle()
        rows = ctx.history()
        self.assertEqual([r["step"] for r in rows if r["kind"] == "step"], [2, 3])
        self.assertEqual([r["text"] for r in rows if r["kind"] == "user"], ["two"])
        await ctx.close()
        restored = Context(
            self.cfg, self.model, Session(self.session.directory.parent, self.session.key)
        )
        self.assertEqual(restored.history(), rows)

    async def test_compaction_gain_and_gap(self):
        self.cfg = replace(self.cfg, context=ContextConfig(compaction="sync", gain_per_step=1000))
        rt = self.runtime([CLICK, OTHER, ANSWER])
        await rt.start("one")
        ctx = Context(self.cfg, self.model, self.session)
        ctx.metrics = {2: 50000, 3: 50200}
        ctx.costs.extend([500] * 5)
        self.session.append("review", through=2, text="", summary="progress")
        ctx.trigger()
        self.assertEqual(ctx.view, View(2, "progress"))
        self.session.append("review", through=3, text="", summary="later")
        ctx.metrics = {3: 55000}
        ctx.trigger()
        self.assertEqual(ctx.view.through, 2)

    async def test_failed_preparation_keeps_complete_history(self):
        rt = self.runtime([CLICK, ANSWER])
        await rt.start("one")
        ctx = Context(self.cfg, self.model, self.session)

        async def fail(lane, history):
            raise ValueError

        self.model.warm = fail
        ctx.start(View(1, "progress"))
        await asyncio.sleep(0)
        await ctx.settle()
        self.assertEqual(ctx.view, View())
        self.assertEqual(ctx.active, (0, 1))
        self.assertEqual(len([r for r in ctx.history() if r["kind"] == "step"]), 2)
        self.assertTrue(any(r["event"] == "compression_aborted" for r in self.session.trace.rows))

    async def test_new_request_precedes_slow_old_receipt(self):
        rt = self.runtime([CLICK, OTHER, ANSWER])
        sent, release = asyncio.Event(), asyncio.Event()

        async def execute(check, current):
            self.device.actions.append(check.action)
            sent.set()
            await release.wait()
            return dict(state="completed", dispatch_started=True)

        self.device.execute = execute
        rt.start("one")
        await sent.wait()
        job = rt.start("two")
        try:
            async with asyncio.timeout(1):
                while not any(r.step.instruction_id == 2 for r in self.model.requests):
                    await asyncio.sleep(0.001)
            self.assertEqual(self.device.actions, [CLICK])
        finally:
            release.set()
        await job
        self.assertEqual(self.device.actions, [CLICK, OTHER])
