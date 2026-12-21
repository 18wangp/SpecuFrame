"""Streaming terminal calls own their place in the same queue as device actions."""

import asyncio
from dataclasses import replace
import json
from tempfile import TemporaryDirectory
import unittest

from specuframe.config import Settings, ExecutorConfig, HelperConfig
from specuframe.candidates import Step
from specuframe.context import Context
from specuframe.executor.scheduler import Scheduler
from specuframe.replay import Device, Model, Helper
from specuframe.runtime import Runtime
from specuframe.session import Session

CLICK = {"action": "click", "coordinate": [80, 90]}


class EarlyTerminalTests(unittest.IsolatedAsyncioTestCase):
    def setup_runtime(self, execution="SF-S2", helper=None):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.session = Session(temp.name)
        self.cfg = Settings(
            executor=ExecutorConfig(
                execution=execution,
                instances=1 if execution == "serial" else 2,
                prefill="off",
                stagger_ms=0,
                repeat_delay_ms=0,
            ),
            helper=HelperConfig(enabled=helper is not None),
        )
        self.device = Device()
        self.model = Model(self.cfg, [])
        rt = Runtime(self.cfg, self.session, self.device, self.model, self.device, helper)
        self.addAsyncCleanup(rt.close)
        return rt

    def events(self, kind):
        return [r for r in self.session.trace.rows if r["event"] == kind]

    async def test_delegated_winner_starts_review_without_consuming_body(self):
        for mode in ("SF-S1", "SF-S2"):
            for kind in ("answer", "interact"):
                with self.subTest(mode=mode, kind=kind), self.assertNoLogs(
                    "asyncio", level="ERROR"
                ):
                    async with asyncio.timeout(2):
                        helper = Helper()
                        rt = self.setup_runtime(mode, helper)
                        ready, release, closed = asyncio.Event(), asyncio.Event(), asyncio.Event()
                        validating, other_ready = asyncio.Event(), asyncio.Event()
                        calls, body = [], []

                        async def reference(request, confirmed):
                            validating.set()
                            await other_ready.wait()
                            return await self.device.observe(confirmed)

                        async def predict(req):
                            if req.request_id == 1:
                                try:
                                    await req.on_terminal(kind)
                                    body.append(kind)
                                    return dict(action=kind, text="草稿"), {}
                                finally:
                                    closed.set()
                            await validating.wait()
                            other_ready.set()
                            return CLICK, {}

                        async def review(history, action, frame, can_continue):
                            calls.append(action)
                            ready.set()
                            await release.wait()
                            decision = "handoff" if kind == "interact" else "answer"
                            return dict(decision=decision, text="审核完成")

                        self.model.predict = predict
                        helper.review = review
                        self.device.reference = reference
                        job = rt.start("测试")
                        await ready.wait()
                        await closed.wait()
                        release.set()
                        self.assertEqual((await job)["reply"], "审核完成")
                        self.assertEqual(calls, [dict(action=kind)])
                        self.assertFalse(body or self.device.actions)
                        self.assertEqual(len(self.events("validate")), 1)
                        self.assertTrue(self.events("result")[0]["name_only"])
                        times = self.session.trace.report()["milliseconds"]
                        self.assertEqual(times["terminal_name"]["n"], 1)
                        self.assertEqual(self.session.steps[0]["action"], dict(action=kind))
                        self.assertEqual(
                            [r["event"] for r in self.session.trace.rows
                             if r.get("request") == 1 and r["event"] in
                             ("terminal_name", "accept", "review_start", "cancel")],
                            ["terminal_name", "accept", "review_start"],
                        )

    async def test_interrupt_cancels_delegated_decision(self):
        helper = Helper()
        rt = self.setup_runtime(helper=helper)
        started, cancelled = asyncio.Event(), asyncio.Event()

        async def predict(req):
            await req.on_terminal("interact" if req.step.instruction_id == 1 else "answer")
            raise AssertionError("unexpected body read")

        async def review(history, action, *args):
            if action["action"] == "interact":
                started.set()
                try:
                    await asyncio.Future()
                finally:
                    cancelled.set()
            return dict(decision="answer", text="second")

        self.model.predict = predict
        helper.review = review
        async with asyncio.timeout(2):
            first = rt.start("one")
            await started.wait()
            self.assertEqual((await rt.start("two"))["reply"], "second")
            await cancelled.wait()
            await asyncio.gather(first, return_exceptions=True)
            self.assertTrue(first.cancelled())
            self.assertEqual(self.session.turns[0]["status"], "interrupted")

    async def test_nonstreaming_delegation_and_continuation_hide_drafts(self):
        helper = Helper()
        rt = self.setup_runtime("SF-S1", helper)
        self.model.actions = [dict(action=k, text="私有草稿") for k in ("interact", "answer")]
        calls = []

        async def review(history, action, *args):
            calls.append((history, action))
            if len(calls) == 1:
                return dict(decision="continue", text="核对结果")
            return dict(decision="answer", text="最终答复")

        helper.review = review
        self.assertEqual((await asyncio.wait_for(rt.start("test"), 2))["reply"], "最终答复")
        self.assertEqual([a for h, a in calls], [dict(action="interact"), dict(action="answer")])
        self.assertIn("核对结果", str(calls[1][0]))
        self.assertNotIn("私有草稿", str(calls) + str(self.session.history()))

    async def test_rejected_terminal_stream_closed_before_body(self):
        rt = self.setup_runtime("serial")
        after_name = []
        self.device.validate = lambda check: check.action["action"] == "answer"

        async def predict(req):
            name = "interact" if req.request_id == 1 else "answer"
            await req.on_terminal(name)
            after_name.append(name)
            return dict(action=name, text="ok"), {}

        self.model.predict = predict
        await asyncio.wait_for(rt.start("test"), 2)
        self.assertEqual(after_name, ["answer"])
        self.assertEqual([r["reason"] for r in self.events("reject")], ["validation_failed"])
        self.assertEqual(len(self.session.steps), 1)

    async def test_broken_body_retries_same_step_with_fresh_observation(self):
        rt = self.setup_runtime("serial")
        frames = []

        async def predict(req):
            frames.append(req.observation.frame_id)
            await req.on_terminal("answer")
            if req.request_id == 1:
                raise ConnectionError
            if req.request_id == 2:
                return CLICK, {}
            return dict(action="answer", text="ok"), {}

        self.model.predict = predict
        self.assertEqual((await asyncio.wait_for(rt.start("retry"), 2))["reply"], "ok")
        self.assertEqual(len(set(frames)), 3)
        self.assertEqual(len(self.events("terminal_abort")), 2)
        self.assertEqual(self.session.trace.report()["wins"], {0: 1})
        self.assertFalse(self.device.actions)
        self.assertEqual(len(self.session.steps), 1)

    async def test_user_interrupt_during_body_revokes_selection(self):
        rt = self.setup_runtime("serial")
        waiting = asyncio.Event()

        async def predict(req):
            await req.on_terminal("answer")
            if req.step.instruction_id == 1:
                waiting.set()
                await asyncio.Future()
            return dict(action="answer", text="second"), {}

        self.model.predict = predict
        first = rt.start("one")
        await asyncio.wait_for(waiting.wait(), 2)
        self.assertEqual((await asyncio.wait_for(rt.start("two"), 2))["reply"], "second")
        self.assertTrue(first.cancelled())
        self.assertEqual([s["instruction"] for s in self.session.steps], [2])
        self.assertEqual(self.session.trace.report()["wins"], {0: 1})

    async def test_terminal_from_older_step_cannot_claim_current_step(self):
        self.setup_runtime()
        self.session.user("test")
        ctx = Context(self.cfg, self.model, self.session)
        sch = Scheduler(self.cfg, self.model, ctx, self.device, self.device)
        self.addAsyncCleanup(sch.cancel_workers)
        started, fire = asyncio.Event(), asyncio.Event()

        async def predict(req):
            if req.request_id == 1:
                started.set()
                await fire.wait()
                await req.on_terminal("interact")
                return dict(action="interact", text="old"), {}
            if req.step.step_id == 1:
                await started.wait()
                return CLICK, {}
            fire.set()
            while not self.events("reject"):
                await asyncio.sleep(0)
            await req.on_terminal("answer")
            return dict(action="answer", text="new"), {}

        self.model.predict = predict
        first = Step("s", 1, 1, ())
        async with asyncio.timeout(2):
            await sch.decide(first, None)
            result, _ = await sch.decide(replace(first, step_id=2), None)
        self.assertEqual(result.action["text"], "new")
        self.assertIn("stale_terminal", [r["reason"] for r in self.events("reject")])

    async def test_qwen_packet_split_and_no_body_on_rejection(self):
        try:
            import httpx
            from specuframe.models.qwen import Qwen
            from PIL import Image
        except ModuleNotFoundError:
            self.skipTest("requires live dependencies")
        from io import BytesIO

        rt = self.setup_runtime("serial")
        buf = BytesIO()
        Image.new("RGB", (32, 64)).save(buf, "JPEG")
        orig = self.device.observe

        async def obs(n):
            o = await orig(n)
            return replace(o, data=replace(o.data, image=buf.getvalue(), size=(32, 64)))

        self.device.observe = obs
        self.device.validate = lambda c: c.action["action"] == "answer"
        read = []

        def packet(f, done=False):
            choice = dict(
                delta={"tool_calls": [dict(index=0, function=f)]},
                finish_reason="tool_calls" if done else None,
            )
            return ("data: " + json.dumps(dict(choices=[choice])) + "\n\n").encode()

        class Stream(httpx.AsyncByteStream):
            async def __aiter__(stream):
                name = next(names)
                yield packet(dict(name=name[:3]))
                read.append((name, "prefix", len(self.events("validate"))))
                yield packet(dict(name=name[3:]))
                read.append((name, "body", len(self.events("accept"))))
                yield packet(dict(arguments='{"text":"ok"}'), True)

        names = iter(["interact", "answer"])
        cfg = replace(self.cfg, executor=replace(self.cfg.executor, endpoints=("http://mock",)))
        rt.model = Qwen(
            cfg,
            self.session,
            transport=httpx.MockTransport(lambda _: httpx.Response(200, stream=Stream())),
        )
        self.addAsyncCleanup(rt.model.close)
        self.assertEqual((await asyncio.wait_for(rt.start("run"), 2))["reply"], "ok")
        self.assertEqual(
            read, [("interact", "prefix", 0), ("answer", "prefix", 1), ("answer", "body", 1)]
        )

    async def test_receipt_gate_precedes_terminal_admission(self):
        self.setup_runtime()
        self.session.user("test")
        ctx = Context(self.cfg, self.model, self.session)
        scheduler = Scheduler(self.cfg, self.model, ctx, self.device, self.device)
        self.addAsyncCleanup(scheduler.cancel_workers)
        gate = asyncio.Event()
        entered = asyncio.Event()

        async def predict(req):
            entered.set()
            await req.on_terminal("answer")
            return dict(action="answer", text="ok"), {}

        self.model.predict = predict
        async with asyncio.timeout(2):
            job = asyncio.create_task(scheduler.decide(Step("s", 1, 2, ()), None, gate.wait()))
            await entered.wait()
            self.assertTrue(self.events("terminal_name"))
            self.assertFalse(self.events("validate") or self.events("accept"))
            gate.set()
            winner, _ = await job
            self.assertEqual(winner.action["text"], "ok")
            self.assertEqual(len(self.events("validate")), 1)

    async def test_sync_waits_for_peer_without_replacing_accepted_terminal(self):
        self.setup_runtime()
        self.session.user("test")
        ctx = Context(self.cfg, self.model, self.session)
        ctx.sync = True
        scheduler = Scheduler(self.cfg, self.model, ctx, self.device, self.device)
        self.addAsyncCleanup(scheduler.cancel_workers)
        selected, release = asyncio.Event(), asyncio.Event()

        async def predict(req):
            if req.request_id == 1:
                await req.on_terminal("interact")
                selected.set()
                return dict(action="interact", text="help"), {}
            await release.wait()
            await req.on_terminal("answer")
            return dict(action="answer", text="other"), {}

        self.model.predict = predict
        async with asyncio.timeout(2):
            job = asyncio.create_task(scheduler.decide(Step("s", 1, 1, ()), None))
            await selected.wait()
            self.assertFalse(job.done())
            release.set()
            winner, _ = await job
            self.assertEqual(winner.action["text"], "help")
            self.assertEqual(len(self.events("result")), 2)
            self.assertEqual(len(self.events("accept")), 1)

    async def test_review_starts_before_sync_barrier_without_reading_peer_body(self):
        self.setup_runtime(helper=Helper())
        self.session.user("test")
        ctx = Context(self.cfg, self.model, self.session)
        ctx.sync = True
        scheduler = Scheduler(self.cfg, self.model, ctx, self.device, self.device)
        self.addAsyncCleanup(scheduler.cancel_workers)
        selected, release = asyncio.Event(), asyncio.Event()
        reads, reviews = [], []

        def on_review(check):
            reviews.append(check.action)
            selected.set()

        async def predict(req):
            if req.request_id != 1:
                await release.wait()
            await req.on_terminal("interact" if req.request_id == 1 else "answer")
            reads.append(req.request_id)
            return dict(action="answer", text="peer"), {}

        scheduler.on_review = on_review
        self.model.predict = predict
        async with asyncio.timeout(2):
            job = asyncio.create_task(scheduler.decide(Step("s", 1, 1, ()), None))
            await selected.wait()
            self.assertFalse(job.done())
            release.set()
            winner, _ = await job
            self.assertEqual(reviews, [dict(action="interact")])
            self.assertEqual(winner.action, reviews[0])
            self.assertFalse(reads)
