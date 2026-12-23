"""Feedback follows observed progress, independent of the number of model attempts."""

import asyncio
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest

from specuframe.candidates import Check, Observation, Request, Step
from specuframe.config import ExecutorConfig, HelperConfig, Settings
from specuframe.executor.scheduler import Scheduler
from specuframe.observation.frame import Frame
from specuframe.replay import Device, Model
from specuframe.runtime import Runtime
from specuframe.session import Session

try:
    from PIL import Image, ImageDraw
except ModuleNotFoundError:
    Image = None
else:
    from specuframe.observation.video_click import encode_luma
    from specuframe.validation.repetition import RepeatFeedback
    from specuframe.validation.screen import Screen


CLICK = dict(action="click", coordinate=[500, 500])
UP = dict(action="swipe", coordinate=[500, 800], coordinate2=[500, 200])
DOWN = dict(action="swipe", coordinate=[500, 200], coordinate2=[500, 800])
LEFT = dict(action="swipe", coordinate=[800, 250], coordinate2=[200, 250])
BACK = dict(action="system_button", button="Back")
DONE = dict(action="answer", text="done")


def frame(value=0, box=None, text=""):
    im = Image.new("L", (140, 304), value)
    if box:
        ImageDraw.Draw(im).rectangle(box, fill=255)
    return Frame(size=im.size, metrics={"click_luma": encode_luma(im)},
                 tree={"source": "ocr", "text": text})


@unittest.skipUnless(Image, "requires Pillow")
class RepeatTests(unittest.TestCase):
    def setUp(self):
        self.tracker = RepeatFeedback()

    def record(self, action, f):
        step = Step("session", 1, 1, ())
        obs = Observation(1, 0, f)
        self.tracker.record(Check(Request(1, 0, step, obs), action, step, obs, None))

    def test_click_allows_retry_and_requires_same_target(self):
        self.record(CLICK, frame())
        self.assertFalse(self.tracker.hint(frame()))
        self.record(dict(CLICK, coordinate=[506, 497]), frame())
        self.assertIn("点击", self.tracker.hint(frame()))
        self.assertFalse(self.tracker.hint(frame(box=(65, 146, 75, 158))))
        self.assertFalse(self.tracker.hint(frame(150)))
        self.record(dict(CLICK, coordinate=[550, 600]), frame())
        self.assertFalse(self.tracker.hint(frame()))

    def test_click_ignores_motion_outside_panel_and_resets(self):
        self.record(CLICK, frame())
        self.record(CLICK, frame(box=(0, 16, 130, 28)))
        self.assertTrue(self.tracker.hint(frame()))
        self.record(dict(action="wait", time=1), frame())
        self.assertFalse(self.tracker.hint(frame()))

    def test_stable_control_panel_over_moving_video(self):
        text = 'V1 "8" box=[480,490,520,510]\nV2 "9" box=[480,560,520,580]'
        for kind in ("click", "long_press"):
            self.tracker = RepeatFeedback(recovery=True)
            action = dict(CLICK, action=kind)
            self.record(action, frame(text=text))
            self.record(action, frame(box=(0, 15, 139, 108), text=text))
            self.assertEqual(self.tracker.count(frame(text=text)), 2)
            for other in ("", text.replace('"8"', '"7"'), text.replace('560', '600')):
                self.assertEqual(self.tracker.count(frame(text=other)), 0)
            for box in ((65, 146, 75, 158), (0, 166, 139, 178)):
                self.assertEqual(self.tracker.count(frame(box=box, text=text)), 0)

    def test_stationary_toolbar_during_load_is_not_a_stable_panel(self):
        text = ('V1 "搜索" box=[480,70,520,100]\nV2 "标题" box=[100,70,220,100]'
                '\nV3 "12:59" box=[30,20,120,36]')
        action = dict(CLICK, coordinate=[500, 86])
        self.record(action, frame(text=text))
        self.record(action, frame(box=(0, 160, 139, 300), text=text))
        self.assertFalse(self.tracker.hint(frame(text=text)))

    def test_click_hint_only_reports_the_accepted_click_count(self):
        self.record(CLICK, frame())
        for count in range(2, 7):
            self.record(CLICK, frame())
            expected = f"提醒：你已连续点击同一位置 {count} 次。"
            for _ in range(3):
                self.assertEqual(self.tracker.hint(frame()), expected)

    def test_visible_progress_starts_a_new_click_streak(self):
        for _ in range(4):
            self.record(CLICK, frame())
        self.assertFalse(self.tracker.hint(frame(150)))
        self.record(CLICK, frame(150))
        self.assertFalse(self.tracker.hint(frame(150)))
        self.record(CLICK, frame(150))
        self.assertEqual(self.tracker.hint(frame(150)), "提醒：你已连续点击同一位置 2 次。")

    def test_continuous_scroll_then_boundary(self):
        for value in (0, 70, 140, 210):
            self.assertFalse(self.tracker.hint(frame(value)))
            self.record(UP, frame(value))
        self.assertFalse(self.tracker.hint(frame(210)))
        self.record(UP, frame(210))
        self.assertIn("边界", self.tracker.hint(frame(210)))
        self.assertFalse(self.tracker.hint(frame(0)))
        self.record(DOWN, frame(210))
        self.assertFalse(self.tracker.hint(frame(210)))
        self.record(DOWN, frame(210))
        hint = self.tracker.hint(frame(210))
        self.assertIn("换起点", hint)
        self.record(DOWN, frame(210))
        self.assertEqual(self.tracker.hint(frame(210)), hint)
        self.record(dict(DOWN, coordinate=[500, 440]), frame(210))
        self.assertFalse(self.tracker.hint(frame(210)))

    def test_horizontal_changes_and_vertical_bounce(self):
        self.record(LEFT, frame())
        self.record(LEFT, frame())
        self.assertIn("横滑", self.tracker.hint(frame()))
        self.assertFalse(self.tracker.hint(frame(box=(32, 63, 124, 88))))
        labels = '\n'.join(f'V{i} "row{i}" box=[150,{i*100},310,{i*100+30}]' for i in range(2, 8))
        static = frame(text=labels)
        bounce = frame(box=(0, 70, 139, 99), text=labels)
        self.record(UP, static)
        self.record(UP, bounce)
        self.assertTrue(self.tracker.hint(static))
        self.assertFalse(self.tracker.hint(frame(text=labels.replace("row", "new"))))
        self.tracker.clear()
        self.assertFalse(self.tracker.hint(static))

    def test_recovery_requires_two_similar_actions_without_progress(self):
        press = dict(CLICK, action="long_press", time=1)
        launch = dict(action="open", text="Music")
        for action, other in (
            (CLICK, dict(CLICK, coordinate=[560, 500])),
            (press, dict(press, time=2)),
            (launch, dict(launch, text="Clock")),
            (BACK, dict(BACK, button="Home")),
            (UP, dict(UP, coordinate2=[500, 400])),
            (LEFT, dict(LEFT, coordinate=[900, 250])),
        ):
            with self.subTest(action=action):
                self.tracker = RepeatFeedback(recovery=True)
                self.record(action, frame())
                self.assertEqual(self.tracker.count(frame()), 0)
                self.record(action, frame())
                self.assertEqual(self.tracker.count(frame()), 2)
                self.assertTrue(self.tracker.hint(frame()))
                self.assertEqual(self.tracker.count(frame(150)), 0)
                self.record(other, frame())
                self.assertEqual(self.tracker.count(frame()), 0)
        for action in (DONE, dict(action="interact"), dict(action="wait"), dict(action="type")):
            self.record(action, frame())
            self.record(action, frame())
            self.assertEqual(self.tracker.count(frame()), 0)

    def test_repeat_keeps_compacted_history_and_interleaved_advice(self):
        cfg = Settings(executor=ExecutorConfig(repeat_recovery=True))
        scheduler = Scheduler(cfg, None, SimpleNamespace(trace=None), None, Screen())
        self.tracker = scheduler.feedback
        self.record(CLICK, frame())
        self.record(CLICK, frame())
        row = dict(kind="step", instruction=2, step=5, action=CLICK, result=dict(state="completed"))
        history = (dict(kind="summary"), dict(kind="user"), row,
                   dict(kind="review", text="try another tab"), dict(row, step=6))
        step = Step("s", 2, 7, history)
        for _ in range(3):
            view, hint, count = scheduler._prediction_view(step, Observation(3, 6, frame()), True)
            self.assertIs(view, step)
            self.assertEqual(view.history, history)
            self.assertEqual(count, 2)
            self.assertEqual(hint, "提醒：你已连续点击同一位置 2 次。")


@unittest.skipUnless(Image, "requires Pillow")
class IntegrationTests(unittest.IsolatedAsyncioTestCase):
    async def run_recovery(self, cfg, model, device):
        async def observe(confirmed):
            return Observation(1, confirmed, frame())

        device.observe = observe
        with TemporaryDirectory() as path:
            session = Session(path)
            runtime = Runtime(cfg, session, device, model, Screen())
            try:
                async with asyncio.timeout(2):
                    await runtime.start("test")
            finally:
                await runtime.close()
            return session, session.trace.rows

    async def test_swipe_progress_on_reference_cancels_rejection(self):
        cfg = Settings(executor=ExecutorConfig(instances=1, execution="serial", prefill="off",
                                               request_interval_ms=0, repeat_recovery=True),
                       helper=HelperConfig(enabled=False))

        class Scrolling(Device):
            async def reference(self, request, confirmed):
                if confirmed == 2:
                    return Observation(2, confirmed, frame(150))
                return await self.observe(confirmed)

        device = Scrolling()
        model = Model(cfg, [UP, UP, UP, DONE])
        _, trace = await self.run_recovery(cfg, model, device)
        self.assertEqual(device.actions, [UP] * 3)
        self.assertEqual(model.requests[2].repeat_count, 2)
        self.assertFalse(any(r["event"] == "reject" for r in trace))

    async def test_second_lane_can_recover_before_first_lane_returns(self):
        cfg = Settings(executor=ExecutorConfig(instances=2, repeat_recovery=True,
                                               request_interval_ms=5),
                       helper=HelperConfig(enabled=False))

        class Race(Model):
            async def predict(self, request):
                self.requests.append(request)
                if request.step.step_id == 3 and sum(
                        r.step.step_id == 3 for r in self.requests) == 1:
                    await asyncio.Event().wait()
                return self.actions[request.step.step_id - 1], {"tokens": 123}

        model = Race(cfg, [CLICK, CLICK, UP, DONE])
        device = Device()
        session, trace = await self.run_recovery(cfg, model, device)
        self.assertEqual(device.actions, [CLICK, CLICK, UP])
        first, second = [r for r in model.requests if r.step.step_id == 3][:2]
        self.assertNotEqual(first.instance, second.instance)
        self.assertEqual((first.omitted_steps, second.omitted_steps), (0, 0))
        self.assertEqual(first.feedback, second.feedback)
        self.assertTrue(second.feedback)
        self.assertIs(first.step, second.step)
        self.assertEqual([row["action"] for row in second.step.history if row["kind"] == "step"],
                         [CLICK, CLICK])
        self.assertFalse(any(r["event"] == "reject" for r in trace))
        self.assertTrue(any(r["kind"] == "usage" and r["after"] == 3 for r in session.events))
        fourth = next(r for r in model.requests if r.step.step_id == 4)
        self.assertEqual([r["action"] for r in fourth.step.history if r["kind"] == "step"],
                         device.actions)
        self.assertTrue(any(sum(r["kind"] == "step" for r in h) == 3 for _, h in model.prefills))

    async def test_second_valid_repeat_can_come_from_another_instance(self):
        cfg = Settings(executor=ExecutorConfig(instances=2, prefill="off", repeat_recovery=True,
                                               request_interval_ms=5),
                       helper=HelperConfig(enabled=False))
        both_ready = asyncio.Barrier(2)

        class Race(Model):
            async def predict(self, request):
                if request.step.step_id == 3:
                    await both_ready.wait()
                return self.actions[request.step.step_id - 1], {"tokens": 123}

        device = Device()
        _, trace = await self.run_recovery(cfg, Race(cfg, [CLICK, CLICK, CLICK, DONE]), device)
        lanes = {r["request"]: r["lane"] for r in trace if r["event"] == "request"}
        attempts = [r for r in trace if "repeat_attempt" in r]
        self.assertEqual([r["repeat_attempt"] for r in attempts], [1, 2])
        self.assertEqual({lanes[r["request"]] for r in attempts}, {0, 1})
        self.assertTrue(attempts[1]["repeat_fallback"])
        self.assertEqual(device.actions, [CLICK] * 3)

    async def test_fallback_counts_only_admissible_repeats_and_resets_each_step(self):
        cfg = Settings(executor=ExecutorConfig(instances=1, execution="serial", prefill="off",
                                               request_interval_ms=0, repeat_recovery=True,
                                               repeat_feedback=False),
                       helper=HelperConfig(enabled=False))

        class MissingReference(Device):
            async def reference(self, request, confirmed):
                if request.request_id == 4:
                    raise TimeoutError
                return await self.observe(confirmed)

        device = MissingReference()
        model = Model(cfg, [BACK, BACK, BACK, BACK, DONE])
        session, trace = await self.run_recovery(cfg, model, device)
        self.assertEqual(device.actions, [BACK] * 4)
        self.assertEqual([r.omitted_steps for r in model.requests if r.step.step_id <= 4],
                         [0] * 7)
        for req in model.requests:
            self.assertEqual(sum(x["kind"] == "step" for x in req.step.history),
                             req.step.step_id - 1)
        self.assertFalse(any(r.feedback for r in model.requests))
        self.assertEqual([r["repeat_attempt"] for r in trace if "repeat_attempt" in r],
                         [1, 2] * 2)
        self.assertEqual([r["step"] for r in trace if r.get("repeat_fallback")], [3, 4])
        self.assertEqual([r["reason"] for r in trace if r["event"] == "reject"],
                         ["stalled_repeat", "no_reference", "stalled_repeat"])
        self.assertEqual(len(session.steps), 5)

    async def test_hint_does_not_block_or_rewrite_an_explicit_repeat(self):
        for enabled in (True, False):
            with self.subTest(enabled=enabled), TemporaryDirectory() as path:
                cfg = Settings(
                    executor=ExecutorConfig(instances=1, prefill="off", request_interval_ms=5,
                                            repeat_feedback=enabled),
                    helper=HelperConfig(enabled=False),
                )
                session = Session(path)
                device = Device()

                async def observe(confirmed):
                    return Observation(1, confirmed, frame())

                device.observe = observe
                model = Model(cfg, [CLICK, CLICK, CLICK, dict(action="answer", text="done")])
                runtime = Runtime(cfg, session, device, model, Screen())
                try:
                    async with asyncio.timeout(2):
                        await runtime.start("点击三次")
                finally:
                    await runtime.close()
                self.assertEqual(device.actions, [CLICK] * 3)
                by_step = {r.step.step_id: bool(r.feedback) for r in model.requests}
                self.assertEqual(by_step, {1: False, 2: False, 3: enabled, 4: enabled})
                if enabled:
                    hints = {r.step.step_id: r.feedback for r in model.requests}
                    self.assertEqual(hints[3], "提醒：你已连续点击同一位置 2 次。")
                    self.assertEqual(hints[4], "提醒：你已连续点击同一位置 3 次。")
                self.assertNotIn("连续点击", str(session.history()))

    async def test_continuous_does_not_infer_failure_before_receipt(self):
        cfg = Settings(
            executor=ExecutorConfig(
                execution="SF-S2", instances=1, prefill="off", request_interval_ms=5,
                repeat_recovery=True
            ),
            helper=HelperConfig(enabled=False),
        )
        with TemporaryDirectory() as path:
            session = Session(path)
            device = Device()
            second_sent = asyncio.Event()
            release = asyncio.Event()
            settled = asyncio.Event()

            async def observe(confirmed):
                return Observation(1, confirmed, frame())

            async def execute(check, current):
                if check.current.step_id == 2:
                    second_sent.set()
                    await release.wait()
                return dict(state="completed", dispatch_started=True)

            async def settle(check):
                if check.current.step_id == 2:
                    await settled.wait()

            device.observe, device.execute, device.settle = observe, execute, settle
            model = Model(cfg, [CLICK, CLICK, CLICK, DONE])
            runtime = Runtime(cfg, session, device, model, Screen())
            try:
                async with asyncio.timeout(2):
                    job = runtime.start("test")
                    await second_sent.wait()
                    while not any(r.step.step_id == 3 for r in model.requests):
                        await asyncio.sleep(.001)
                    self.assertFalse(any(r.feedback for r in model.requests))
                    self.assertFalse(any(r.repeat_count or r.omitted_steps for r in model.requests))
                    release.set()
                    while len(eligible := [r for r in model.requests
                                           if r.step.step_id == 3 and not r.before_receipt]) < 2:
                        await asyncio.sleep(.001)
                    self.assertEqual([r.repeat_count for r in eligible[:2]], [2, 2])
                    self.assertTrue(all(r.feedback for r in eligible))
                    self.assertEqual(len(session.steps), 2)
                    settled.set()
                    await job
                    attempts = [r for r in session.trace.rows if "repeat_attempt" in r]
                    self.assertEqual([r["repeat_attempt"] for r in attempts], [1, 2])
                    self.assertEqual([r["request"] for r in attempts],
                                     [r.request_id for r in eligible[:2]])
            finally:
                release.set()
                await runtime.close()
