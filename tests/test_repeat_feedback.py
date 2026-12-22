"""Feedback follows observed progress, independent of the number of model attempts."""

import asyncio
from tempfile import TemporaryDirectory
import unittest

from specuframe.candidates import Check, Observation, Request, Step
from specuframe.config import ExecutorConfig, HelperConfig, Settings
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

    def test_only_accepted_clicks_escalate_the_current_hint(self):
        self.record(CLICK, frame())
        for level in (
            "没有明显变化，请勿再次",
            "3 次没有明显变化，请停止",
            "4 次没有明显变化，必须停止",
            "5 次没有明显变化，本步禁止再次",
            "6 次没有明显变化，本步禁止再次",
        ):
            self.record(CLICK, frame())
            expected = (f"刚才连续点击 [500, 500] {level}点击该位置。"
                        "换其他控件或操作，若已选中则继续下一步。任务要求重复时除外。")
            for _ in range(3):
                self.assertEqual(self.tracker.hint(frame()), expected)

    def test_visible_progress_starts_a_new_click_streak(self):
        for _ in range(4):
            self.record(CLICK, frame())
        self.assertFalse(self.tracker.hint(frame(150)))
        self.record(CLICK, frame(150))
        self.assertFalse(self.tracker.hint(frame(150)))
        self.record(CLICK, frame(150))
        self.assertIn("请勿再次", self.tracker.hint(frame(150)))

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


@unittest.skipUnless(Image, "requires Pillow")
class IntegrationTests(unittest.IsolatedAsyncioTestCase):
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
                    self.assertIn("请勿再次", hints[3])
                    self.assertIn("3 次没有明显变化，请停止", hints[4])
                    self.assertNotIn(hints[3], hints[4])
                self.assertNotIn("连续点击", str(session.history()))

    async def test_continuous_does_not_infer_failure_before_receipt(self):
        cfg = Settings(
            executor=ExecutorConfig(
                execution="SF-S2", instances=1, prefill="off", request_interval_ms=5
            ),
            helper=HelperConfig(enabled=False),
        )
        with TemporaryDirectory() as path:
            session = Session(path)
            device = Device()
            second_sent = asyncio.Event()
            release = asyncio.Event()

            async def observe(confirmed):
                return Observation(1, confirmed, frame())

            async def execute(check, current):
                if check.current.step_id == 2:
                    second_sent.set()
                    await release.wait()
                return dict(state="completed", dispatch_started=True)

            device.observe, device.execute = observe, execute
            model = Model(cfg, [CLICK, CLICK, dict(action="answer", text="done")])
            runtime = Runtime(cfg, session, device, model, Screen())
            try:
                async with asyncio.timeout(2):
                    job = runtime.start("test")
                    await second_sent.wait()
                    while not any(r.step.step_id == 3 for r in model.requests):
                        await asyncio.sleep(.001)
                    self.assertFalse(any(r.feedback for r in model.requests))
                    release.set()
                    await job
            finally:
                release.set()
                await runtime.close()
