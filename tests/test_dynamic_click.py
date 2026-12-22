"""Dynamic click admission is local to a step and never waits for a new frame."""

import asyncio
from dataclasses import replace
from tempfile import TemporaryDirectory
import unittest

from specuframe.candidates import Check, Observation, Request, Step
from specuframe.config import DeviceConfig, ExecutorConfig, HelperConfig, Settings
from specuframe.observation.frame import Frame
from specuframe.replay import Device, Model
from specuframe.runtime import Runtime
from specuframe.session import Session

try:
    import numpy
    from PIL import Image
except ModuleNotFoundError:
    Image = None
else:
    from specuframe.observation.video_click import encode_luma
    from specuframe.validation.screen import Screen


TAP = dict(action="click", coordinate=[500, 200])


def obs(n, *, text="", background=0, **metrics):
    im = Image.new("L", (140, 304), background)
    im.paste(40 * n, (50, 30, 90, 90))
    data = dict(click_luma=encode_luma(im), frame_pts_us=n*100_000, ocr_status="completed")
    data.update(metrics)
    return Observation(n, 0, Frame(tree=dict(text=text), size=im.size, metrics=data))


@unittest.skipUnless(Image, "requires live image dependencies")
class DynamicClickTests(unittest.TestCase):
    def setUp(self):
        self.screen = Screen()
        self.step = Step("s", 1, 1, ())
        self.first = Request(1, 0, self.step, obs(1))
        self.second = Request(2, 1, self.step, obs(2))
        self.check = Check(self.first, TAP, self.step, obs(3), None)

    def test_intermediate_frame_can_rescue_first_proposal(self):
        window = self.screen.click_window()
        window.observe(self.first)
        window.observe(self.second)
        self.assertFalse(self.screen.validate(self.check))
        self.assertTrue(self.screen.validate(self.check, clicks=window))
        self.assertEqual(window.rule, "dynamic_intermediate")

    def test_retry_uses_previous_rejected_input(self):
        window = self.screen.click_window()
        window.observe(self.first)
        self.assertFalse(self.screen.validate(replace(self.check, latest=obs(2)), clicks=window))
        window.observe(self.second)
        self.assertTrue(self.screen.validate(replace(self.check, request=self.second), clicks=window))
        self.assertEqual(window.rule, "dynamic_retry")

    def test_rejects_unreliable_evidence(self):
        for updates, mid in (
            (dict(action=dict(TAP, action="long_press")), self.second),
            (dict(previous_action=TAP), self.second),
            (dict(current=replace(self.step, step_id=2)), self.second),
            (dict(latest=obs(3, background=200)), self.second),
            (dict(latest=obs(3, text='V1 "OK" box=[450,180,550,220]')), self.second),
            (dict(latest=obs(3, video_fallback=True)), self.second),
            (dict(latest=obs(3, ocr_status="pending")), self.second),
            (dict(latest=obs(3, frame_pts_us=800_000)), self.second),
            ({}, replace(self.second, step=replace(self.step))),
            ({}, replace(self.second, observation=obs(2, frame_pts_us=100_000))),
            ({}, replace(self.second, observation=obs(2, frame_pts_us=300_000))),
            ({}, replace(self.second, observation=obs(2, text='V1 "GO" box=[450,190,520,220]'))),
        ):
            with self.subTest(check=updates, middle=mid):
                window = self.screen.click_window()
                window.observe(self.first)
                window.observe(mid)
                self.assertFalse(self.screen.validate(replace(self.check, **updates), clicks=window))

    def test_only_observations_after_settling_can_support_motion(self):
        window = self.screen.click_window()
        window.observe(self.second)
        self.assertFalse(self.screen.validate(self.check, clicks=window))


@unittest.skipUnless(Image, "requires live image dependencies")
class SchedulingTests(unittest.IsolatedAsyncioTestCase):
    async def test_two_workers_one_click_and_no_extra_reference(self):
        for mode in ("SF-S1", "SF-S2"):
            for enabled in (True, False):
                with self.subTest(mode=mode, enabled=enabled), TemporaryDirectory() as path:
                    cfg = Settings(
                        executor=ExecutorConfig(execution=mode, prefill="off", request_interval_ms=1),
                        device=DeviceConfig(dynamic_click=enabled),
                        helper=HelperConfig(enabled=False),
                    )
                    session, device = Session(path), Device()
                    model = Model(cfg, [])
                    second = asyncio.Event()
                    frames = iter([1, 2])
                    refs = []

                    async def observe(confirmed):
                        return replace(obs(next(frames, 3)), confirmed_step=confirmed)

                    async def reference(req, confirmed):
                        refs.append(req.request_id)
                        return replace(obs(3), confirmed_step=confirmed)

                    async def predict(req):
                        if req.request_id == 1:
                            await second.wait()
                            return TAP, {}
                        if req.request_id == 2:
                            second.set()
                            await asyncio.Future()
                        return dict(action="answer", text="done"), {}

                    device.observe, device.reference, model.predict = observe, reference, predict
                    rt = Runtime(cfg, session, device, model, Screen())
                    try:
                        async with asyncio.timeout(2):
                            await rt.start("test")
                    finally:
                        await rt.close()
                    self.assertEqual(device.actions, [TAP] if enabled else [])
                    row = next(r for r in session.trace.rows if r["event"] == "validate")
                    self.assertEqual(row["click_rule"], "dynamic_intermediate" if enabled else None)
                    self.assertEqual(refs.count(1), 1)
