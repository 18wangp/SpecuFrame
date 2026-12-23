"""Admission after a wait."""

import asyncio
from dataclasses import replace
from itertools import product
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from specuframe.candidates import Check, Observation, Request, Step
from specuframe.config import Settings, DeviceConfig, ExecutorConfig
from specuframe.executor.scheduler import Scheduler
from specuframe.observation.frame import Frame
from specuframe.replay import Device, Model
from specuframe.telemetry import Trace

try:
    from PIL import Image
except ModuleNotFoundError:
    Image = None
else:
    from specuframe.observation.video_click import encode_luma
    from specuframe.validation.click_layout import assess_load
    from specuframe.validation.screen import Screen


BACK = dict(action="click", coordinate=[70, 80])
MORE = dict(action="click", coordinate=[900, 550])
WAIT = dict(action="wait", time=0.8)


def obs(i, count, *, loaded=False, status="completed"):
    im = Image.new("L", (140, 304))
    if loaded:
        im.paste(200, (0, 100, 140, 180))
    words = [f'V{n} "secret{n}" box=[200,400,300,440]' for n in range(count)]
    words.extend(['V90 "noise" box=[5,0,10,12]', 'V91 "!" box=[0,100,20,140]',
                  'V92 "A." box=[0,200,20,240]'])
    return Observation(i, 1, Frame(size=im.size, tree=dict(source="ocr", text="\n".join(words)),
                                   metrics=dict(click_luma=encode_luma(im), ocr_status=status)))


def candidate(n, action, before, after):
    step = Step("s", 1, n, ())
    return Check(Request(n, 0, step, before), action, step, after, WAIT)


def solid(i, shade):
    image = Image.new("L", (140, 304), shade)
    return Observation(i, 4, Frame(size=image.size, metrics=dict(click_luma=encode_luma(image))))


@unittest.skipUnless(Image, "requires Pillow")
class LoadTests(unittest.IsolatedAsyncioTestCase):
    def test_thresholds_and_missing_ocr(self):
        self.assertIs(DeviceConfig().check_load_after_wait, True)
        with self.assertRaisesRegex(ValueError, "check_load_after_wait"):
            DeviceConfig(check_load_after_wait="false")
        for a, b, expected in [(4, 11, False), (4, 12, True), (10, 19, False), (10, 20, True)]:
            hit = assess_load(candidate(2, BACK, obs(1, a), obs(2, b, loaded=True)))
            self.assertEqual((hit["input_count"], hit["reference_count"]), (a, b))
            self.assertIs(hit["expanded"], expected)
        check = candidate(2, BACK, obs(1, 4), obs(2, 16))
        self.assertFalse(assess_load(check)["expanded"])
        for pct, expected in [(11.999, False), (12, True)]:
            with patch("specuframe.validation.click_layout.compare_page",
                       return_value=dict(body_change_pct=pct)):
                self.assertIs(assess_load(check)["expanded"], expected)
        self.assertIsNone(assess_load(replace(check, latest=obs(2, 16, status="pending"))))

    async def test_reject_old_parallel_taps_once_then_take_new_frame(self):
        for mode in ("SF-S1", "SF-S2"):
            with self.subTest(mode=mode):
                cfg = Settings(executor=ExecutorConfig(execution=mode, request_interval_ms=0))
                trace = Trace()
                ctx = SimpleNamespace(trace=trace, active={0, 1}, prefills={}, sync=False)
                device, model = Device(), Model(cfg, [])
                old, new = obs(1, 4), obs(2, 16, loaded=True)
                paired = asyncio.Event()
                released = asyncio.Event()

                async def predict(req):
                    if req.request_id == 1:
                        await paired.wait()
                    elif req.request_id == 2:
                        paired.set()
                        await released.wait()
                    else:
                        await asyncio.sleep(.01)
                    return (BACK if req.request_id <= 2 else MORE), {}

                async def observe(confirmed):
                    return new if released.is_set() else old

                async def reference(req, confirmed):
                    released.set()
                    return new

                model.predict = predict
                device.observe, device.reference = observe, reference
                sch = Scheduler(cfg, model, ctx, device, Screen())
                sch.previous = WAIT
                try:
                    async with asyncio.timeout(2):
                        check, _ = await sch.decide(Step("s", 1, 2, ()), None)
                finally:
                    await sch.cancel_workers()
                self.assertEqual(check.action, MORE)
                self.assertIs(check.request.observation, new)
                self.assertEqual(trace.report()["rejects"],
                                 {"loaded_after_wait": 1, "stale_after_wait": 1})
                self.assertEqual(trace.report()["load_after_wait"]["triggered"], 1)
                self.assertNotIn("secret", str(trace.rows))

    async def test_guard_scope_and_retry_limit(self):
        cases = [(True, WAIT, "loaded_after_wait"), (True, MORE, None), (False, WAIT, None)]
        for action, (enabled, previous, expected) in product(
                (BACK, dict(BACK, action="long_press")), cases):
            cfg = Settings(device=DeviceConfig(check_load_after_wait=enabled, dynamic_click=False))
            device = Device()
            async def reference(req, confirmed):
                return obs(2, 16, loaded=True)

            device.reference = reference
            sch = Scheduler(cfg, Model(cfg, []), SimpleNamespace(trace=Trace()), device, Screen())
            sch.previous = previous
            step = Step("s", 1, 2, ())
            for i in (1, 2):
                sch.seq = i
                req = Request(i, 0, step, obs(1, 4))
                _, reason = await sch._validate(step, req, action, step, None)
                self.assertEqual(reason, expected if i == 1 else None)
