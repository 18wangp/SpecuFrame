"""OCR layout observations must never veto a click or expose screen text."""

import asyncio
from dataclasses import replace
import json
from tempfile import TemporaryDirectory
import unittest

from specuframe.candidates import Check, Observation, Request, Step
from specuframe.config import DeviceConfig, ExecutorConfig, HelperConfig, Settings
from specuframe.observation.frame import Frame
from specuframe.replay import Device, Model
from specuframe.runtime import Runtime
from specuframe.session import Session

try:
    from PIL import Image
except ModuleNotFoundError:
    Image = None
else:
    from specuframe.observation.video_click import encode_luma
    from specuframe.validation.screen import Screen


TAP = dict(action="click", coordinate=[500, 500])


def obs(n, retained=10, *, changed=False, count=10, text="", source="ocr"):
    image = Image.new("L", (140, 304))
    if changed:
        image.paste(200, (0, 20, 140, 90))
    lines = [f'V{i} "secret{i}" box=[50,{100+i*40},150,{120+i*40}]'
             for i in range(min(count, retained))]
    tree = dict(source=source, available=False, text="\n".join(lines + [text]))
    return Observation(n, 0, Frame(tree=tree, size=image.size,
                                   metrics=dict(click_luma=encode_luma(image), ocr_status="completed")))


@unittest.skipUnless(Image, "requires Pillow")
class LayoutTests(unittest.TestCase):
    def test_rule_boundaries(self):
        step = Step("s", 1, 1, ())
        word = 'V15 "secret target" box=[400,460,600,540]'
        for before, after, reason, verdict in (
            (obs(1), obs(2, 1, changed=True), "layout_changed", True),
            (obs(1), obs(2, 2, changed=True), "layout_stable", False),
            (obs(1), obs(2, 1), "stable_body", False),
            (obs(1, text=word), obs(2, 1, changed=True, text=word), "same_text", False),
            (obs(1, count=7), obs(2, 1, changed=True), "sparse_input", None),
            (obs(1), obs(2, 0, changed=True, text="V1 \"!\" box=[2,80,25,90]"), "empty_reference", None),
            (obs(1), obs(2, 0, changed=True), "ocr_unavailable", None),
            (obs(1), obs(2, 1, source="image_only", changed=True), "ocr_unavailable", None),
        ):
            with self.subTest(reason=reason):
                check = Check(Request(1, 0, step, before), TAP, step, after, TAP)
                log = {}
                self.assertTrue(Screen().validate(check, diagnostics=log))
                self.assertEqual(log["ocr_layout"]["reason"], reason)
                self.assertIs(log["ocr_layout"]["would_reject"], verdict)
                self.assertNotIn("secret", json.dumps(log))

    def test_excludes_other_candidates(self):
        step = Step("s", 1, 1, ())
        check = Check(Request(1, 0, step, obs(1)), TAP, step, obs(2, 1, changed=True), TAP)
        for other in (replace(check, previous_action=None),
                      replace(check, previous_action=dict(TAP, coordinate=[800, 700])),
                      replace(check, current=replace(step, step_id=2))):
            log = {}
            self.assertEqual(Screen().validate(other, diagnostics=log), Screen().validate(other))
            self.assertFalse(log)

    def test_nearby_press_and_click_share_layout_audit(self):
        step = Step("s", 1, 1, ())
        press = dict(TAP, action="long_press")
        for current, previous in ((press, TAP), (TAP, press), (press, press)):
            check = Check(Request(1, 0, step, obs(1)), current, step,
                          obs(2, 1, changed=True), previous)
            log = {}
            self.assertTrue(Screen().validate(check, diagnostics=log))
            self.assertTrue(log["ocr_layout"]["would_reject"])


@unittest.skipUnless(Image, "requires Pillow")
class LayoutTraceTests(unittest.IsolatedAsyncioTestCase):
    async def test_shadow_result_is_logged_only_on_the_repeat(self):
        for mode in ("SF-S1", "SF-S2"):
            for enabled in (True, False):
                with self.subTest(mode=mode, dynamic=enabled), TemporaryDirectory() as path:
                    cfg = Settings(
                        executor=ExecutorConfig(execution=mode, instances=1, prefill="off",
                                                request_interval_ms=10),
                        helper=HelperConfig(enabled=False),
                        device=DeviceConfig(dynamic_click=enabled),
                    )
                    device, session = Device(), Session(path)
                    model = Model(cfg, [TAP, TAP, dict(action="answer", text="done")])

                    async def observe(confirmed):
                        return replace(obs(2*confirmed+1), confirmed_step=confirmed)

                    async def reference(req, confirmed):
                        return replace(obs(2*confirmed+2, 1, changed=confirmed == 1),
                                       confirmed_step=confirmed)

                    device.observe, device.reference = observe, reference
                    rt = Runtime(cfg, session, device, model, Screen())
                    try:
                        async with asyncio.timeout(2):
                            await rt.start("test")
                    finally:
                        await rt.close()
                    self.assertEqual(device.actions, [TAP, TAP])
                    rows = [json.loads(line) for line in session.trace.path.read_text().splitlines()]
                    logs = [r for r in rows if "ocr_layout" in r]
                    self.assertEqual([(r["event"], r["step"]) for r in logs], [("validate", 2)])
                    record = logs[0]["ocr_layout"]
                    self.assertTrue(record["would_reject"])
                    self.assertEqual((record["input_frame"], record["reference_frame"]), (3, 4))
                    self.assertEqual(record["retained_pct"], 10)
                    stats = session.trace.report()["ocr_layout"]
                    self.assertEqual((stats["checked"], stats["would_reject"]), (1, 1))
                    self.assertEqual(stats["duration_ms"]["n"], 1)
