"""Dynamic click admission is local to a step and never waits for a new frame."""

import asyncio
from dataclasses import replace
from itertools import product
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
PRESS = dict(TAP, action="long_press")


def obs(n, *, text="", background=0, **metrics):
    im = Image.new("L", (140, 304), background)
    im.paste(40 * n, (50, 30, 90, 90))
    data = dict(click_luma=encode_luma(im), frame_pts_us=n*100_000, ocr_status="completed")
    data.update(metrics)
    return Observation(n, 0, Frame(tree=dict(text=text), size=im.size, metrics=data))


def moving(n, box=(30, 21, 110, 101), **kwargs):
    im = Image.new("L", (140, 304))
    im.paste(30 * n, box)
    return obs(n, click_luma=encode_luma(im), **kwargs)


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
        for action in (TAP, PRESS):
            check = replace(self.check, action=action)
            self.assertFalse(self.screen.validate(check))
            self.assertTrue(self.screen.validate(check, clicks=window))
            self.assertEqual(window.rule, "dynamic_intermediate")

    def test_retry_uses_previous_rejected_input(self):
        window = self.screen.click_window()
        window.observe(self.first)
        self.assertFalse(self.screen.validate(replace(self.check, latest=obs(2)), clicks=window))
        window.observe(self.second)
        self.assertTrue(self.screen.validate(replace(self.check, request=self.second), clicks=window))
        self.assertEqual(window.rule, "dynamic_retry")

    def test_previous_position_does_not_block_local_motion(self):
        for action, previous in product((TAP, PRESS), repeat=2):
            window = self.screen.click_window()
            window.observe(self.first)
            window.observe(self.second)
            check = replace(self.check, action=action, previous_action=previous)
            log = {}
            self.assertTrue(self.screen.validate(check, clicks=window, diagnostics=log))
            self.assertEqual(window.rule, "dynamic_intermediate")
            self.assertIn("ocr_layout", log)

    def test_rejects_unreliable_evidence(self):
        for updates, mid in (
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

    def test_tiny_indicator_but_not_disappearance_next_to_a_moving_thumbnail(self):
        for disappears in (True, False):
            frames = []
            for n in (1, 2, 3):
                im = Image.new("L", (140, 304))
                # 12 changing pixels at the tap, all inside the same grid cell.
                im.paste((150 if n < 3 else 0) if disappears else 40*n, (71, 62, 74, 66))
                if disappears:
                    im.paste(40*n, (84, 61, 90, 68))
                frames.append(obs(n, click_luma=encode_luma(im)))
            window = self.screen.click_window()
            first = replace(self.first, observation=frames[0])
            window.observe(first)
            window.observe(replace(self.second, observation=frames[1]))
            check = replace(self.check, request=first, latest=frames[2])
            self.assertEqual(self.screen.validate(check, clicks=window), not disappears)

    def retry(self, window, n, ref, *, action=TAP, previous=None, **kwargs):
        req = Request(n, 0, self.step, moving(n, **kwargs))
        window.observe(req)
        return self.screen.validate(Check(req, action, self.step, ref, previous), clicks=window)

    def test_fresh_second_click_still_needs_a_third_proposal(self):
        for enabled in (False, True):
            window = self.screen.click_window(click_retry=enabled)
            self.assertFalse(self.retry(window, 1, moving(2)))
            self.assertFalse(self.retry(window, 3, moving(4)))
            self.assertEqual(self.retry(window, 5, moving(6)), enabled)
            self.assertEqual(window.rule, "third_click_retry" if enabled else "changed")

    def test_third_proposal_may_predate_the_first_rejected_reference(self):
        for action, previous in product((TAP, PRESS), (None, TAP, PRESS)):
            window = self.screen.click_window(click_retry=True)
            for n in (1, 2, 3):
                accepted = self.retry(window, n, moving(n + 3), action=action, previous=previous)
                self.assertEqual(accepted, n == 3)
            self.assertEqual(window.rule, "third_click_retry")

    def test_same_label_near_previous_action_needs_three_matching_proposals(self):
        word = 'V1 "2023" box=[450,180,550,220]'
        for action, enabled in product((TAP, PRESS), (False, True)):
            window = self.screen.click_window(click_retry=enabled)
            for n in (1, 2, 3):
                accepted = self.retry(window, n, moving(n + 3, text=word),
                                      action=action, previous=action, text=word)
                self.assertEqual(accepted, enabled and n == 3)
                self.assertEqual(window.rule, "third_click_retry" if accepted else "repeat_changed")

    def test_changed_disappearing_and_replaced_text_break_the_retry_run(self):
        word = 'V1 "2023" box=[450,180,550,220]'
        other = word.replace("2023", "2022")
        for before, after in ((word, ""), ("", word), (word, other), (other, other), ("", "")):
            window = self.screen.click_window(click_retry=True)
            for n in (1, 2):
                self.assertFalse(self.retry(window, n, moving(n+3, text=word),
                                            previous=TAP, text=word))
            self.assertFalse(self.retry(window, 3, moving(6, text=after),
                                        previous=TAP, text=before))

    def test_click_retry_respects_other_checks_and_resets_on_target_change(self):
        for ref, kwargs in (
            (moving(4), dict(action=dict(TAP, coordinate=[530, 200]))),
            (moving(4, text='V1 "OK" box=[450,180,550,220]'), {}),
            (moving(4), dict(ocr_status="pending")),
            (moving(4), dict(video_fallback=True)),
            (moving(4, (0, 0, 140, 304)), {}),
        ):
            with self.subTest(kwargs=kwargs):
                window = self.screen.click_window(click_retry=True)
                self.assertFalse(self.retry(window, 1, moving(2)))
                self.assertFalse(self.retry(window, 3, ref, **kwargs))
                self.assertFalse(self.retry(window, 5, moving(6)))

    def test_click_retry_cannot_drift_away_from_initial_target(self):
        window = self.screen.click_window(click_retry=True)
        self.assertFalse(self.retry(window, 1, moving(3)))
        self.assertFalse(self.retry(window, 2, moving(4), action=dict(TAP, coordinate=[515, 200])))
        self.assertFalse(self.retry(window, 4, moving(5), action=dict(TAP, coordinate=[530, 200])))

    def test_press_retry_requires_same_tool_and_duration(self):
        for middle, accepted in ((TAP, False), (dict(PRESS, time=1.2), False),
                                 (dict(PRESS, time=0.8), True)):
            window = self.screen.click_window(click_retry=True)
            self.assertFalse(self.retry(window, 1, moving(3), action=PRESS))
            self.assertFalse(self.retry(window, 2, moving(4), action=middle))
            self.assertEqual(self.retry(window, 3, moving(5), action=PRESS), accepted)


@unittest.skipUnless(Image, "requires live image dependencies")
class SchedulingTests(unittest.IsolatedAsyncioTestCase):
    async def test_third_click_counts_both_workers_and_resets_after_another_tool(self):
        for mode, action in product(("SF-S1", "SF-S2"), (TAP, PRESS)):
            with self.subTest(mode=mode, action=action), TemporaryDirectory() as path:
                cfg = Settings(
                    executor=ExecutorConfig(execution=mode, instances=2, prefill="off",
                                            request_interval_ms=1),
                    helper=HelperConfig(enabled=False),
                )
                session, device, model = Session(path), Device(), Model(cfg, [])
                frames = iter([1, 2, 3, 4, 5])

                async def observe(confirmed):
                    return replace(moving(next(frames, 7)), confirmed_step=confirmed)

                async def reference(req, confirmed):
                    n = req.observation.frame_id + 1
                    if req.request_id == 2:
                        return moving(n, (0, 0, 140, 304))
                    if req.request_id == 3:
                        return moving(6)  # Request 5 already started on frame 5.
                    return replace(moving(n), confirmed_step=confirmed)

                async def predict(req):
                    if req.request_id == 2:
                        return dict(action="wait", time=0), {}
                    if req.request_id > 5:
                        return dict(action="answer", text="done"), {}
                    return action, {}

                device.observe, device.reference, model.predict = observe, reference, predict
                rt = Runtime(cfg, session, device, model, Screen())
                try:
                    async with asyncio.timeout(2):
                        await rt.start("test")
                finally:
                    await rt.close()
                self.assertEqual(device.actions, [action])
                rules = [r["click_rule"] for r in session.trace.rows
                         if r["event"] == "validate" and r["kind"] == action["action"]]
                self.assertEqual(rules, ["changed", "changed", "changed", "third_click_retry"])
                lanes = [r["lane"] for r in session.trace.rows
                         if r["event"] == "request" and 3 <= r["request"] <= 5]
                self.assertEqual(len(set(lanes)), 2)

    async def test_repeated_ocr_rejections_survive_scheduler_cleanup(self):
        word = 'V1 "2023" box=[450,180,550,220]'
        for mode in ("SF-S1", "SF-S2"):
            with self.subTest(mode=mode), TemporaryDirectory() as path:
                cfg = Settings(executor=ExecutorConfig(execution=mode, instances=1,
                               prefill="off", request_interval_ms=0),
                               helper=HelperConfig(enabled=False))
                session, device, model = Session(path), Device(), Model(cfg, [])
                frames = iter(range(1, 8))

                async def observe(confirmed):
                    return replace(moving(next(frames), text=word), confirmed_step=confirmed)

                async def reference(req, confirmed):
                    n = req.observation.frame_id
                    return replace(moving(n + (confirmed == 1), text=word),
                                   confirmed_step=confirmed)

                async def predict(req):
                    if req.step.step_id <= 2 and req.request_id <= 5:
                        return TAP, {}
                    return dict(action="answer", text="done"), {}

                device.observe, device.reference, model.predict = observe, reference, predict
                rt = Runtime(cfg, session, device, model, Screen())
                try:
                    async with asyncio.timeout(2):
                        await rt.start("test")
                finally:
                    await rt.close()
                rules = [r["click_rule"] for r in session.trace.rows
                         if r["event"] == "validate" and r["step"] == 2]
                # SF-S2 may issue one speculative request before the receipt.
                self.assertIn(len(rules), (3, 4) if mode == "SF-S2" else (3,))
                self.assertEqual(rules, ["repeat_changed"] * (len(rules) - 1) + ["third_click_retry"])
                self.assertEqual(device.actions, [TAP, TAP])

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
