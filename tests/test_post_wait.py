"""Admission after a wait, cycle diagnostics and request-local feedback."""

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
    from specuframe.validation.cycles import CycleTracker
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


@unittest.skipUnless(Image, "requires Pillow")
class CycleTests(unittest.TestCase):
    def test_hint_only_on_return_even_after_history_rolls_over(self):
        home, away = solid(1, 0), solid(2, 255)
        for exit_action in (BACK, dict(action="system_button", button="Back")):
            tracker = CycleTracker()
            for n in range(1, 25):
                a, frame = (MORE, home) if n % 2 else (exit_action, away)
                tracker.record(candidate(n, a, frame, frame))
                expected = (f"提醒：同一组操作已完成 {n // 2} 轮。若已满足用户要求，可用 answer 汇报结果。"
                            if n >= 4 and not n % 2 else "")
                self.assertEqual(tracker.hint(home.data), expected)
                self.assertFalse(tracker.hint(away.data))
                # A retry on the entrance frame must report the same number of rounds.
                self.assertEqual(tracker.hint(home.data), expected)
            self.assertFalse(tracker.hint(obs(3, 2, loaded=True).data))
            self.assertFalse(tracker.hint(Frame()))
            tracker.clear()
            self.assertFalse(tracker.hint(home.data))

    def test_different_pages_and_other_repetitions_get_no_round_trip_hint(self):
        swipe = dict(action="swipe", coordinate=[500, 800], coordinate2=[500, 200])
        back = dict(action="system_button", button="Back")
        for actions, shades in [
            ([MORE, BACK] * 2, [0, 0, 0, 0]),
            ([MORE, BACK] * 2, [0, 100, 150, 255]),
            ([MORE] * 4, [0, 255] * 2),
            ([back] * 4, [0, 255] * 2),
            ([swipe, BACK] * 2, [0, 255] * 2),
            ([MORE, WAIT, BACK] * 2, [0, 255, 255] * 2),
        ]:
            tracker = CycleTracker()
            for n, (action, shade) in enumerate(zip(actions, shades), 1):
                frame = solid(n, shade)
                tracker.record(candidate(n, action, frame, frame))
            self.assertFalse(tracker.hint(solid(10, shades[2]).data))

    def test_unreadable_frame_skips_diagnostics(self):
        tracker = CycleTracker()
        broken = Observation(1, 1, Frame(image=b"truncated", size=(140, 304)))
        for n, action in enumerate([MORE, BACK] * 2, 1):
            self.assertIsNone(tracker.record(candidate(n, action, broken, broken)))
        self.assertFalse(tracker.hint(broken.data))

    def test_all_periods_count_full_repetitions_and_clear(self):
        screen = obs(1, 3)
        for k in range(2, 7):
            tracker = CycleTracker()
            group = [dict(BACK, coordinate=[100*i, 80]) for i in range(k)]
            if k == 3:
                group[1] = WAIT
            logs = [tracker.record(candidate(n, a, screen, screen))
                    for n, a in enumerate(group * 4, 1)]
            matches = [e for e in logs if e]
            self.assertEqual([e["period"] for e in matches], [k] * 3)
            self.assertEqual([e["repetitions"] for e in matches], [2, 3, 4])
            self.assertEqual(matches[-1]["first_step"], 1)
            self.assertNotIn("secret", str(matches))
            trace = Trace()
            for event in matches:
                trace("action_cycle", **event)
            self.assertEqual(trace.report()["action_cycles"],
                             dict(detections=3, periods={k: 3}, max_repetitions=4))
            tracker.clear()
            self.assertIsNone(tracker.record(candidate(1, group[0], screen, screen)))

    def test_progress_and_single_action_repetitions_do_not_count(self):
        tracker = CycleTracker()
        for n, action in enumerate([MORE, BACK] * 2, 1):
            screen = obs(n, 4, loaded=n > 2)
            self.assertIsNone(tracker.record(candidate(n, action, screen, screen)))
        tracker.clear()
        for n in range(1, 15):
            self.assertIsNone(tracker.record(candidate(n, BACK, screen, screen)))


@unittest.skipUnless(Image, "requires Pillow")
class CycleSchedulerTests(unittest.IsolatedAsyncioTestCase):
    async def test_receipt_during_observation_enables_cycle_hint_before_settle(self):
        cfg = Settings(executor=ExecutorConfig(execution="SF-S2", instances=1, prefill="off"))
        home, away = solid(1, 0), solid(2, 255)
        receipt = asyncio.get_running_loop().create_future()
        settled = asyncio.Event()
        ctx = SimpleNamespace(trace=Trace(), active={0}, prefills={}, sync=False)
        device, model = Device(), Model(cfg, [])

        async def observe(confirmed):
            receipt.set_result(dict(state="completed"))
            return home

        async def reference(request, confirmed):
            return home

        async def predict(req):
            model.requests.append(req)
            settled.set()
            return MORE, {}

        device.observe, device.reference, model.predict = observe, reference, predict
        sch = Scheduler(cfg, model, ctx, device, Screen())
        self.addAsyncCleanup(sch.cancel_workers)
        for n, (action, frame) in enumerate([(MORE, home), (BACK, away)] * 2, 1):
            sch.cycles.record(candidate(n, action, frame, frame))
        async with asyncio.timeout(1):
            check, _ = await sch.decide(Step("s", 1, 5, ()), None, settled.wait(), receipt=receipt)
        self.assertFalse(check.request.before_receipt)
        self.assertIn("同一组操作已完成 2 轮", model.requests[0].feedback)

    async def test_hint_is_optional_and_does_not_block_a_repeat_or_edit_history(self):
        home, away = solid(1, 0), solid(2, 255)
        for mode, enabled, recovery in product(("SF-S1", "SF-S2"), (True, False), (True, False)):
            cfg = Settings(executor=ExecutorConfig(execution=mode, repeat_feedback=enabled,
                                                   repeat_recovery=recovery))
            trace = Trace()
            ctx = SimpleNamespace(trace=trace, active={0}, prefills={}, sync=False)
            device, model = Device(), Model(cfg, [MORE, BACK] * 3)

            async def reference(req, confirmed):
                return home

            device.reference = reference
            sch = Scheduler(cfg, model, ctx, device, Screen())
            for n, (a, frame) in enumerate([(MORE, home), (BACK, away)] * 2, 1):
                sch.cycles.record(candidate(n, a, frame, frame))
            step = Step("s", 1, 5, ({"kind": "step", "step": 4},))
            try:
                async with asyncio.timeout(2):
                    check, _ = await sch.decide(step, home)
            finally:
                await sch.cancel_workers()
            self.assertEqual(check.action, MORE)
            req = model.requests[0]
            expected = "提醒：同一组操作已完成 2 轮。若已满足用户要求，可用 answer 汇报结果。"
            self.assertEqual(req.feedback, expected if enabled else "")
            self.assertIs(req.step, step)
            self.assertEqual((req.repeat_count, req.omitted_steps), (0, 0))
            event = next(r for r in trace.rows if r["event"] == "request")
            self.assertEqual(event["cycle_feedback"], req.feedback or None)
            self.assertIsNone(event["repeat_feedback"])
            sch.reset_previous()
            self.assertFalse(sch.cycles.hint(home.data))
