"""Admission against moving frames, including concurrent and streamed proposals."""

import asyncio
from dataclasses import replace
from tempfile import TemporaryDirectory
import unittest

from specuframe.candidates import Check, LatePolicy, Observation, Request, Step, reject_reason
from specuframe.config import ExecutorConfig, HelperConfig, Settings
from specuframe.observation.frame import Frame
from specuframe.replay import Device, Helper, Model
from specuframe.runtime import Runtime
from specuframe.session import Session
from specuframe.validation.page import PageRetries, rejected_reference

try:
    from PIL import Image
except ModuleNotFoundError:
    Image = None
else:
    from specuframe.observation.video_click import encode_luma
    from specuframe.validation.screen import Screen


BACK = dict(action="system_button", button="Back")
HOME = dict(action="system_button", button="Home")
RECENTS = dict(action="system_button", button="Menu")
TYPE = dict(action="type", text="测试文字")
SWIPE = dict(action="swipe", coordinate=[500, 800], coordinate2=[500, 200])
WAIT = dict(action="wait", time=0)
ANSWER = dict(action="answer")
INTERACT = dict(action="interact")


def obs(n, white=False, *, step=1, pts=None, size=(140, 304)):
    plane = encode_luma(Image.new("L", (140, 304), 255 if white else 0))
    return Observation(n, step - 1, Frame(size=size, metrics=dict(click_luma=plane, frame_pts_us=pts)))


@unittest.skipUnless(Image, "requires Pillow")
class PageRules(unittest.TestCase):
    def setUp(self):
        step = Step("s", 1, 1, ())
        self.check = Check(Request(1, 0, step, obs(1)), BACK, step, obs(2, True), None)
        self.screen = Screen()

    def test_previous_action_matrix(self):
        for action in (SWIPE, BACK):
            for previous in (
                None, ANSWER, WAIT, INTERACT, SWIPE, BACK, dict(action="click"),
                dict(action="long_press"), dict(action="type"), dict(action="open"),
                dict(action="system_button", button="Home"),
            ):
                with self.subTest(action=action, previous=previous):
                    check = replace(self.check, action=action, previous_action=previous)
                    expected = previous in (ANSWER, WAIT, INTERACT, action)
                    self.assertEqual(self.screen.validate(check), expected)
                    self.assertTrue(self.screen.validate(replace(check, latest=obs(2))))
        reverse = dict(action="swipe", coordinate=[100, 100], coordinate2=[100, 900])
        self.assertTrue(self.screen.validate(replace(self.check, action=reverse, previous_action=SWIPE)))
        for button in ("Menu", "Home"):
            action = dict(action="system_button", button=button)
            self.assertFalse(self.screen.validate(replace(self.check, action=action, previous_action=WAIT)))

    def test_geometry_confirmation_and_late_rules_remain(self):
        same = replace(self.check, previous_action=BACK)
        rotated = replace(same, latest=obs(2, True, size=(304, 140)))
        self.assertFalse(self.screen.validate(rotated))
        self.assertIsNone(rejected_reference(replace(rotated, action=WAIT), "validation_failed"))
        self.assertIsNone(rejected_reference(replace(same, action=WAIT), "no_reference"))
        unconfirmed = replace(same, latest=obs(2, True, step=2))
        self.assertEqual(reject_reason(unconfirmed, LatePolicy.DISCARD, self.screen.validate), "unconfirmed")
        late = replace(same, current=Step("s", 1, 2, ()), latest=obs(2, True, step=2))
        self.assertFalse(self.screen.validate(late))

    def test_input_must_be_strictly_newer_than_rejected_reference(self):
        check = replace(self.check, action=WAIT, latest=obs(9, True), retry_after=obs(5, True, pts=200))
        for frame_id, pts, allowed in ((4, 190, False), (5, 200, False), (6, 200, False),
                                       (7, 199, False), (8, 210, True)):
            request = replace(check.request, observation=obs(frame_id, pts=pts))
            self.assertEqual(self.screen.validate(replace(check, request=request)), allowed)

    def test_three_proposals_must_agree_on_the_target(self):
        sample = dict(SWIPE, coordinate=[550, 800], coordinate2=[550, 200])
        for first, second, third in (
            (BACK, HOME, HOME), (HOME, HOME, RECENTS), (BACK, SWIPE, BACK),
            (TYPE, TYPE, dict(TYPE, text="测试文字 ")),
            (SWIPE, SWIPE, dict(SWIPE, coordinate2=[500, 300])),
            (SWIPE, sample, dict(SWIPE, coordinate=[600, 800])),
            (SWIPE, dict(SWIPE, coordinate=[500, 200], coordinate2=[500, 800]), SWIPE),
        ):
            with self.subTest(actions=(first, second, third)):
                retries = PageRetries()
                for action in (first, second):
                    retries.record(replace(self.check, action=action), "validation_failed")
                self.assertIsNone(retries.reference_for(third))

    def test_non_visual_failures_and_size_changes_break_the_sequence(self):
        rotated = replace(self.check, latest=obs(2, True, size=(304, 140)))
        for check, reason in ((rotated, "validation_failed"), (None, "no_reference"),
                              (self.check, "unconfirmed"), (self.check, "stalled_repeat")):
            retries = PageRetries()
            retries.record(self.check, "validation_failed")
            retries.record(check, reason)
            retries.record(self.check, "validation_failed")
            self.assertIsNone(retries.reference_for(BACK))

    def test_third_proposal_still_needs_a_valid_current_step_reference(self):
        retries = PageRetries()
        for _ in range(2):
            retries.record(self.check, "validation_failed")
        check = replace(self.check, retry_after=retries.reference_for(BACK))
        self.assertEqual(self.screen.page_exemption(check), "third_action_retry")
        self.assertFalse(self.screen.validate(replace(check, latest=obs(3, size=(304, 140)))))
        self.assertIsNone(self.screen.page_exemption(replace(
            check, current=replace(check.current, step_id=2))))
        unconfirmed = replace(check, latest=obs(3, True, step=2))
        self.assertEqual(reject_reason(unconfirmed, LatePolicy.DISCARD, self.screen.validate),
                         "unconfirmed")


@unittest.skipUnless(Image, "requires Pillow")
class SchedulerRules(unittest.IsolatedAsyncioTestCase):
    async def test_overlapping_workers_need_a_newer_input(self):
        for mode in ("SF-S1", "SF-S2"):
            with self.subTest(mode=mode), TemporaryDirectory() as directory:
                cfg = Settings(executor=ExecutorConfig(
                    execution=mode, instances=2, request_interval_ms=0, prefill="off"
                ), helper=HelperConfig(enabled=False))
                device = Device()
                model = Model(cfg, [])
                session = Session(directory)
                rt = Runtime(cfg, session, device, model, Screen())
                second, first_checked, second_checked = (asyncio.Event() for _ in range(3))
                frames = iter([1, 2, 4])

                async def observe(confirmed):
                    return obs(next(frames, 5))

                async def predict(request):
                    if request.request_id == 1:
                        await second.wait()
                    elif request.request_id == 2:
                        second.set()
                        await first_checked.wait()
                    elif request.request_id == 3:
                        await second_checked.wait()
                    else:
                        await asyncio.Future()
                    await request.on_terminal("answer")
                    return dict(action="answer", text="done"), {}

                async def reference(request, confirmed):
                    if request.request_id == 1:
                        first_checked.set()
                    else:
                        second_checked.set()
                    return obs(request.request_id + 2, True)

                device.observe, device.reference, model.predict = observe, reference, predict
                try:
                    async with asyncio.timeout(2):
                        await rt.start("test")
                finally:
                    await rt.close()
                checks = [r for r in session.trace.rows if r["event"] == "validate"]
                self.assertEqual([r["retry_after"] for r in checks], [None, 3, 3])
                self.assertEqual([r["page_exemption"] for r in checks], [None, None, "fresh_retry"])

    async def run_actions(self, mode, sequence, helper=None, *, instances=1):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        session = Session(temp.name)
        cfg = Settings(executor=ExecutorConfig(
            execution=mode, instances=instances, request_interval_ms=1, prefill="off"
        ), helper=HelperConfig(enabled=helper is not None))
        device = Device()
        model = Model(cfg, [])
        rt = Runtime(cfg, session, device, model, Screen(), helper)
        self.addAsyncCleanup(rt.close)

        async def observe(confirmed):
            source, _, _ = sequence[confirmed][0]
            return obs(source, step=confirmed + 1)

        async def predict(request):
            _, _, action = sequence[request.step.step_id - 1][0]
            if action["action"] in ("answer", "interact"):
                await request.on_terminal(action["action"])
                action = dict(action, text="done")
            return action, {}

        async def reference(request, confirmed):
            _, ref, _ = sequence[confirmed].pop(0)
            return obs(ref, True, step=confirmed + 1)

        device.observe, device.reference, model.predict = observe, reference, predict
        async with asyncio.timeout(2):
            await rt.start("test")
        return session, device

    async def test_device_retries_across_replicas_without_waiting_for_a_fresh_input(self):
        for mode in ("SF-S1", "SF-S2"):
            for action in (SWIPE, BACK, HOME, RECENTS, TYPE):
                with self.subTest(mode=mode, action=action):
                    last = (dict(action, coordinate=[510, 790], coordinate2=[505, 210])
                            if action == SWIPE else action)
                    session, device = await self.run_actions(mode, [
                        [(1, 5, action), (2, 6, action), (3, 7, last)],
                        [(8, 9, ANSWER), (10, 11, ANSWER)],
                    ], instances=2)
                    self.assertEqual(device.actions, [last])
                    rows = [r for r in session.trace.rows if r.get("step") == 1]
                    self.assertEqual({r["lane"] for r in rows if r["event"] == "request"}, {0, 1})
                    checks = [r for r in rows if r["event"] == "validate"]
                    self.assertEqual([r["page_exemption"] for r in checks],
                                     [None, None, "third_action_retry"])
                    self.assertEqual(checks[-1]["retry_after"], 5)
                    self.assertNotIn(TYPE["text"], str(rows))

    async def test_key_changes_and_step_boundaries_reset_device_retries(self):
        session, device = await self.run_actions("SF-S1", [
            [(1, 2, BACK), (2, 3, HOME), (3, 4, HOME), (4, 5, HOME)],
            [(6, 7, HOME), (7, 8, HOME), (8, 9, HOME)],
            [(10, 11, ANSWER), (12, 13, ANSWER)],
        ])
        self.assertEqual(device.actions, [HOME, HOME])
        self.assertEqual([r["request"] for r in session.trace.rows if r["event"] == "accept"],
                         [4, 7, 9])

    async def test_streamed_retry_and_interleaved_old_frames(self):
        for mode in ("SF-S1", "SF-S2"):
            for action in (ANSWER, INTERACT):
                with self.subTest(mode=mode, action=action):
                    session, _ = await self.run_actions(mode, [[
                        (1, 5, action), (3, 7, action), (5, 8, action)
                    ]])
                    self.assertEqual([r["request"] for r in session.trace.rows
                                      if r["event"] == "accept"], [3])
                    self.assertEqual([r["page_exemption"] for r in session.trace.rows
                                      if r["event"] == "validate"], [None, None, "third_action_retry"])

    async def test_third_wait_may_overlap_but_switching_tools_resets_it(self):
        session, _ = await self.run_actions("SF-S1", [
            [(1, 8, WAIT), (2, 9, ANSWER), (3, 10, WAIT), (4, 11, WAIT), (5, 12, WAIT)],
            [(13, 14, ANSWER), (15, 16, ANSWER)],
        ])
        self.assertEqual([r["request"] for r in session.trace.rows if r["event"] == "accept"],
                         [5, 7])

    async def test_other_tool_and_next_step_reset_the_retry(self):
        session, _ = await self.run_actions("SF-S1", [
            [(1, 2, WAIT), (3, 4, ANSWER), (5, 6, WAIT), (7, 8, WAIT)],
            [(9, 10, WAIT), (11, 12, WAIT)],
            [(13, 14, ANSWER), (15, 16, ANSWER)],
        ])
        self.assertEqual([r["request"] for r in session.trace.rows
                          if r["event"] == "accept"], [4, 6, 8])

    async def test_helper_continuation_preserves_previous_tool(self):
        helper = Helper()

        async def review(history, action, frame, can_continue):
            return dict(decision="continue" if action == INTERACT else "answer", text="ok")

        helper.review = review
        session, device = await self.run_actions("SF-S1", [
            [(1, 2, INTERACT), (3, 4, INTERACT)],
            [(5, 6, BACK)], [(7, 8, BACK)],
            [(9, 10, ANSWER), (11, 12, ANSWER)],
        ], helper)
        self.assertEqual(device.actions, [BACK, BACK])
        self.assertEqual(len(session.steps), 4)
        self.assertEqual(
            [r["page_exemption"] for r in session.trace.rows if r["event"] == "validate"],
            [None, "fresh_retry", "after_non_device", "repeated_action", None, "fresh_retry"],
        )
