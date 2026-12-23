import asyncio
import unittest
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory

from examples.continuous_ab import replay
from specuframe import Check, ContinuousScheduler, LatePolicy, Observation, Request, Step
from specuframe.candidates import reject_reason
from specuframe.config import ExecutorConfig, Settings
from specuframe.targets import Screen, Target, stable_click


START = Step("phone", 7, 1, ("select year and genre",))
NEXT = replace(START, step_id=2, history=START.history + ("year",))
YEAR = {"action": "click", "coordinate": (100, 150)}
GENRE = {"action": "click", "coordinate": (700, 150)}
TARGET = Target("genre", (600, 100, 800, 200))
SCREEN = Screen("search", (TARGET,))
OLD = Observation(11, 0, SCREEN)
NEW = Observation(12, 1, SCREEN)
LATE = Check(Request(2, 1, START, OLD), GENRE, NEXT, NEW, YEAR)


def yes(_):
    return True


class ExecutionConfigTests(unittest.TestCase):
    def test_profiles(self):
        root = Path(__file__).resolve().parents[1] / "configs"
        self.assertEqual(Settings().executor.execution, "SF-S1")
        s1 = Settings.load(root / "sf-s1.toml")
        self.assertEqual(s1.executor.execution, "SF-S1")
        self.assertEqual(s1.executor.request_interval_ms, 100)
        self.assertTrue(s1.executor.repeat_recovery)
        self.assertEqual(s1.compaction, "rolling")
        s2 = Settings.load(root / "sf-s2.toml")
        self.assertEqual(s2.executor.execution, "SF-S2")
        self.assertEqual(s2.executor.request_interval_ms, 100)
        self.assertTrue(s2.executor.repeat_recovery)
        self.assertFalse(Settings().executor.repeat_recovery)
        with self.assertRaisesRegex(ValueError, "repeat_recovery"):
            replace(s1, executor=replace(s1.executor, repeat_recovery="false"))
        self.assertEqual(ExecutorConfig(execution="SF-S2").request_interval_ms, 100)
        self.assertEqual(ContinuousScheduler().request_interval_ms, 100)
        self.assertEqual(s2.compaction, "sync")
        self.assertFalse(s2.wait_for_sync)
        self.assertFalse(s2.executor.reuse_cross_step)
        self.assertTrue(s2.executor.repeat_feedback)

    def test_disable_cross_step_reuse_in_sf_s2(self):
        with TemporaryDirectory() as directory:
            path = Path(directory) / "sf-s2.toml"
            path.write_text('[executor]\nexecution = "SF-S2"\nreuse_cross_step = false\n')
            cfg = Settings.load(path)
        self.assertEqual(cfg.compaction, "sync")
        self.assertFalse(cfg.wait_for_sync)
        self.assertEqual(cfg.executor.execution, "SF-S2")
        self.assertFalse(cfg.executor.reuse_cross_step)
        self.assertEqual(ContinuousScheduler.from_config(
            {"execution": "SF-S2", "reuse_cross_step": False}
        ).late_policy, LatePolicy.DISCARD)

    def test_compaction_follows_execution_unless_overridden(self):
        cfg = Settings.load(Path(__file__).resolve().parents[1] / "configs" / "sf-s1.toml")
        s2 = replace(cfg, executor=replace(cfg.executor, execution="SF-S2"))
        self.assertEqual(s2.compaction, "sync")
        self.assertFalse(s2.wait_for_sync)
        self.assertTrue(replace(s2, context=replace(s2.context, wait_for_sync=True)).wait_for_sync)
        with self.assertRaisesRegex(ValueError, "wait_for_sync"):
            replace(s2, context=replace(s2.context, wait_for_sync="false"))
        for mode in ("rolling", "sync", "off"):
            self.assertEqual(replace(s2, context=replace(s2.context, compaction=mode)).compaction, mode)

    def test_legacy_modes_and_sf_s2_default(self):
        self.assertEqual(ExecutorConfig(execution="cancel_on_accept"), ExecutorConfig())
        for mode in ("continuous", "SF-S2"):
            self.assertFalse(ExecutorConfig(execution=mode).reuse_cross_step)
        with TemporaryDirectory() as directory:
            path = Path(directory) / "legacy.toml"
            for policy, reuse in (("discard", False), ("revalidate", True)):
                path.write_text(f'[executor]\nexecution = "continuous"\nlate_policy = "{policy}"')
                self.assertEqual(Settings.load(path).executor,
                                 ExecutorConfig(execution="SF-S2", reuse_cross_step=reuse))

    def test_invalid_switch(self):
        for args in (
            dict(execution="SF-S1", reuse_cross_step=True),
            dict(execution="SF-S2", reuse_cross_step="false"),
            dict(execution="SF-S2", reuse_cross_step=1),
            dict(execution="SF-S2", reuse_cross_step=False, late_policy="revalidate"),
        ):
            with self.subTest(args=args), self.assertRaises(ValueError):
                ExecutorConfig(**args)

    def test_invalid_request_interval(self):
        for delay in (-1, 0.5, False, "10"):
            for cls in (ExecutorConfig, ContinuousScheduler):
                with self.subTest(delay=delay, cls=cls), self.assertRaises(ValueError):
                    cls(request_interval_ms=delay)

    def test_legacy_launch_spacing_is_migrated_once(self):
        with TemporaryDirectory() as directory:
            path = Path(directory) / "legacy.toml"
            path.write_text('[executor]\nstagger_ms = 40\nrepeat_delay_ms = 300\n')
            with self.assertWarnsRegex(FutureWarning, "repeat_delay_ms"):
                self.assertEqual(Settings.load(path).executor.request_interval_ms, 40)
        with self.assertWarns(FutureWarning):
            s = ContinuousScheduler.from_config(
                dict(execution="SF-S2", stagger_ms=0, repeat_delay_ms=200)
            )
        self.assertEqual(s.request_interval_ms, 0)
        with self.assertRaisesRegex(ValueError, "Conflicting"):
            ExecutorConfig(request_interval_ms=100, stagger_ms=75)


class AdmissionTests(unittest.TestCase):
    def test_receipt_cutoff_precedes_screen_validation(self):
        early = replace(LATE, request=replace(LATE.request, step=NEXT, before_receipt=True))
        self.assertEqual(reject_reason(early, LatePolicy.DISCARD, self.fail), "before_receipt")

    def reason(self, check):
        return reject_reason(check, LatePolicy.REVALIDATE, stable_click, yes)

    def test_configuration(self):
        scheduler = ContinuousScheduler.from_config({
            "instances": 4, "request_interval_ms": 50, "execution": "SF-S2",
            "reuse_cross_step": True,
        })
        self.assertEqual(scheduler.request_interval_ms, 50)
        self.assertEqual(scheduler.late_policy, LatePolicy.REVALIDATE)
        self.assertEqual(ContinuousScheduler().late_policy, LatePolicy.DISCARD)
        for args in ({"instances": 0}, {"request_interval_ms": -1}, {"late_policy": "unknown"}):
            with self.subTest(args=args), self.assertRaises(ValueError):
                ContinuousScheduler(**args)

    def test_reuse_requires_both_checks(self):
        self.assertIsNone(self.reason(LATE))
        self.assertEqual(reject_reason(LATE, LatePolicy.DISCARD, yes, yes), "discarded")
        for allow in (None, lambda _: False):
            self.assertEqual(reject_reason(LATE, LatePolicy.REVALIDATE, yes, allow),
                             "no_reuse_evidence")
        self.assertEqual(reject_reason(LATE, LatePolicy.REVALIDATE, lambda _: False, yes),
                         "validation_failed")

    def test_wrong_session_instruction_epoch_or_age(self):
        for patch in ({"session_id": "other"}, {"instruction_id": 8}, {"epoch": 1}):
            self.assertEqual(self.reason(replace(LATE, current=replace(NEXT, **patch))), "invalidated")
        for step in (0, 3):
            self.assertEqual(self.reason(replace(LATE, current=replace(NEXT, step_id=step))),
                             "wrong_step")
        self.assertEqual(self.reason(replace(LATE, current=replace(START))), "superseded")

    def test_no_repeat_or_stale_terminal(self):
        for previous in (GENRE, {"action": "long_press", "coordinate": [708, 146]}):
            self.assertEqual(self.reason(replace(LATE, previous_action=previous)), "repeat")
        for action in ("answer", "interact", "finish"):
            self.assertEqual(self.reason(replace(LATE, action={"action": action})), "stale_terminal")

    def test_after_action_evidence(self):
        self.assertEqual(self.reason(replace(LATE, latest=OLD)), "no_new_frame")
        self.assertEqual(self.reason(replace(LATE, latest=replace(NEW, confirmed_step=0))),
                         "unconfirmed")

    def test_page_target_state_or_overlay_changed(self):
        for screen in (
            Screen("other", (TARGET,)), Screen("search", ()),
            Screen("search", (replace(TARGET, selected=True),)),
            Screen("search", (replace(TARGET, enabled=False),)),
            Screen("search", (replace(TARGET, key="different"),)),
            Screen("search", (replace(TARGET, bounds=(0, 0, 50, 50)),)),
            Screen("search", (TARGET, replace(TARGET, key="modal"))),
        ):
            with self.subTest(screen=screen):
                self.assertEqual(self.reason(replace(LATE, latest=replace(NEW, data=screen))),
                                 "validation_failed")

    def test_fresh_actions_do_not_need_reuse_permission(self):
        fresh = replace(LATE, request=replace(LATE.request, step=NEXT, observation=NEW))
        self.assertIsNone(reject_reason(fresh, LatePolicy.REVALIDATE, stable_click, lambda _: False))
        self.assertIsNone(reject_reason(fresh, LatePolicy.DISCARD, stable_click))


class StreamTests(unittest.IsolatedAsyncioTestCase):
    async def test_one_launch_interval_includes_retries_and_step_changes(self):
        loop = asyncio.get_running_loop()
        calls = []

        async def predict(req):
            calls.append((req.step.step_id, loop.time()))
            return GENRE if req.step is NEXT else YEAR

        await asyncio.wait_for(ContinuousScheduler(2, 30).run(
            START, observe=lambda: NEW if len(calls) >= 3 else OLD, predict=predict,
            validate=lambda check: check.request.request_id != 1,
            commit=lambda check: NEXT if check.current is START else None,
        ), timeout=2)
        self.assertEqual([step for step, _ in calls], [1, 1, 2])
        for (_, start), (_, end) in zip(calls, calls[1:]):
            self.assertGreaterEqual(end - start, 0.029)

    async def test_same_replay_different_sources(self):
        a, rejected = await replay(LatePolicy.DISCARD)
        b, accepted = await replay(LatePolicy.REVALIDATE)
        self.assertEqual(a, [(1, 1, "2023"), (2, 2, "悬疑")])
        self.assertEqual(b, [(1, 1, "2023"), (2, 1, "悬疑")])
        self.assertEqual(rejected, [(2, "discarded")])
        self.assertEqual(accepted, [])

    async def test_rejected_late_action_falls_back_to_new_target(self):
        # The same position now refers to a different control. Only a new
        # request has the matching source frame.
        screen2 = replace(NEW, data=Screen("search", (replace(TARGET, key="new"),)))
        second_started = asyncio.Event()
        advanced = asyncio.Event()
        old_rejected = asyncio.Event()
        seen, reasons = [], []

        async def predict(req):
            if req.request_id == 1:
                await second_started.wait()
                return YEAR
            if req.request_id == 2:
                second_started.set()
                await advanced.wait()
            else:
                await old_rejected.wait()
            return GENRE

        def reject(req, reason):
            reasons.append((req.request_id, reason))
            if req.request_id == 2:
                old_rejected.set()

        def commit(check):
            seen.append(check)
            advanced.set()
            return NEXT if len(seen) == 1 else None

        await asyncio.wait_for(ContinuousScheduler(2, 0, "revalidate").run(
            START, observe=lambda: screen2 if seen else OLD, predict=predict,
            validate=lambda check: check.action == YEAR or stable_click(check),
            allow_reuse=yes, commit=commit, on_reject=reject,
        ), timeout=2)
        self.assertEqual(reasons, [(2, "validation_failed")])
        self.assertEqual([c.request.step for c in seen], [START, NEXT])
        self.assertIs(seen[-1].request.observation, screen2)

    async def test_stop_cancels_pending_predictions(self):
        running = set()
        all_busy = asyncio.Event()

        async def predict(req):
            running.add(req.instance)
            if len(running) == 4:
                all_busy.set()
            try:
                await asyncio.Future()
            finally:
                running.remove(req.instance)

        task = asyncio.create_task(ContinuousScheduler(4, 0).run(
            START, observe=lambda: OLD, predict=predict, validate=yes, commit=self.fail,
        ))
        await asyncio.wait_for(all_busy.wait(), 2)
        task.cancel()
        with self.assertRaises(asyncio.CancelledError):
            await task
        self.assertFalse(running)

    async def test_missing_reuse_validator_fails_closed(self):
        with self.assertRaises(ValueError):
            await ContinuousScheduler(late_policy="revalidate").run(
                START, observe=lambda: OLD, predict=self.fail, validate=yes, commit=self.fail,
            )

    async def test_queued_results_cannot_win_again(self):
        # Both candidates finish while the device gate is closed. Neither is
        # a late arrival in step 2, so step 2 must use a new request.
        submitted, rejected = [], []
        second_returned = asyncio.Event()
        step_advanced = asyncio.Event()

        async def predict(req):
            if req.request_id == 1:
                return YEAR
            if req.request_id == 2:
                second_returned.set()
            else:
                await step_advanced.wait()
            return GENRE

        def commit(check):
            submitted.append(check)
            step_advanced.set()
            return NEXT if len(submitted) == 1 else None

        async def wait_ready(_):
            await second_returned.wait()

        await asyncio.wait_for(ContinuousScheduler(2, 0, LatePolicy.REVALIDATE).run(
            START, observe=lambda: NEW if submitted else OLD, predict=predict,
            validate=yes, allow_reuse=lambda c: c.request.request_id == 2,
            commit=commit, wait_ready=wait_ready,
            on_reject=lambda req, why: rejected.append((req.request_id, why)),
        ), timeout=2)
        self.assertIn((2, "already_decided"), rejected)
        self.assertEqual(len(submitted), 2)
        self.assertIs(submitted[1].request.step, NEXT)
        self.assertIs(submitted[1].request.observation, NEW)

    async def test_wait_ready_uses_latest_observation(self):
        live = OLD
        seen = []

        async def predict(_):
            return GENRE

        async def ready(_):
            nonlocal live
            live = replace(NEW, confirmed_step=0)

        await asyncio.wait_for(ContinuousScheduler(1, 20).run(
            START, observe=lambda: live, predict=predict,
            validate=stable_click, commit=seen.append, wait_ready=ready,
        ), timeout=2)
        self.assertIs(seen[0].request.observation, OLD)
        self.assertIs(seen[0].latest, live)
