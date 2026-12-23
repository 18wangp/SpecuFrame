from contextlib import asynccontextmanager
import csv
from dataclasses import replace
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from specuframe.common.protocol import append_jsonl
from specuframe.config import Settings, ExecutorConfig
from specuframe.evaluation.phone import Phone, classify, PROMPT, recent_ids
from specuframe.evaluation.plan import Plan, load_tasks
from specuframe.evaluation.policy import check_action, refusal
from specuframe.evaluation.report import build
from specuframe.evaluation.runner import batch, read_index, simulation
from specuframe.replay import Device
from specuframe.session import Session


class TestPlan(unittest.TestCase):
    def test_dataset(self):
        with TemporaryDirectory() as d:
            f = Path(d) / "data"
            rows = [dict(task_id=str(i), task_name=" 原文 ") for i in range(3)]
            for raw in (json.dumps(rows), "\n".join(map(json.dumps, rows))):
                f.write_text(raw)
                self.assertEqual(load_tasks(f, ["2", "0"]), [rows[2], rows[0]])
                with self.assertRaises(ValueError):
                    load_tasks(f, ["4"])
            f.write_text(json.dumps(rows * 2))
            with self.assertRaises(ValueError):
                load_tasks(f)
        for kw in (
            dict(repeats=True),
            dict(timeout_s=float("inf")),
            dict(guard="false"),
            dict(reset="yes"),
        ):
            with self.assertRaises(ValueError):
                Plan(**kw)

    def test_default_scope(self):
        profile = Path(__file__).resolve().parents[1] / "configs/evaluation.toml"
        tap = dict(action="click", coordinate=[10, 20])
        launch = dict(action="open", text="其他应用")
        for plan in (Plan(), Plan.load(profile)):
            self.assertTrue(plan.guard)
            self.assertFalse(plan.check_foreground)
            self.assertFalse(plan.restrict_apps)
            self.assertEqual(plan.dialogs, "agent")
            self.assertIsNone(refusal(plan, tap, "other", {"a"}))
            self.assertIsNone(refusal(plan, tap, PROMPT, set(), "允许"))
            self.assertIsNone(refusal(plan, launch, PROMPT, set(), package="other"))
            self.assertEqual(refusal(plan, tap, "other", set(), "立即购买"), "sensitive_label")
            phone = Phone(SimpleNamespace(), plan)
            self.assertEqual(check_action(phone, SimpleNamespace(action=launch)), (None, None))
        phone = Phone(SimpleNamespace(), Plan())
        self.assertEqual(phone.prepare({}), 0)
        phone.finish()

    def test_dialog_only_policy(self):
        tap = dict(action="click", coordinate=[10, 20])
        for mode, reason in (("dismiss", "dialog_requires_dismiss"), ("stop", "system_dialog")):
            plan = Plan(dialogs=mode)
            self.assertTrue(plan.check_foreground)
            self.assertIsNone(refusal(plan, tap, "other", set()))
            self.assertEqual(refusal(plan, tap, PROMPT, set(), "允许"), reason)

    def test_reset_without_media_keys(self):
        with TemporaryDirectory() as d:
            profile = Path(d) / "old.toml"
            profile.write_text('reset = "home"\npause_media = true\n')
            phone = Phone(SimpleNamespace(), Plan.load(profile))
        calls = []
        phone.shell = lambda *args: calls.append(args) or "0"
        phone.focus = iter([phone.plan.home_package, PROMPT, phone.plan.home_package]).__next__
        with patch("specuframe.evaluation.phone.time.sleep"):
            self.assertEqual(phone.prepare({}), 0)
            phone.finish()
        self.assertEqual(
            calls, [("am", "get-current-user")] + [("input", "keyevent", "KEYCODE_HOME")] * 2
        )

    def test_policy(self):
        plan = Plan(restrict_apps=True, dialogs="dismiss")
        home = plan.home_package
        targets = {"a"}
        tap = dict(action="click", coordinate=[10, 20])
        self.assertIsNone(refusal(plan, tap, PROMPT, targets, "取消"))
        self.assertEqual(refusal(plan, tap, PROMPT, targets, "允许"), "dialog_requires_dismiss")
        self.assertIsNone(refusal(replace(plan, dialogs="agent"), tap, PROMPT, targets, "允许"))
        self.assertEqual(refusal(plan, tap, "b", targets), "unexpected_foreground")
        self.assertEqual(refusal(plan, tap, "a", targets, "立即购买"), "sensitive_label")
        self.assertEqual(
            refusal(plan, dict(action="open"), home, targets, package="b"), "outside_app"
        )
        self.assertIsNone(refusal(plan, dict(action="open"), home, targets, package="a"))
        self.assertEqual(
            refusal(plan, dict(action="system_button", button="Home"), "a", targets),
            "system_button_not_allowed",
        )
        self.assertEqual(
            refusal(plan, dict(action="swipe", coordinate=[1, 980]), "a", targets), "system_gesture"
        )

    def test_device_scope(self):
        self.assertEqual(classify("mCurrentFocus=Window{a u0 app.id/.App}"), "app.id")
        self.assertEqual(
            classify("mCurrentFocus=Window{a u0 android/com.android.internal.app.ChooserActivity}"),
            PROMPT,
        )
        self.assertIsNone(classify("mCurrentFocus=Window{a u10 other/.App}"))
        home = "Recent #0: Task{#1 type=home}\n"
        listing = (
            home
            + "Recent #1: Task{#7 type=standard}\nuserId=0 taskId=7\nRecent #2: Task{#8 type=standard}\nuserId=10 taskId=8"
        )
        self.assertEqual(recent_ids(listing), ["7"])
        with self.assertRaises(RuntimeError):
            recent_ids(listing.replace("taskId=7", "taskId=8"))
        phone = Phone(
            SimpleNamespace(phone=SimpleNamespace(resolve_open=lambda _: "a")),
            Plan(reset="recents", restrict_apps=True),
        )
        calls = []

        def shell(*args):
            calls.append(args)
            if args[0] == "dumpsys":
                return home if ("am", "stack", "remove", "7") in calls else listing
            return "0"

        phone.shell = shell
        phone.focus = lambda: "unexpected"
        with self.assertRaises(RuntimeError):
            phone.prepare({"package": "a"})
        self.assertNotIn(("am", "stack", "remove", "7"), calls)
        phone.focus = lambda: phone.plan.home_package
        with patch("specuframe.evaluation.phone.time.sleep"):
            self.assertEqual(phone.prepare({"package": "a"}), 1)
        self.assertNotIn(("am", "stack", "remove", "8"), calls)


class Local(Device):
    async def call(self, f, *args):
        return f(*args)


class BatchTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.tasks = [dict(task_id=str(i), task_name=f"指令 {i}") for i in range(2)]
        self.cfg = Settings(executor=ExecutorConfig(instances=1, request_interval_ms=0))
        self.device = Local()
        self.plan = Plan()
        self.options = dict(device=self.device, factory=simulation, emit=lambda event: None)

    async def run_batch(self, **overrides):
        await batch(self.root, self.tasks, self.cfg, self.plan, **(self.options | overrides))

    def attempts(self):
        return [x for x in read_index(self.root) if x["phase"] == "done"]

    async def test_repeat_resume_and_review(self):
        self.plan = Plan(repeats=2)
        await self.run_batch()
        await self.run_batch(resume=True)
        runs = self.attempts()
        self.assertEqual([x["task"] for x in runs], ["0", "1", "0", "1"])
        self.assertEqual(len({r["session"] for r in runs}), 4)
        self.assertEqual([r["turn"]["instruction"] for r in runs], ["指令 0", "指令 1"] * 2)
        self.assertEqual(build(self.root)["finished"]["sent"], 4)
        folder = self.root / "evaluation"
        results = json.loads((folder / "attempts.json").read_text())
        self.assertEqual(results[0]["details"][0]["reference"], 2)
        with (folder / "reviews-template.csv").open(encoding="utf-8-sig") as f:
            grades = list(csv.DictReader(f))
        grades[1].update(goal="partial", handling="pass", answer="fail")
        path = self.root / "reviews.csv"
        with path.open("w") as f:
            w = csv.DictWriter(f, fieldnames=grades[0])
            w.writeheader()
            w.writerows(grades)
        summary = build(self.root, path)["all_attempts"]
        self.assertEqual(summary["handling"]["pending"], 3)
        self.assertEqual(summary["handling"]["pass_rate"], 1)
        self.assertEqual(summary["answer"]["pass_rate"], 0)
        self.assertEqual(summary["goal"]["counts"], {"partial": 1})
        self.plan = Plan()
        with self.assertRaises(ValueError):
            await self.run_batch(resume=True)

    async def test_pre_dispatch_policy_is_not_device_failure(self):
        env = SimpleNamespace(plan=self.plan, prepare=lambda _: 0, finish=lambda: None)
        with patch("specuframe.evaluation.record.check_action", return_value=("outside_app", None)):
            await self.run_batch(env=env)
        self.assertEqual(self.device.actions, [])
        self.assertEqual([x["status"] for x in self.attempts()], ["policy_blocked"] * 2)
        for r in self.attempts():
            self.assertEqual(r["guard"], "outside_app")
            self.assertFalse(Session(self.root, r["session"]).receipts[1]["dispatch_started"])
        report = build(self.root)
        self.assertEqual(report["all_attempts"]["sent"], 0)
        self.assertEqual(report["finished"]["attempts"], 0)

    async def test_model_retry_only_before_actions(self):
        @asynccontextmanager
        async def broken(*a, **kw):
            raise ConnectionError()
            yield

        self.plan = Plan(retries=1)
        await self.run_batch(factory=broken)
        self.assertEqual([x["attempt"] for x in self.attempts()], [1, 2, 1, 2])
        self.assertEqual(build(self.root)["all_attempts"]["statuses"], {"model_error": 4})
        await self.run_batch(resume=True, retry_failed=True)
        self.assertEqual(len(self.attempts()), 6)
        self.assertEqual(self.attempts()[-1]["attempt"], 3)

    async def test_unknown_receipt_never_replayed_automatically(self):
        class Uncertain(Local):
            async def execute(self, check, current):
                raise RuntimeError("lost receipt")

        self.plan = Plan(retries=2)
        await self.run_batch(device=Uncertain())
        self.assertEqual([r["status"] for r in self.attempts()], ["device_error"])
        await self.run_batch(resume=True)
        self.assertEqual([r["task"] for r in self.attempts()], ["0", "1"])
        self.assertEqual(self.attempts()[1]["status"], "completed")

    async def test_timeout_and_incomplete_journal(self):
        self.plan = Plan(timeout_s=0.0001)
        await self.run_batch()
        self.assertEqual(self.attempts()[0]["status"], "timeout")
        append_jsonl(
            self.root / "index.jsonl",
            dict(phase="start", task="1", session="orphan", repeat=1, attempt=1),
        )
        await self.run_batch(resume=True)
        self.assertEqual(len(self.attempts()), 1)
        self.assertEqual(
            build(self.root)["all_attempts"]["statuses"], {"timeout": 1, "interrupted": 1}
        )

    async def test_handoff(self):
        @asynccontextmanager
        async def handoff(*a, **kw):
            async with simulation(*a, **kw) as rt:
                rt.model.actions = [dict(action="interact", text="请确认")]
                yield rt

        await self.run_batch(factory=handoff)
        self.assertEqual(self.attempts()[0]["status"], "handoff")

    async def test_step_limit_without_candidates(self):
        self.cfg = replace(self.cfg, executor=replace(self.cfg.executor, max_steps=1))
        self.plan = Plan(candidates=False)
        await self.run_batch()
        self.assertEqual(self.attempts()[0]["status"], "step_limit")
        self.assertFalse(list(self.root.glob("*/candidates.jsonl")))

    async def test_legacy_refusal(self):
        append_jsonl(
            self.root / "index.jsonl",
            dict(
                phase="done",
                task="0",
                session="old",
                guard="outside app",
                turn=dict(status="interrupted"),
                error="Device result uncertain.",
            ),
        )
        self.assertEqual(build(self.root)["all_attempts"]["statuses"], {"policy_blocked": 1})

    async def test_timeout_does_not_touch_device_after_stop(self):
        self.plan = Plan(timeout_s=0.0001, guard=False)
        cleanup = []
        env = SimpleNamespace(
            plan=self.plan, prepare=lambda _: 0, finish=lambda: cleanup.append(True)
        )
        await self.run_batch(env=env)
        self.assertEqual(cleanup, [])

    async def test_environment_failure_stops_batch(self):
        def prepare(_):
            raise RuntimeError("unexpected foreground")

        env = SimpleNamespace(plan=self.plan, prepare=prepare, finish=lambda: None)
        await self.run_batch(env=env)
        self.assertEqual([r["status"] for r in self.attempts()], ["environment_error"])
        self.assertFalse(self.device.actions)

    async def test_replan_negative_receipt(self):
        def invalid_open_result(_):
            return dict(state="failed", dispatch_started=False, error_code="APP_NOT_FOUND")

        env = SimpleNamespace(plan=self.plan, prepare=lambda _: 0, finish=lambda: None)
        with patch(
            "specuframe.evaluation.record.check_action",
            return_value=(None, invalid_open_result("unknown")),
        ):
            await self.run_batch(env=env)
        self.assertEqual(self.device.actions, [])
        self.assertEqual(build(self.root)["finished"]["terminal"], 2)
        self.assertEqual(build(self.root)["finished"]["policies"], {"APP_NOT_FOUND": 2})

    async def test_simulation_cannot_satisfy_real_checks(self):
        self.tasks[0]["evaluation_checks"] = {"reply_contains": ["完成"]}
        await self.run_batch(simulate=True)
        result = build(self.root)
        self.assertTrue(result["metadata"]["simulate"])
        self.assertEqual(result["finished"]["answer"]["reviewed"], 0)

    async def test_actual_trajectory_checks(self):
        self.tasks[0]["evaluation_checks"] = {
            "reply_contains": ["模拟"],
            "forbidden_tools": ["click"],
            "final_ocr_contains": ["成功"],
        }
        await self.run_batch()
        result = build(self.root)["finished"]
        self.assertEqual(result["answer"]["pass_rate"], 1)
        self.assertEqual(result["handling"]["pass_rate"], 0)
        self.assertIsNone(result["goal"]["pass_rate"])

    async def test_real_candidate_metadata_and_click_statistics(self):
        @asynccontextmanager
        async def repeated(*a, **kw):
            async with simulation(*a, **kw) as rt:
                rt.model.actions = rt.model.actions[:1] * 3 + rt.model.actions[1:]
                yield rt

        await self.run_batch(factory=repeated)
        results = build(self.root)["finished"]
        self.assertEqual(results["click_lengths"], {3: 2})
        self.assertEqual(results["click_ms"]["n"], 4)
        self.assertEqual(results["adapter_click_ms"]["n"], 4)
        self.assertEqual(results["review_ms"]["n"], 2)
        self.assertEqual(results["steps"], 8)

    async def test_candidate_images_off_main_path(self):
        from specuframe.candidates import Observation
        from specuframe.observation.frame import Frame
        from specuframe.evaluation.record import Recorder

        s = Session(self.root)
        recorder = Recorder(s, self.plan)
        data = Observation(
            17, 0, Frame(image=b"\xff\xd8sample", tree={"source": "ocr", "text": "A"})
        )
        recorder.frame(data)
        recorder.frame(data)
        self.assertEqual(len(recorder.writes), 1)
        self.assertEqual(await recorder.finish(), 0)
        self.assertEqual((s.directory / "evidence" / "17.jpg").read_bytes(), data.data.image)


class JudgeTests(unittest.TestCase):
    def test_ocr_terminal_only_and_human_override(self):
        from specuframe.evaluation.judge import check_evidence, assess

        row = dict(
            kind="step",
            action={"action": "click"},
            frame={"ui_tree": {"source": "ocr", "text": "榜单"}},
        )
        check = {"final_ocr_contains": ["榜单"]}
        self.assertIsNone(check_evidence(check, [row], [], "")["final_ocr_contains"]["passed"])
        row["action"]["action"] = "answer"
        results = check_evidence(check, [row], [], "")
        self.assertTrue(results["final_ocr_contains"]["passed"])
        run = {"task": "t", "checks": results}
        grades, sources = assess(run, {"goal": "partial"})
        self.assertEqual((grades["goal"], sources["goal"]), ("partial", "manual"))

    def test_shot_and_report_escape(self):
        from specuframe.evaluation.pdf import marker, show

        self.assertIn("&lt;", show("<script>"))
        self.assertIn("50.0%", marker({"coordinate": [230, 500]}))
        self.assertIn("<line", marker({"coordinate": [2, 3], "coordinate2": [78, 22]}))
