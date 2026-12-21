from io import BytesIO
from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from specuframe.observation.frame import Frame
from specuframe.telemetry import Trace

try:
    from PIL import Image
except ModuleNotFoundError:
    Image = None
else:
    from specuframe.observation.video_click import encode_luma
    from specuframe.observation.video_prefetch import ImagePrefetch, NoMatch
    from specuframe.validation.screen import planes


@unittest.skipIf(Image is None, "requires Pillow")
class TestPreparedPlanes(unittest.TestCase):
    def setUp(self):
        self.feed = SimpleNamespace(config=SimpleNamespace(video_ocr=True), last_observation=None)
        self.image = Image.new("L", (280, 608), 22)
        self.metrics = dict(width=280, height=608, frame_pts_us=1)
        self.ocr = dict(
            frame_pts_us=1, screenshot_size=[280, 608], lines=1, ocr_ms=3, frame_size=[280, 608],
            ready_ms=5, text="test", _luma=encode_luma(self.image),
        )

    def attach(self):
        ImagePrefetch._attach_ocr(self.feed, (1, 0, b"", self.ocr), self.metrics)
        return Frame(tree=self.feed.last_observation, metrics=self.metrics, size=self.image.size)

    def test_no_jpeg_decode_or_leak(self):
        frame = self.attach()
        self.assertEqual(frame.tree["text"], "test")
        self.assertNotIn("_luma", frame.tree)
        self.assertNotIn("click_luma", frame.save(None, 1))
        with patch.object(Image, "open", side_effect=AssertionError("decoded JPEG")):
            a, b = planes(frame, frame)
        self.assertEqual(a.getextrema(), (22, 22))
        self.assertEqual(a.tobytes(), b.tobytes())

    def test_empty_ocr_still_has_pixels(self):
        self.ocr["lines"] = 0
        frame = self.attach()
        self.assertIsNone(frame.tree)
        self.assertIn("click_luma", frame.metrics)

    def test_mismatched_ocr_never_attached(self):
        self.ocr["frame_pts_us"] += 1
        with self.assertRaises(NoMatch):
            self.attach()
        self.assertNotIn("click_luma", self.metrics)

    def test_missing_plane_decodes_both(self):
        buf = BytesIO()
        Image.new("L", self.image.size, 200).save(buf, "JPEG")
        a = Frame(buf.getvalue(), size=self.image.size, metrics=dict(click_luma=self.ocr["_luma"]))
        b = Frame(buf.getvalue(), size=self.image.size)
        for left, right in ((a, b), (b, a)):
            x, y = planes(left, right)
            self.assertEqual(x.getextrema(), (200, 200))
            self.assertEqual(x.tobytes(), y.tobytes())


class TestClickTiming(unittest.TestCase):
    def test_split_uses_winning_request(self):
        trace = Trace()
        trace("dispatch", kind="click", step=1, instruction=1)
        trace("receipt", step=1)
        trace("request", step=2, request=2, lane=0)
        trace("request", step=2, request=3, lane=1)
        trace("validate", step=2, request=3, duration_ms=2)
        trace("accept", step=2, request=3, lane=1)
        trace("dispatch", kind="click", step=2, instruction=1)
        for r, t in zip(trace.rows, (0, 90, 150, 250, 552, 553, 555)):
            r["ms"] = t
        parts = trace.report()["click_breakdown_ms"]
        self.assertEqual(parts["first_to_winning_request"]["mean"], 100)
        self.assertEqual(parts["winning_request_to_validation"]["mean"], 300)
        self.assertEqual(sum(p["mean"] for p in parts.values()), 555)
        trace.rows[1]["ms"] = 155  # Overlap cannot be split into additive phases.
        self.assertEqual(trace.report()["click_breakdown_ms"], {})

    def test_exclude_review_and_instruction_boundaries(self):
        trace = Trace()
        for step, instruction, ms in [(1, 1, 0), (3, 1, 2000), (4, 1, 2600), (5, 2, 3500)]:
            trace("dispatch", kind="click", step=step, instruction=instruction)
            trace.rows[-1]["ms"] = ms
        result = trace.report()
        self.assertEqual(result["click_pairs"], 1)
        self.assertEqual(result["click_mean_ms"], 600)


@unittest.skipIf(Image is None, "requires Pillow")
class TestClickSettle(unittest.TestCase):
    def setUp(self):
        from specuframe.observation.video_click import ClickSettle
        self.settle = ClickSettle((500, 500), 100)

    def check(self, pts, x=20, age=50):
        pixels = Image.new("L", (140, 304), 0)
        pixels.paste(255, (x, 145, x + 12, 157))
        frame = Frame(metrics=dict(frame_pts_us=pts, frame_age_at_read_ms=age))
        return self.settle.ready(frame, pixels, pixels, elapsed_ms=80)

    def test_only_two_new_stable_frames(self):
        self.assertFalse(self.check(101))
        self.assertFalse(self.check(101))
        self.assertFalse(self.check(102, x=40))
        self.assertTrue(self.check(103, x=40))

    def test_ignore_tap_animation_and_old_pixels(self):
        self.assertFalse(self.check(99))
        self.assertFalse(self.check(100))
        self.assertFalse(self.check(101, x=64))
        self.assertFalse(self.check(102, x=64))
        self.assertFalse(self.check(103, age=120))
        self.assertFalse(self.check(104))
        self.assertTrue(self.check(105))


class TestClickConfig(unittest.TestCase):
    def test_default_and_both_profiles_use_stable_transitions_and_small_updates(self):
        from specuframe.config import Settings

        root = Path(__file__).resolve().parents[1] / "configs"
        for cfg in (Settings(), Settings.load(root / "sf-s1.toml"), Settings.load(root / "sf-s2.toml")):
            self.assertTrue(cfg.device.stable_click_transition)
            self.assertTrue(cfg.device.early_click_settle)


@unittest.skipIf(Image is None, "requires Pillow")
class TestTransitionWait(unittest.IsolatedAsyncioTestCase):
    async def run_window(self, frames, *, stable=True, action="click"):
        from specuframe.candidates import Observation
        from specuframe.config import DeviceConfig
        from specuframe.device.adapter import Android

        clock = 0.0
        source = iter(frames)

        def observation(pts, value, age=20):
            image = Image.new("L", (140, 304), value)
            metrics = dict(click_luma=encode_luma(image), frame_pts_us=pts, frame_age_at_read_ms=age)
            return Observation(pts, 1, Frame(size=image.size, captured_at=clock, metrics=metrics))

        async def observe(step):
            return observation(*next(source, frames[-1]))

        async def sleep(duration):
            nonlocal clock
            clock += duration

        device = SimpleNamespace(
            config=DeviceConfig(early_click_settle=True, stable_click_transition=stable),
            observe=observe,
        )
        check = SimpleNamespace(
            action=dict(action=action, coordinate=[500, 500]),
            current=SimpleNamespace(step_id=1),
            latest=observation(1, 0),
        )
        with patch("specuframe.device.adapter.monotonic", lambda: clock), patch(
            "specuframe.device.adapter.asyncio.sleep", sleep
        ):
            reason = await Android.settle(device, check)
        return reason, round(clock * 1000)

    async def test_transition_needs_distinct_stable_frames(self):
        frames = [(2, 100), (2, 100), (3, 200), (4, 200)]
        self.assertEqual(await self.run_window(frames), ("stable_large", 68))
        self.assertEqual(await self.run_window(frames, stable=False), ("changed", 50))
        self.assertEqual(await self.run_window(frames, action="swipe"), ("changed", 50))

    async def test_stale_frame_cannot_complete_pair(self):
        frames = [(2, 100), (3, 100, 90), (4, 100)]
        self.assertEqual(await self.run_window(frames), ("deadline", 150))

    async def test_motion_or_missing_frames_never_extend_window(self):
        self.assertEqual(await self.run_window([(1, 0)]), ("deadline", 150))
        frames = [(n, 100 + n % 2 * 100) for n in range(2, 30)]
        self.assertEqual(await self.run_window(frames), ("deadline", 150))

    async def test_report_includes_trigger(self):
        from specuframe.action.dispatcher import ready

        async def receipt():
            return dict(state="completed")

        async def settle(check):
            return "stable_large"

        trace = Trace()
        check = SimpleNamespace(action=dict(action="click"), current=SimpleNamespace(step_id=3))
        await ready(SimpleNamespace(settle=settle), check, receipt(), trace)
        self.assertEqual(trace.report()["click_settle_reasons"], {"stable_large": 1})
        self.assertEqual(trace.report()["milliseconds"]["click_settle"]["n"], 1)
