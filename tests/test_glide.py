from pathlib import Path
import unittest
from unittest.mock import Mock, patch

from specuframe.config import DeviceConfig, Settings
from specuframe.device.phone_glide import Glide

try:
    from specuframe.device.direct_device import AppTools
    from specuframe.device.phone_device import PhoneTools
except ModuleNotFoundError as exc:
    if exc.name not in {"PIL", "numpy", "av", "pyvips", "turbojpeg", "orjson"}:
        raise
    AppTools = None


class GlideTests(unittest.TestCase):
    def test_default_and_legacy_profiles(self):
        self.assertEqual(Settings.load(None).device.glide_mode, "f80")
        for mode in ("d", "glide"):
            self.assertEqual(DeviceConfig(swipe_gesture=mode).glide_mode, "d")
        with self.assertRaises(ValueError):
            DeviceConfig(swipe_gesture="typo")

    def test_release_profiles_use_f80(self):
        configs = Path(__file__).resolve().parents[1] / "configs"
        for profile in ("sf-s1.toml", "sf-s2.toml"):
            with self.subTest(profile=profile):
                self.assertEqual(Settings.load(configs / profile).device.swipe_gesture, "f80")

    def test_missing_jar_explains_setup_without_touching_device(self):
        prefix = "specuframe.device.phone_glide"
        with patch(prefix + ".JAR") as jar, patch(prefix + ".subprocess.run") as run:
            jar.is_file.return_value = False
            glide = Glide("adb", "phone")
            self.addCleanup(glide.close)
            with self.assertRaises(FileNotFoundError) as error:
                glide.check()
            self.assertIn("SPECUFRAME_PHONE_DIR/glide/glide.jar", str(error.exception))
            self.assertIn('swipe_gesture = "adb"', str(error.exception))
            run.assert_not_called()

    def client(self, hello, reply, mode="f80"):
        prefix = "specuframe.device.phone_glide"
        jar = patch(prefix + ".JAR")
        run = patch(prefix + ".subprocess.run")
        popen = patch(prefix + ".subprocess.Popen")
        line = patch.object(Glide, "_line", side_effect=[hello, reply])
        for p in (jar, run, popen, line):
            self.addCleanup(p.stop)
        jar.start().is_file.return_value = True
        run.start()
        self.popen = popen.start()
        self.proc = self.popen.return_value
        self.proc.poll.return_value = None
        self.proc.stdin.write.side_effect = len
        line.start()
        client = Glide("adb", "phone", mode=mode)
        self.addCleanup(client.close)
        return client

    def test_f80_single_command_and_timing(self):
        g = self.client(b"READY 2 F80", b"OK 213 320 12 81 21")
        timing = g.swipe([10, 80], [10, 20])
        self.assertTrue(self.popen.call_args.args[0][-1].endswith("Glide F80"))
        self.proc.stdin.write.assert_called_once_with(b"10 80 10 20\n")
        self.assertEqual(timing, dict(move_ms=213, total_ms=320, move_events=12,
                                      coast_ms=81, press_ms=21))

    def test_d_compatibility(self):
        g = self.client(b"READY 1", b"OK 201 303 8", "d")
        self.assertEqual(g.swipe([0, 4], [5, 7]), dict(move_ms=201, total_ms=303, move_events=8))
        self.assertTrue(self.popen.call_args.args[0][-1].endswith("Glide"))

    def test_old_jar_rejected_before_touch(self):
        g = self.client(b"READY 1", b"")
        with self.assertRaisesRegex(RuntimeError, "handshake"):
            g.check()
        self.proc.stdin.write.assert_not_called()

    def test_invalid_brake_never_replayed(self):
        for ack in (b"OK 200 310 7", b"OK 200 310 7 79 20", b"OK 200 310 7 80 19",
                    b"OK 200 310 7 100 20"):
            with self.subTest(ack=ack):
                g = self.client(b"READY 2 F80", ack)
                with self.assertRaises(ValueError):
                    g.swipe([0, 4], [5, 7])
                with self.assertRaises(ConnectionError):
                    g.swipe([0, 4], [5, 7])
                self.proc.stdin.write.assert_called_once()
                self.doCleanups()


@unittest.skipIf(AppTools is None, "Requires the live adapter dependencies")
class SwipeRoutingTests(unittest.TestCase):
    def test_bridge_swipe_and_scroll(self):
        for action in ("swipe", "scroll"):
            phone = PhoneTools(DeviceConfig(), transport=Mock())
            phone.transport.request.side_effect = [{"token": "armed"}, {}]
            phone._glide = Mock()
            phone._glide.swipe.return_value = dict(coast_ms=80, press_ms=20)
            phone._adb_action(dict(action=action, coordinate=[4, 9], coordinate2=[4, 2]),
                              phone._policy.policy(action))
            phone._glide.swipe.assert_called_once_with([4, 9], [4, 2])
            self.assertEqual(phone.last_execution["swipe_gesture"], "f80")
            self.assertEqual(phone.last_execution["gesture_timing"]["press_ms"], 20)

    def test_system_swipe_without_glide(self):
        phone = PhoneTools(DeviceConfig(swipe_gesture="adb"), transport=Mock())
        phone.transport.request.side_effect = [{"token": "armed"}, {}]
        with patch.object(phone, "_shell") as shell:
            phone._adb_action(dict(action="swipe", coordinate=[4, 9], coordinate2=[4, 2]),
                              phone._policy.policy("swipe"))
            shell.assert_called_once_with(["input", "swipe", 4, 9, 4, 2, 400])
        self.assertEqual(phone.last_execution["state"], "completed")

    def test_app_swipe_and_legacy_ack(self):
        for gesture in ("f80", "d", None):
            config = DeviceConfig(swipe_gesture=gesture or "f80")
            phone = AppTools(config, transport=Mock())
            phone._screen_size = (900, 1800)
            reply = dict(native_total_ms=310, state="completed", dispatch_started=True)
            if gesture:
                reply["swipe_gesture"] = gesture
            phone.transport.request.return_value = reply
            with patch("specuframe.device.direct_device.logging.warning") as warning:
                result = phone._execute_action(dict(action="swipe", coordinate=[1, 4], coordinate2=[1, 2]))
            phone.transport.request.assert_called_once()
            payload = phone.transport.request.call_args.kwargs["arguments"]
            self.assertEqual(payload["swipe_gesture"], gesture or "f80")
            self.assertEqual(result["swipe_gesture"], gesture or "d")
            self.assertEqual(warning.called, gesture is None)
