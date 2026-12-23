import unittest
from unittest.mock import Mock

from specuframe.common.tool_schema import to_device_call
from specuframe.config import DeviceConfig
from specuframe.device.launchers import LauncherCatalog

try:
    from specuframe.device.phone_device import PhoneTools
except ModuleNotFoundError as exc:
    if exc.name not in {"PIL", "numpy", "av", "pyvips", "turbojpeg", "orjson"}:
        raise
    PhoneTools = None


class LauncherTests(unittest.TestCase):
    def test_alias_must_point_to_an_available_package(self):
        apps = LauncherCatalog([["com.kugou.android", "酷狗音乐"]])
        for name in ("酷狗", "酷狗音乐", " 酷狗 ", "com.kugou.android"):
            with self.subTest(name=name):
                self.assertEqual(apps.resolve(name), "com.kugou.android")
        self.assertIsNone(apps.resolve("网易云"))
        self.assertIsNone(apps.resolve("酷"))
        self.assertEqual(apps.prompt, "\n\n设备可启动应用：酷狗音乐")

    def test_real_labels_take_priority_and_ambiguity_is_preserved(self):
        rows = [["com.kugou.android", "酷狗音乐"], ["example.one", "酷狗"]]
        self.assertEqual(LauncherCatalog(rows).resolve("酷狗"), "example.one")
        rows.append(["example.two", "酷狗"])
        self.assertEqual(LauncherCatalog(rows).resolve("酷狗"), "")
        self.assertEqual(LauncherCatalog(rows).resolve("com.kugou.android"), "com.kugou.android")

    def test_multiple_packages_for_alias_and_duplicate_entries(self):
        apps = LauncherCatalog()
        installed = {"com.sankuai.meituan.takeoutnew", "com.sankuai.meituan"}
        self.assertEqual(apps.resolve("美团外卖", installed=installed), "")
        self.assertEqual(apps.resolve("豆包", installed={"com.larus.nova"}), "com.larus.nova")


@unittest.skipUnless(PhoneTools, "Install live dependencies for device tests")
class OpenTests(unittest.TestCase):
    def setUp(self):
        self.phone = PhoneTools(DeviceConfig(), transport=Mock())
        self.phone._installed = {"com.kugou.android"}
        self.phone._shell = Mock()
        self.phone.transport.execute.return_value = dict(
            state="completed", dispatch_started=True, native_total_ms=1
        )

    def test_guard_and_dispatch_agree_without_launcher_inventory_or_extra_adb(self):
        args = to_device_call({"name": "open", "arguments": {"app": "酷狗"}})["arguments"]
        expected = self.phone.resolve_open(args["text"])
        self.assertEqual(expected, "com.kugou.android")
        self.phone.execute(args)
        self.assertEqual(self.phone.transport.execute.call_args.args[1]["package"], expected)
        self.phone._shell.assert_not_called()

    def test_known_alias_refreshes_after_install_only_once(self):
        self.phone._shell.return_value.stdout = "package:com.netease.cloudmusic\n"
        self.assertEqual(self.phone.resolve_open("网易云"), "com.netease.cloudmusic")
        self.phone.execute({"action": "open", "text": "网易云"})
        self.phone._shell.assert_called_once_with(["pm", "list", "packages"])

    def test_launcher_only_lookup_never_requests_adb(self):
        self.phone._installed = None
        self.phone.launchers = LauncherCatalog([["com.youku.phone", "优酷视频"]])
        self.assertEqual(self.phone.resolve_open("优酷"), "com.youku.phone")
        self.assertIsNone(self.phone.resolve_open("网易云"))
        self.phone._shell.assert_not_called()

    def test_unknown_and_ambiguous_inputs_do_not_dispatch(self):
        self.phone._installed.update({"example.one", "example.two"})
        self.phone.launchers = LauncherCatalog([["example.one", "音乐"], ["example.two", "音乐"]])
        for name, code in (("音乐", "APP_AMBIGUOUS"), ("未知名称", "APP_NOT_FOUND")):
            result = self.phone.execute({"action": "open", "text": name})
            self.assertEqual(result["error_code"], code)
            self.assertFalse(result["dispatch_started"])
        self.phone.transport.execute.assert_not_called()
        self.phone._shell.assert_not_called()
