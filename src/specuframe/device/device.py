"""ADB operations adapted from mobile_use, without host shell interpolation."""

import base64
from io import BytesIO
import re
import shlex
import subprocess
import time

from PIL import Image

from .packages import NAME_PACKAGE_DICT, normalize_package_name


def invalid_open_result(app):
    """Package resolution failed before any dispatch; reuse the current observation."""
    message = (f"Open not sent: no installed app matched {str(app)[:160]!r}. "
               "Use an installed app name (for example 腾讯视频 or 爱奇艺) or its package ID. "
               "Correct the open argument using the same observation.")
    return dict(state='failed', dispatch_started=False, observation_required=False,
                error_code='APP_NOT_FOUND', error=message, native_tool_text=message,
                action_latency_ms=0,
                page_wait=dict(reason='not_dispatched', native_wait_ms=0))


def ambiguous_open_result():
    result = invalid_open_result("")
    message = "Open not sent: multiple apps share this name. Specify an exact package ID."
    result.update(error_code="APP_AMBIGUOUS", error=message, native_tool_text=message)
    return result


class AdbTools:
    def __init__(self, adb_path: str, device: str | None = None, *, runner=subprocess.run, sleep=time.sleep,
                 clock=time.monotonic, page_waiter=None):
        self.adb_path, self.device = adb_path, device
        self._runner, self._sleep = runner, sleep
        self._screen_size = None
        self._clock, self.page_waiter = clock, page_waiter
        self.last_execution = {}

    def _run(self, args, *, binary=False, include_device=True, timeout=30):
        command = [self.adb_path]
        if include_device and self.device:
            command += ["-s", self.device]
        result = self._runner(command + list(args), capture_output=True, text=not binary, timeout=timeout, check=False)
        if result.returncode:
            detail = result.stderr or result.stdout or ""
            if isinstance(detail, bytes):
                detail = detail.decode(errors="replace")
            raise RuntimeError(f"ADB command failed ({result.returncode}): {detail.strip()[:500]}")
        return result

    def _shell(self, args, *, timeout=30):
        # adb shell itself joins arguments for the remote shell; quote that layer too.
        return self._run(["shell", shlex.join([str(arg) for arg in args])], timeout=timeout)

    def _perform(self, action, dispatch, *, readiness=None):
        """Each tool owns its observation policy; the agent never waits again."""
        if self.page_waiter is None:
            raise RuntimeError("Configure the phone event observer before dispatching actions")
        self.last_execution = {}
        policy = self.page_waiter.policy(action)
        # DSH open() takes its event baseline AFTER reaching the foreground;
        # ordinary after() takes it before the action.
        marker = None if readiness else self.page_waiter.arm()
        start = self._clock()
        self.last_execution["dispatch_started"] = True
        try:
            dispatch()
        finally:
            self.last_execution["action_latency_ms"] = (self._clock() - start) * 1000
        try:
            ready = readiness() if readiness else None
            if ready is not None:
                self.last_execution["readiness"] = ready
            if ready is not None and not ready["matched"]:
                result = dict(mode="accessibility_events", reason="foreground_timeout", policy=action)
            else:
                if marker is None:
                    marker = self.page_waiter.arm()
                result = self.page_waiter.wait(marker, policy)
            self.last_execution["page_wait"] = result
        except Exception as exc:
            self.last_execution["page_wait"] = dict(mode="accessibility_events", reason="error", error=str(exc))
            raise  # Never replay an action after observation fails.
        return dict(self.last_execution)

    @staticmethod
    def resumed_package(text):
        # topResumedActivity is preferable on multi-window Android versions.
        for label in ("topResumedActivity", "mResumedActivity", "ResumedActivity"):
            match = re.search(r"\b" + label + r"\s*[:=][^\n]*?\s([\w.]+)/[^\s}]+", text)
            if match:
                return match.group(1)
        return None

    def _wait_foreground(self, package, timeout=6.0):
        start = self._clock()
        deadline = start + timeout
        current = None
        polls = 0
        while self._clock() < deadline:
            try:
                text = self._shell(["dumpsys", "activity", "activities"],
                                   timeout=max(.001, deadline - self._clock())).stdout
            except subprocess.TimeoutExpired:
                break
            polls += 1
            current = self.resumed_package(text)
            if current == package:
                break
            left = deadline - self._clock()
            if left > 0:
                self._sleep(min(.15, left))
        return dict(kind="foreground_package", target=package, observed=current,
                    matched=current == package, polls=polls,
                    elapsed_ms=(self._clock() - start) * 1000)

    def preflight(self):
        text = self._run(["devices"], include_device=False).stdout
        online = [fields[0] for line in text.splitlines()[1:] if len(fields := line.split()) >= 2 and fields[1] == "device"]
        if self.device:
            if self.device not in online:
                raise RuntimeError(f"Configured device is not online: {self.device}")
        elif len(online) == 1:
            self.device = online[0]
        else:
            raise RuntimeError("Configure one device explicitly when zero or multiple ADB devices are online")

    def screenshot(self) -> bytes:
        content = self._run(["exec-out", "screencap", "-p"], binary=True).stdout
        with Image.open(BytesIO(content)) as image:
            image.verify()
            self._screen_size = image.size
        return content

    @property
    def screen_size(self) -> tuple[int, int]:
        """Dimensions of the last device frame, refreshed for every screenshot."""
        if self._screen_size is None:
            raise RuntimeError("Capture a screenshot before mapping device coordinates")
        return self._screen_size

    def reset(self, wait_seconds: float = 1):
        """Return Home and remove recent tasks, retaining app data and logins."""
        self.preflight()
        home = ["input", "keyevent", "KEYCODE_HOME"]
        self._shell(home)
        recents = self._shell(["dumpsys", "activity", "recents"]).stdout
        task_ids = dict.fromkeys(re.findall(r"(?:\bid|\btaskId)=(\d+)", recents))
        for task_id in task_ids:
            self._shell(["am", "stack", "remove", task_id])
        self._shell(home)
        if wait_seconds:
            self._sleep(wait_seconds)

    def type_text(self, text):
        return self._perform("type", lambda: self._type_text(text))

    def _type_text(self, text, *, replace=False):
        keyboard = "com.android.adbkeyboard/.AdbIME"
        previous = self._shell(["settings", "get", "secure", "default_input_method"]).stdout.strip()
        enabled = set(self._shell(["ime", "list", "-s"]).stdout.splitlines())
        encoded = base64.b64encode(text.encode("utf-8")).decode("ascii")
        try:
            self._shell(["ime", "enable", keyboard])
            self._shell(["ime", "set", keyboard])
            self._sleep(0.8)
            if replace:
                self.last_execution["input_phase"] = "clear_started"
                start = self._clock()
                self._shell(["am", "broadcast", "-a", "ADB_CLEAR_TEXT"])
                self.last_execution["clear_command_ms"] = (self._clock()-start)*1000
                self.last_execution["input_phase"] = "clear_command_completed"
            self.last_execution["input_phase"] = "write_started"
            start = self._clock()
            self._shell(["am", "broadcast", "-a", "ADB_INPUT_B64", "--es", "msg", encoded])
            self.last_execution["write_command_ms"] = (self._clock()-start)*1000
            self.last_execution["input_phase"] = "write_command_completed"
            self.last_execution["text_verification"] = "screenshot_required"
            self._sleep(0.2)
        finally:
            if previous and previous != "null" and previous != keyboard:
                self._shell(["ime", "set", previous])
            if keyboard not in enabled and previous != keyboard:
                self._shell(["ime", "disable", keyboard])

    def open_app(self, app):
        output = self._shell(["pm", "list", "packages"]).stdout
        installed = {line[len("package:"):].strip() for line in output.splitlines() if line.startswith("package:")}
        candidates = [app] if app in installed else NAME_PACKAGE_DICT.get(normalize_package_name(app), [])
        package = next((p for p in candidates if p in installed), None)
        if package is None:
            self.last_execution = invalid_open_result(app)
            return dict(self.last_execution)
        def launch():
            output = self._shell(["monkey", "-p", package, "-c", "android.intent.category.LAUNCHER", "1"]).stdout
            if "No activities found" in output or "monkey aborted" in output.lower():
                raise RuntimeError(f"Could not launch {package}: {output.strip()[:500]}")
        return self._perform("open", launch, readiness=lambda: self._wait_foreground(package))

    def click(self, coordinate):
        return self._perform("click", lambda: self._shell(["input", "tap", *coordinate]))

    def long_press(self, coordinate, seconds=0.8):
        return self._perform("long_press", lambda: self._shell(
            ["input", "swipe", *coordinate, *coordinate, round(seconds * 1000)]))

    def swipe(self, start, end, *, action="swipe"):
        return self._perform(action, lambda: self._shell(["input", "swipe", *start, *end, 800]))

    def system_button(self, button):
        key = {"Back": "KEYCODE_BACK", "Home": "KEYCODE_HOME", "Menu": "KEYCODE_APP_SWITCH"}[button]
        return self._perform("system_button", lambda: self._shell(["input", "keyevent", key]))

    def execute(self, args: dict):
        self.last_execution = {}
        action = args["action"]
        if action == "click":
            return self.click(args["coordinate"])
        elif action == "long_press":
            return self.long_press(args["coordinate"], args.get("time", 0.8))
        elif action in {"swipe", "scroll"}:
            return self.swipe(args["coordinate"], args["coordinate2"], action=action)
        elif action == "type":
            return self.type_text(args["text"])
        elif action == "system_button":
            return self.system_button(args["button"])
        elif action == "wait":
            start = self._clock()
            self._sleep(args.get("time", 0.8))
            self.last_execution = dict(action_latency_ms=(self._clock() - start) * 1000,
                                       page_wait=dict(mode="explicit_wait", reason="skipped"))
            return dict(self.last_execution)
        elif action == "open":
            return self.open_app(args["text"])
        else:
            raise ValueError(f"Unsupported device action: {action}")
