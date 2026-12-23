"""Phone environment for independent validation sessions, outside the agent."""

import re
import time

from .plan import Plan

PROMPT = "system.prompt"
# Restrict these exceptions to the precise dialog activity, never a whole system app.
DIALOGS = {
    "com.miui.securitycenter/com.miui.wakepath.ui.ConfirmStartActivity",
    "com.miui.securitycenter/com.miui.permcenter.permissions.SystemAppPermissionDialogActivity",
    "com.miui.securitycenter/com.miui.permcenter.permissions.PermissionsDialogActivity",
    "android/com.android.internal.app.ResolverActivity",
    "android/com.android.internal.app.ChooserActivity",
    "com.android.systemui/com.android.systemui.media.MediaProjectionPermissionActivity",
}
for package in (
    "com.android.permissioncontroller",
    "com.google.android.permissioncontroller",
    "com.android.packageinstaller",
    "com.google.android.packageinstaller",
):
    for namespace in ("com.android.permissioncontroller", "com.android.packageinstaller", package):
        DIALOGS.add(f"{package}/{namespace}.permission.ui.GrantPermissionsActivity")
DISMISS = {
    "取消",
    "拒绝",
    "不允许",
    "不再允许",
    "暂不",
    "暂不允许",
    "暂不开启",
    "以后再说",
    "稍后",
    "下次再说",
    "知道了",
    "我知道了",
    "返回",
    "关闭",
    "不用了",
    "cancel",
    "deny",
    "don't allow",
    "not now",
    "no thanks",
}


def classify(window):
    m = re.search(r"mCurrentFocus=Window\{\S+ u0 ([^}]+)\}", window)
    if not m:
        return None
    package, sep, activity = m[1].partition("/")
    if not sep:
        return None
    if activity.startswith("."):
        activity = package + activity
    if package + "/" + activity in DIALOGS:
        return PROMPT
    return package


def dialog_action(action, label):
    if action.get("action") == "system_button":
        return action.get("button") == "Back"
    return action.get("action") == "click" and label.strip().lower() in DISMISS


def recent_ids(text):
    """Android dumpsys on this Xiaomi. Ignore nested activity IDs and other users."""
    if not re.search(r"\bRecent #\d+:", text):
        raise RuntimeError("Cannot read Recent tasks")
    tasks = []
    parts = re.split(r"(?m)^\s*\*?\s*Recent #\d+:\s*", text)[1:]
    if not parts:
        raise RuntimeError("Recent tasks missing from dump")
    for part in parts:
        head = part.splitlines()[0]
        typ = re.search(r"\btype=(\w+)", head)
        if not typ:
            raise RuntimeError("Unexpected recent task type")
        if typ[1] != "standard":
            continue
        user = re.search(r"\buserId=(\d+)\b", part)
        task = re.search(r"\btaskId=(\d+)\b", part)
        header = re.search(r"#(\d+)\b", head)
        if not user or not task or (header and header[1] != task[1]):
            raise RuntimeError("Unexpected recent task format")
        if user[1] == "0":
            tasks.append(task[1])
    return list(dict.fromkeys(tasks))


class PhoneEnvironmentError(RuntimeError):
    """Cannot establish a known foreground or safely change the test environment."""


class Phone:
    """Explicit ADB setup/cleanup. All access uses the active adapter's serial."""

    def __init__(self, adapter, plan: Plan):
        self.adapter, self.plan = adapter, plan
        self.targets = set()

    def shell(self, *args):
        return self.adapter.phone._shell(args, timeout=8).stdout.strip()

    def focus(self):
        for _ in range(3):
            out = self.adapter.phone._run(
                ["shell", "dumpsys window | grep mCurrentFocus=Window || true"], timeout=6
            ).stdout
            current = classify(out)
            if current:
                return current
            time.sleep(0.1)
        raise PhoneEnvironmentError("unknown_foreground")

    def in_scope(self, active):
        if not (self.plan.guard and self.plan.restrict_apps):
            return True
        if active == PROMPT:
            return self.plan.dialogs != "stop"
        return active == self.plan.home_package or active in self.targets

    def prepare(self, sample):
        self.targets = set()
        if self.plan.guard and self.plan.restrict_apps:
            app = sample.get("package") or sample.get("app_name_CHN") or sample.get("app_name")
            if not app:
                raise PhoneEnvironmentError("missing_target_app")
            for name in [app, *sample.get("allowed_packages", [])]:
                package = self.adapter.phone.resolve_open(name)
                if not package:
                    raise PhoneEnvironmentError("target_missing_or_ambiguous")
                self.targets.add(package)
        if self.plan.reset == "none":
            if self.targets and not self.in_scope(self.focus()):
                raise PhoneEnvironmentError("unexpected_initial_foreground")
            return 0
        home = self.plan.home_package
        if self.shell("am", "get-current-user") != "0" or (
            self.targets and not self.in_scope(self.focus())
        ):
            raise PhoneEnvironmentError("unexpected_foreground_before_reset")
        self.home()
        if self.plan.reset != "recents":
            return 0
        ids = recent_ids(self.shell("dumpsys", "activity", "recents"))
        for task_id in ids:
            if self.focus() != home:
                raise PhoneEnvironmentError("foreground_changed_during_reset")
            self.shell("am", "stack", "remove", task_id)
        if self.focus() != home or recent_ids(self.shell("dumpsys", "activity", "recents")):
            raise PhoneEnvironmentError("reset_incomplete")
        return len(ids)

    def home(self):
        self.shell("input", "keyevent", "KEYCODE_HOME")
        for _ in range(5):
            time.sleep(0.2)
            if self.focus() == self.plan.home_package:
                return
        raise PhoneEnvironmentError("home_unavailable")

    def finish(self):
        if self.plan.reset == "none":
            return
        active = self.focus()
        if not self.in_scope(active):
            raise PhoneEnvironmentError("unexpected_foreground_after_run")
        if active != self.plan.home_package:
            self.home()
