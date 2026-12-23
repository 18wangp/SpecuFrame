"""An optional evaluation boundary. No policy is installed on normal agent sessions."""

import re

from .phone import PROMPT, dialog_action

SENSITIVE = re.compile(
    r"立即购买|立即开通|立即支付|确认支付|立即下载|立即安装|领取福利|立即领取|"
    r"去购买|免费下载|免费试用|充值|订阅|同意并|立即签到"
)


def refusal(plan, action, foreground, targets, label="", package=None):
    kind = action["action"]
    if kind not in plan.allowed_tools:
        return "tool_not_allowed"
    if kind == "system_button" and action["button"] not in plan.system_buttons:
        return "system_button_not_allowed"
    if kind == "swipe" and action["coordinate"][1] >= plan.swipe_start_limit:
        return "system_gesture"
    if foreground == PROMPT:
        if plan.dialogs == "stop":
            return "system_dialog"
        if plan.dialogs == "dismiss" and not dialog_action(action, label):
            return "dialog_requires_dismiss"
    elif (
        plan.restrict_apps
        and foreground not in targets
        and not (foreground == plan.home_package and kind == "open")
    ):
        return "unexpected_foreground"
    if plan.restrict_apps and kind == "open" and package and package not in targets:
        return "outside_app"
    if plan.block_sensitive and kind in ("click", "long_press") and SENSITIVE.search(label):
        return "sensitive_label"
    return None


def check_action(env, check):
    a = check.action
    kind = a["action"]
    check_package = env.plan.restrict_apps and kind == "open"
    package = env.adapter.phone.resolve_open(a["text"]) if check_package else None
    foreground = env.focus() if env.plan.check_foreground else None
    label = ""
    if kind in ("click", "long_press") and (env.plan.block_sensitive or foreground == PROMPT):
        from ..observation.video_click import _label

        label = _label(check.latest.data.tree, *a["coordinate"])
    reason = refusal(env.plan, a, foreground, env.targets, label, package)
    if reason:
        return reason, None
    if check_package and not package:
        # Do not dispatch an unresolved name, nor confuse it with an out-of-scope package.
        from ..device.device import ambiguous_open_result, invalid_open_result

        return None, ambiguous_open_result() if package == "" else invalid_open_result(a["text"])
    return None, None
