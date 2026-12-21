"""DSH system sections, runtime-context and durable time-context (active profile)."""

import datetime
import json
from pathlib import Path
from zoneinfo import ZoneInfo


def system_text(persona):
    sections = json.loads(
        (Path(__file__).parent / "vendor/system_sections.json").read_text()
    )
    return "\n\n".join(
        persona if s["type"] == "helper_persona" else s["text"] for s in sections
    )


def runtime_text(root):
    directory = json.dumps(str(root.resolve()), ensure_ascii=False)
    return (
        "<system-reminder>\nThe following information describes your current session:\n\n"
        f"Current working directory: {directory}.\n\n"
        "Current DSH file policy: workspace-write. Any available operation enforced by the DSH file sandbox may modify files under the session workspace: "
        f"{directory}. Some platform temporary areas may also be writable.\n\n"
        "Approval prompts are enabled in this session: operations that require approval may ask through the configured answerers; without an available answerer, the request fails closed.\n"
        "</system-reminder>"
    )


def clock_text(now, turn, step, previous, *, general=False):
    stamp = (
        datetime.datetime.fromtimestamp(now, ZoneInfo("Asia/Shanghai")).isoformat(
            timespec="seconds"
        )
        + "[Asia/Shanghai]"
    )
    elapsed = "unavailable"
    if previous is not None:
        s = max(0, int(now - previous))
        parts = []
        for n, label in ((86400, "d"), (3600, "h"), (60, "m")):
            value, s = divmod(s, n)
            if value:
                parts.append(str(value) + label)
        parts.append(str(s) + "s")
        elapsed = " ".join(parts)
    if general:
        return f"当前时间 {stamp}" + (f"\n间隔 {elapsed}" if previous is not None else "")
    baseline = "model-visible message" if step == 1 else "step context"
    return (
        f"<system-reminder>\nTime sampled while preparing turn {turn}, step {step}: {stamp}\n"
        "Browser time zone for this request: Asia/Shanghai. Interpret otherwise-unqualified dates and times in this zone.\n"
        f"Elapsed since the preceding {baseline}: {elapsed}.\n</system-reminder>"
    )
