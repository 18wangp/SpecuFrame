"""App-specific observation notes appended to task instructions at runtime."""

YOUKU_PLAYBACK_NOTE = (
    "优酷播放页说明：进入播放页后，截图大概率因应用的截屏限制而显示黑屏，"
    "黑屏不一定表示页面未加载或播放失败。"
)

HONGGUO_HELPER_NOTE = (
    "红果免费短剧的筛选页本身会显示筛选结果，选择条件后可直接在当前页面查看。"
    "复合筛选条件可跨行组合。主题表示剧情方向，设定包括主角类型，受众表示观众偏好。"
)


def with_helper_app_note(instruction: str, *, app_name: str = "", app_name_chn: str = "") -> str:
    """Use task app metadata, not incidental mentions in the user's task."""
    is_hongguo = (app_name.lower() in {"hg", "hongguo", "com.phoenix.read"}
                  or app_name in {"红果", "红果免费短剧"}
                  or app_name_chn in {"红果", "红果免费短剧"})
    if is_hongguo and HONGGUO_HELPER_NOTE not in instruction:
        return instruction + "\n\n" + HONGGUO_HELPER_NOTE
    return instruction


def app_observation_note(instruction: str, *, app_name: str = "", app_name_chn: str = "") -> str:
    is_youku = (app_name.lower() in {"yk", "youku", "com.youku.phone"}
                or "优酷" in app_name_chn)
    return YOUKU_PLAYBACK_NOTE if is_youku and YOUKU_PLAYBACK_NOTE not in instruction else ""


def with_app_observation_note(instruction: str, *, app_name: str = "", app_name_chn: str = "") -> str:
    note = app_observation_note(instruction, app_name=app_name, app_name_chn=app_name_chn)
    return instruction + "\n\n" + note if note else instruction


def task_context(instruction: str, *, user_preferences: str = "", app_note: str = "",
                 operation_preferences: str = "", helper: bool = False) -> str:
    """Render variable context once, outside the cacheable role instructions."""
    parts = ["用户任务\n" + instruction if helper else instruction]
    if user_preferences.strip():
        parts.append("用户偏好\n" + user_preferences.strip())
    if operation_preferences.strip():
        parts.append("操作偏好\n" + operation_preferences.strip())
    notes = app_note.strip()
    if notes:
        parts.append("应用观察说明（仅供解释界面）\n" + notes)
    return "\n\n".join(parts)
