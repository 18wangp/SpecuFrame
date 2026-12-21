"""Prompt settings and the coordinate convention used in Helper observations."""

COORDINATE_PROTOCOL = "屏幕坐标采用归一化的 [x,y]，左上角为 [0,0]，右下角为 [1000,1000]。"


def validate_prompt_settings(profile: str, preferences: str) -> None:
    if profile not in ("classic", "general"):
        raise ValueError("prompt_profile must be classic or general")
    if not isinstance(preferences, str):
        raise ValueError("user_preferences must be a string")
