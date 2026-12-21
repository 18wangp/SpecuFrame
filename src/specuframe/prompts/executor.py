"""Stage 2 role, coordinate protocol and observation formatting."""

from ..common.images import image_url

EXECUTOR_ROLE = "你是 Android 手机执行器，负责操作手机并核实任务结果。"
GENERAL_HELP = "以用户任务和明确偏好为准，结合最新观察和 Help 提供的建议自主决策。"
GENERAL_ACTIONS = "每步只调用一个工具。屏幕坐标从左上角 [0,0] 到右下角 [1000,1000]。"
VIDEO_OCR_GUIDANCE = "截图可附 OCR 文本。V 编号是文本标签，box 为截图上 0–1000 归一化的 [左,上,右,下]。"


def system_prompt(enable_planner):
    role = EXECUTOR_ROLE
    if enable_planner:
        role += "\n" + GENERAL_HELP
    return role + "\n\n" + GENERAL_ACTIONS


def observation_parts(screenshot, text, ui_tree=None):
    parts = [{"type": "text", "text": text}, image_url(screenshot)]
    if ui_tree is not None:
        label = (
            "OCR for this step"
            if ui_tree.get("source") == "ocr"
            else (
                "Text observation for this step"
                if ui_tree.get("source") == "image_only"
                else "UI tree for this step"
            )
        )
        parts.append({"type": "text", "text": label + ":\n" + ui_tree["text"]})
    return parts
