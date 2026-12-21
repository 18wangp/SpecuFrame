"""Planner messages: previous plans as text, all unprocessed frames as input."""

import json
import logging

from ..common.protocol import normalize_planning_advice
from ..common.principles import COORDINATE_PROTOCOL

OUTPUT_FIELDS = {"summary", "planning_advice", "feedback"}
FINAL_FIELDS = {"summary", "verdict"}
FINAL_VERDICTS = {"成功", "失败", "无法确定"}

HELPER_ROLE = """你是 Android 手机任务的协助模型，负责全局规划、跟踪进度和纠正偏差。
用户意图和明确要求决定完成条件，相关偏好指导操作。以尽量少的操作满足这些条件，保留用户想要的最终状态。
执行器负责观察和操作手机，可用 open 打开应用，也可点击、长按、滑动、输入、导航和等待。"""
DELEGATED_ROLE = """执行器用 answer 申请结束，用 interact 申请人工协助。你负责审查并撰写给用户的消息。任务已满足时直接答复，仍有必要且可行的操作时建议继续。仅在需要用户本人操作或补充关键信息时转交。
退回时用一句话指出关键操作。答复只包含用户需要的结果、结束时的实际状态与限制。简单任务用一两句话，区分已尝试和已完成。"""
WEB_TOOLS = "普通审阅可用 web_search 搜索外部信息，用 web_fetch 获取网页内容。"
ASYNC_WEB = """普通审阅可附加字段 web_search（{"queries":["搜索词"]}）或 web_fetch（{"url":"网页地址"}），结果在后续审阅中提供。
结束审查和人工求助审查均不联网。"""
REVIEW_FORMAT = """普通审阅只输出一个 JSON 对象，不加代码块。以下字段为字符串，使用用户的语言。
summary：一句话概括目标或关键进度。
planning_advice：用一两句话给出当前最有用的路径或下一步，保留关键约束，通常不超过 60 字。
feedback：新发现的偏差及纠正方向，可选。
无内容的可选字段省略。"""
POST_EXECUTION = """本轮以 Execution has ended. 结尾时，输出 JSON 对象，包含 summary（执行结果）和 verdict（成功、失败或无法确定）。"""


def review_system_prompt(config, *, result_tools=False):
    """One stable prefix per run, including the selected verification protocol."""
    web = config.harness in {"python", "dsh"}
    if config.prompt_profile == "general":
        parts = [HELPER_ROLE]
        if config.verification_mode == "delegate":
            parts.append(DELEGATED_ROLE)
        else:
            parts.append("执行器用 answer 向用户报告结果并结束，用 interact 请求用户接手。")
        parts.append(COORDINATE_PROTOCOL)
        if web:
            parts.append(ASYNC_WEB if config.harness == "python" and config.async_web else WEB_TOOLS)
        if result_tools:
            parts.append("普通审阅用 help 提交。"
                         "以 VERIFY_STOP 结尾的是结束审查或求助审查。每轮只调用一个结果工具，使用用户的语言。")
        else:
            parts.append(REVIEW_FORMAT)
        if config.verification_mode == "off":
            parts.append(POST_EXECUTION)
        system = "\n\n".join(parts)
    else:
        raise ValueError("SpecuFrame uses the general conversation profile")
    if config.verification_mode == "reuse":
        from .verification import VERIFY_FORMAT, review_rules
        system += VERIFY_FORMAT + review_rules(True, general=config.prompt_profile == "general")
    elif config.reuse_finish_context and not result_tools:
        from .verification import FINISH_SWITCH, GENERAL_FINISH_SWITCH
        system += GENERAL_FINISH_SWITCH if config.prompt_profile == "general" else FINISH_SWITCH
    return system


def review_request(observation, *, advice_mode, result_tools=False):
    if observation.get("final"):
        return "最终评估。"
    if result_tools:
        return f"普通审阅。已执行至第{observation['after_step']}步，调用 help。"
    fields = ("summary 和 planning_advice 必填。" if advice_mode == "always"
              else "summary 必填，planning_advice 可选。")
    return f"普通审阅。已执行至第{observation['after_step']}步。{fields}"


def validate_output(data: dict, *, final=False) -> dict:
    if final:
        if not isinstance(data, dict) or set(data) != FINAL_FIELDS:
            raise ValueError("Final review requires exactly summary and verdict")
        if not isinstance(data["summary"], str) or not data["summary"].strip():
            raise ValueError("Final summary must analyze the entire execution process")
        if not isinstance(data["verdict"], str) or data["verdict"] not in FINAL_VERDICTS:
            raise ValueError("Final verdict must be 成功, 失败 or 无法确定")
        return data
    if not isinstance(data, dict) or not set(data) <= OUTPUT_FIELDS or "summary" not in data:
        raise ValueError("Expected summary, with optional planning_advice and feedback")
    if not isinstance(data["summary"], str) or not data["summary"].strip():
        raise ValueError("summary must be a nonempty cumulative summary")
    advice = normalize_planning_advice(data.get("planning_advice", ""))
    feedback = data.get("feedback", "")
    if not isinstance(feedback, str):
        raise ValueError("feedback must be a string")
    # Preserve omission in published plans and the helper's assistant history.
    # Legacy explicit empty strings remain accepted without a format retry.
    return dict(data, planning_advice=advice) if "planning_advice" in data else data


def parse_output(text: str, *, log_context: dict | None = None, final=False) -> dict:
    if not isinstance(text, str):
        raise ValueError("Planner output must be text")
    try:
        data = json.loads(text)
    except json.JSONDecodeError as original_error:
        try:
            repaired, pairs = _repair_unescaped_quotes(
                text, fields=FINAL_FIELDS if final else OUTPUT_FIELDS,
                required_fields=FINAL_FIELDS if final else {"summary"},
            )
            data = validate_output(json.loads(repaired), final=final)
        except ValueError:
            raise original_error from None
        logging.info("Planner JSON repaired %s unescaped quote pair(s) inside string values", pairs)
        logging.info("Planner JSON repair details: %s", json.dumps(dict(
            event="planner_json_repaired", agent="planner", **(log_context or {}),
            quote_pairs=pairs, raw_output=text, repaired_output=repaired,
        ), ensure_ascii=False))
        return data
    return validate_output(data, final=final)


def _repair_unescaped_quotes(text: str, *, fields=OUTPUT_FIELDS, required_fields=None) -> tuple[str, int]:
    """Repair paired inner quotes in this planner's fixed object shape only.

    Keys, delimiters, escapes and all other characters stay unchanged. An inner
    quote pair must have non-whitespace content; otherwise adjacent strings with
    a missing comma could be mistaken for a quoted label. This is a conservative
    fallback, not a general JSON repair parser.
    """
    decoder = json.JSONDecoder()
    characters = list(text)
    position = 0
    pairs = 0

    def skip_space(index):
        while index < len(text) and text[index] in " \t\r\n":
            index += 1
        return index

    def take(token):
        nonlocal position
        position = skip_space(position)
        if position >= len(text) or text[position] != token:
            raise ValueError("Unexpected planner JSON structure")
        position += 1

    def is_string_end(index, in_array):
        index = skip_space(index)
        if index >= len(text):
            return False
        if text[index] == ("]" if in_array else "}"):
            return True
        if text[index] != ",":
            return False
        index = skip_space(index+1)
        if in_array:
            return index < len(text) and text[index] == '"'
        try:
            key, end = decoder.raw_decode(text, index)
        except json.JSONDecodeError:
            return False
        end = skip_space(end)
        # Also stop before unknown keys, so the outer parser can reject them
        # instead of absorbing an unexpected field into this string's content.
        return isinstance(key, str) and end < len(text) and text[end] == ":"

    def read_value(in_array=False):
        nonlocal position, pairs
        take('"')
        inner_start = None
        while position < len(text):
            char = text[position]
            if char == "\\":
                # Skip escaped quotes/backslashes; json.loads checks the escape itself.
                position += 2
                continue
            if char == '"':
                if inner_start is not None:
                    if not text[inner_start+1:position].strip():
                        raise ValueError("Ambiguous empty quote pair or missing separator")
                    characters[inner_start], characters[position] = "“", "”"
                    pairs += 1
                    inner_start = None
                elif is_string_end(position+1, in_array):
                    position += 1
                    return
                else:
                    inner_start = position
            position += 1
        raise ValueError("Unclosed string or unmatched inner quote")

    take("{")
    seen = set()
    while True:
        position = skip_space(position)
        key, position = decoder.raw_decode(text, position)
        if not isinstance(key, str) or key not in fields or key in seen:
            raise ValueError("Unexpected or repeated planner field")
        seen.add(key)
        take(":")
        if key == "planning_advice" and text[skip_space(position):].startswith("["):
            take("[")
            position = skip_space(position)
            if position < len(text) and text[position] != "]":
                while True:
                    read_value(in_array=True)
                    position = skip_space(position)
                    if position < len(text) and text[position] == "]":
                        break
                    take(",")
            take("]")
        else:
            read_value()
        position = skip_space(position)
        if position < len(text) and text[position] == "}":
            take("}")
            break
        take(",")
    required = fields if required_fields is None else required_fields
    if skip_space(position) != len(text) or not required <= seen or not pairs:
        raise ValueError("Incomplete or unexpected planner JSON structure")
    return "".join(characters), pairs


CHAT_REQUEST = """请帮我完成这个手机任务：{task}

我会持续发来手机截图和操作记录。请结合这些信息，总结目前进展，并告诉我接下来怎么做；发现操作有问题时，请指出来。需要外部信息时可以联网查找。

手机操作支持：open 打开应用，click 点击，long_press 长按，swipe 滑动，type 替换输入框文字，key 返回/主页/最近任务，wait 等待，以及结束或请求人工帮助。坐标范围为 0～1000。你提供建议即可，手机操作由这边完成。

为了方便保存你的建议，请在需要的联网操作之后，把每轮最后的回复写成一个 JSON 对象，字段内容使用自然语言，不加 Markdown 代码块：
{{"summary":"截至目前的累计进展和当前情况","planning_advice":"接下来怎么做"}}
字段内容均为字符串，summary 不为空。feedback 为可选字段，仅在有新的纠错信息时加入；否则省略该字段，不输出空字符串。我明确告知这次操作已经结束并请求判断结果时，再按那条消息要求的格式回复。

字段要求：
- summary：概括累计进展和当前状态，保留重要任务信息、未解决的问题，不逐步复述操作轨迹。
- planning_advice：给出接下来要达到的目标、可行路径和完成条件；不输出点击坐标或节点编号，由执行器根据最新观察选择具体控件。
- feedback（可选）：指出新发现的执行偏差、你作为协助模型此前给出的错误建议，或需要纠正当前理解和做法的重要问题。不写泛化提醒、无依据的警告，不重复摘要、规划或已经明确的反馈。没有新的纠错信息时，省略该字段。

共同要求：
- 简洁表达，不重复已有结论。
- 不输出面面俱到的长分支。
"""
