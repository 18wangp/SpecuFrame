"""Helper evidence derived from immutable observations and action records.

This module never contacts the phone. Node labels come from the exact compact
observation used for that action, not a later screen with reused numeric IDs.
"""
import json
import math
import re

from PIL import Image

from .images import image_url


def review_frame(frame):
    """Same visual evidence for current and committed frames, including step zero."""
    blocks = [image_url(frame["screenshot"])]
    if tree := black_screen_tree(frame):
        blocks.append({"type": "text", "text": tree})
    return blocks


def black_screen_tree(frame):
    """Return only the UI tree captured with this black frame, never OCR."""
    tree = frame.get("ui_tree") or {}
    if not tree.get("available") or tree.get("source") not in (None, "ui_tree"):
        return None
    text = tree.get("text")
    if not text or not text.strip():
        return None
    black = (tree.get("race") or {}).get("black_screen")
    if black is None:
        # Tree-only capture lacks the phone's quality flag. Match the body
        # sample and thresholds in PhoneObservation and ObservationQuality.
        with Image.open(frame["screenshot"]["path"]) as image:
            w, h = image.size
            body = image.resize((96, 160), Image.Resampling.NEAREST,
                                box=(.02*w, .08*h, .98*w, .94*h)).convert("RGB")
        # HSV value is the maximum of the three RGB channels.
        dark = sum(body.convert("HSV").getchannel("V").histogram()[:25])
        black = dark >= .985 * body.width * body.height
    return "黑屏截图对应的 UI 树\n" + text if black else None


def _short(text, limit=100):
    text = ' '.join(str(text).split())
    return text if len(text) <= limit else text[:limit] + '…'


def node_target(record):
    args = record['tool_call']['arguments']
    tree = record.get('ui_tree') or {}
    if tree.get('source') != 'ui_tree' or tree.get('screen') != args.get('screen'):
        return None
    lines = tree.get('text', '').splitlines()
    marker = re.compile(r'\[' + str(args['id']) + r'\]')
    for pos, line in enumerate(lines):
        match = marker.search(line)
        if not match:
            continue
        # Several sibling nodes may share a line. Never include the next node.
        label = re.split(r'\+?\[\d+\]', line[match.end():], maxsplit=1)[0].strip()
        # List nodes often have only a scrollability label; use a few immediate
        # children (e.g. 时间、2026、2025、2024) to identify the region.
        children = []
        descendants = []
        indent = len(line) - len(line.lstrip())
        child_indent = None
        for child in lines[pos+1:]:
            if not child.strip():
                continue
            depth = len(child) - len(child.lstrip())
            if depth <= indent:
                break
            if not re.search(r'\[\d+\]', child):
                continue
            if child_indent is None:
                child_indent = depth
            for item in re.finditer(r'\[\d+\]([^\[]*)', child):
                value = item.group(1).strip().rstrip('+').strip()
                plain = re.sub(r'^(按钮|列表)\s*', '', value)
                # Navigation names and implementation IDs do not describe the
                # content of an otherwise anonymous outer scroll container.
                generic = (not plain or plain in {'返回', '搜索', '关闭'}
                           or re.fullmatch(r'可[上下左右]+滑', plain)
                           or re.fullmatch(r'[A-Za-z][A-Za-z_]*_[A-Za-z_]+', plain))
                if not generic:
                    if len(descendants) < 4:
                        descendants.append(_short(value, 24))
                    if depth == child_indent:
                        children.append(_short(value, 24))
                if len(children) >= 4:
                    break
            if len(children) >= 4:
                break
        children = children[:4] or descendants
        if children and args['action'] == 'scroll_node':
            return _short((label + '；' if label else '') + '区域内容：' + '、'.join(children), 140)
        return _short(label) if label else None
    return None


_OCR_LINE = re.compile(r'^V[0-9]+ "(.+)" box=\[([0-9]+),([0-9]+),([0-9]+),([0-9]+)\]$', re.MULTILINE)


def click_text(record):
    """Only a unique OCR box containing the normalized tap. Never guess a nearby target."""
    tree = record.get("ui_tree") or {}
    if tree.get("source") != "ocr":
        return None
    x, y = record["tool_call"]["arguments"]["coordinate"]
    hit = None
    for label, left, top, right, bottom in _OCR_LINE.findall(tree.get("text") or ""):
        if int(left) <= x <= int(right) and int(top) <= y <= int(bottom):
            if hit is not None:
                return None
            hit = label.strip()
    return hit if hit and len(hit) <= 24 else None


def helper_action(record, original_size=None):
    """Readable action, preserving uncertainty; never invent a node coordinate."""
    call = record['tool_call']
    args = call['arguments']
    kind = args['action']
    if kind not in {'tap_node', 'scroll_node'}:
        action = json.dumps(call, ensure_ascii=False)
        if kind == "click" and (label := click_text(record)):
            action += " 点击位置文字（OCR）" + json.dumps(label, ensure_ascii=False)
        return action
    target = node_target(record)
    target_text = f'“{target}”' if target else '目标区域（缓存中无法确定其内容）'
    if kind == 'scroll_node':
        direction = {'up': '上', 'down': '下', 'left': '左', 'right': '右'}[args['direction']]
        return f'尝试向{direction}滚动{target_text}；方向沿用原工具调用。'
    verb = '长按' if args.get('long') else '点击'
    # CachedTapTargets returns physical display pixels, NOT 0..1000 values.
    # Record the physical size at execution time, including reused observations.
    dims = original_size or record.get('device_screen_size')
    if not dims:
        metrics = record.get('screenshot_metrics') or {}
        dims = [metrics.get('original_width'), metrics.get('original_height')]
    point = record.get('coordinate')
    valid = (record.get('implementation') == 'DSH.cached-node-coordinate-tap'
             and record.get('dispatch_started') is True
             and isinstance(point, (list, tuple)) and len(point) == 2
             and isinstance(dims, (list, tuple)) and len(dims) == 2
             and all(type(v) in (int, float) and math.isfinite(v) for v in [*point, *dims])
             and all(v > 0 for v in dims)
             and all(0 <= p <= size for p, size in zip(point, dims)))
    if valid:
        normalized = [round(p / size * 1000) for p, size in zip(point, dims)]
        return f'尝试{verb}{target_text}；已下发的实际坐标为{normalized}（0～1000归一化）。'
    return f'尝试{verb}{target_text}；没有可确认的实际点击坐标。'


def helper_feedback(record, *, general=False):
    """Short dispatch/effect status only; native feedback can contain a tree."""
    if record.get("terminal_rejected"):
        return "候选结束已退回，任务仍在继续。" + record["model_tool_result"]
    if record.get("input_recovery") and record.get("native_tool_text"):
        return _short(record["native_tool_text"], 160)
    if record.get('dispatch_started') is False:
        return '操作未下发；' + _short(record.get('error_code') or record.get('error') or '未执行', 160)
    if record.get('state') == 'failed':
        return '工具报错。' if general else '工具报错，执行结果需结合随后截图判断。'
    text = str(record.get('model_tool_result', ''))
    if ((record.get('click_change') or {}).get('signal') == 'no_visible_change'
            or '内容没有变化' in text or 'no visible change' in text.lower()):
        return '未检测到明显页面变化。' if general else '已尝试操作；未检测到明显页面变化，不代表操作必然失败。'
    if text or record.get('state') == 'completed':
        return '操作已提交。' if general else '操作已提交；结果以随后截图为准。'
    return ''
