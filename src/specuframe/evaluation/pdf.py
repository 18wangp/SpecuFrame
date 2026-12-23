"""Offline PDF rendering. Only escaped text and local, generated frame names are used."""

from html import escape
from pathlib import Path
from tempfile import NamedTemporaryFile

STYLE = """
@page {size: 1440px 1250px; margin: 38px 46px}
* {box-sizing:border-box}
body {margin:0; color:#193347; font:19px/1.52 "Noto Sans CJK SC",sans-serif; overflow-wrap:anywhere}
section + section {break-before:page}
header {border-bottom:2px solid #117c77; color:#04655f; font-weight:bold; padding-bottom:10px;
        letter-spacing:1px; display:flex; justify-content:space-between}
h1 {font-size:35px;margin:20px 0 12px}
h2 {font-size:25px;margin:14px 0}
p {margin:8px 0; white-space:pre-wrap}
.grid,.numbers {display:grid;grid-template-columns:repeat(4,1fr);gap:14px;margin:14px 0}
article {border-radius:10px;background:#f1f5f8;padding:13px;min-width:0;break-inside:avoid}
.numbers article {background:#e2f3ef;color:#075852}
.numbers b {display:block;font-size:29px}
small {font-size:16px;color:#526677}
b,a {color:#056964}
.shot {position:relative;height:610px;margin:9px auto;background:#e4ebf1}
img,svg {position:absolute;top:0;left:0;width:100%;height:100%}
img {object-fit:contain}
.shot:has(img) {width:max-content;max-width:100%;height:auto}
.shot img {position:static;width:auto;max-width:100%;height:auto;max-height:610px;display:block}
.note,.hint,.reply {padding:8px 14px;background:#ebf6f3;border-left:4px solid #117c77;font-size:17px}
.hint {background:#fff4df;border-color:#de8e35}
.reply {background:#eef3fa;border-color:#4c78aa}
table {border-collapse:collapse;width:100%;font-size:17px}
th {background:#233f54;color:white;text-align:left}
th,td {padding:10px;border-bottom:1px solid #d7e1e9}
tr {break-inside:avoid} tr:nth-child(even) {background:#f3f7fa}
.muted {color:#526677}
"""
LABEL = dict(
    completed="正常结束",
    policy_blocked="策略拦截",
    handoff="请求接手",
    step_limit="步数上限",
    timeout="超时",
    device_error="设备异常",
    environment_error="环境异常",
    runtime_error="运行异常",
    model_error="模型异常",
    interrupted="中断",
)
GRADE = {"pass": "通过", "partial": "部分", "fail": "未通过"}


def show(value):
    return "—" if value is None else escape(str(value))


def shot(folder, d):
    n, frame = d["step"], d["input"]
    base = []
    if type(frame) is int:
        base.append(folder / "evidence" / str(frame))
    if type(n) is int:
        base += [folder / f"source_step_{n}", folder / f"step_{n}"]
    for stem in base:
        for ext in (".jpg", ".png"):
            file = stem.with_suffix(ext)
            if file.is_file() and file.resolve().is_relative_to(folder):
                return f'<div class="shot"><img src="{file.as_uri()}">{marker(d["action"])}</div>'
    return '<div class="shot">无截图</div>'


def marker(action):
    if "coordinate" not in action:
        return ""
    x, y = (float(c) / 10 for c in action["coordinate"])
    shape = ""
    if "coordinate2" in action:
        u, v = (float(c) / 10 for c in action["coordinate2"])
        shape = (
            f'<line x1="{x}%" y1="{y}%" x2="{u}%" y2="{v}%" stroke="white" stroke-width="7"/>'
            f'<line x1="{x}%" y1="{y}%" x2="{u}%" y2="{v}%" stroke="#eb4336" stroke-width="4"/>'
            f'<circle cx="{u}%" cy="{v}%" r="6" fill="#eb4336"/>'
        )
    return (
        f'<svg>{shape}<circle cx="{x}%" cy="{y}%" r="10" stroke="white" stroke-width="6" fill="none"/>'
        f'<circle cx="{x}%" cy="{y}%" r="10" stroke="#e63027" stroke-width="3" fill="none"/></svg>'
    )


def grade(row):
    return " / ".join(
        GRADE.get(row["review"].get(k), "待评")
        + ("*" if row["grade_sources"].get(k) not in (None, "manual") else "")
        for k in ("goal", "handling", "answer")
    )


def content(root, summary, runs):
    yield f'<!DOCTYPE html><html lang="zh-CN"><meta charset="utf-8"><style>{STYLE}</style><body>'
    all_runs, ok = summary["all_attempts"], summary["finished"]
    head = "SPECUFRAME　 /　 " + ("模拟验证" if summary["metadata"].get("simulate") else "设备评测")
    yield f'<section id="top"><header>{head}<span>评测结果</span></header><h1>任务与处理结果</h1>'
    yield '<div class="numbers">'
    for label, value in [
        ("任务 / 尝试", f'{all_runs["tasks"]} / {all_runs["attempts"]}'),
        ("结束轮次 / 全部尝试", f'{ok["attempts"]} / {all_runs["attempts"]}'),
        ("采纳步骤 / 下发动作", f'{ok["steps"]} / {ok["sent"]}'),
        ("相邻点击平均间隔", f'{show(ok["click_ms"]["mean"])} ms'),
    ]:
        yield f"<article>{label}<b>{value}</b></article>"
    yield "</div>"
    yield (
        '<p class="muted">结束轮次含正常结束、请求接手和步数上限。动作与时延按结束轮次统计。'
        "三项评审依次为目标完成度、系统处理、答复准确性。* 代表规则判定，未评样本不计入通过率。</p>"
    )
    yield "<p>" + "　　".join(
        f'{name}通过 {ok[k]["counts"].get("pass",0)} / {ok[k]["reviewed"]} 已评'
        for k, name in (("goal", "目标"), ("handling", "处理"), ("answer", "答复"))
    ) + "</p>"
    yield (
        "<table><thead><tr><th>任务 / 序号</th><th>运行状态</th><th>步数 / 下发</th>"
        '<th>耗时</th><th>三项评审</th><th style="width:34%">评语或中断原因</th></tr></thead>'
    )
    for i, r in enumerate(runs, 1):
        note = r["review"].get("notes") or r["guard"] or r["error"] or "—"
        if r["cleanup_error"]:
            note += " · 清理异常 " + r["cleanup_error"]
        if r["frame_errors"] or r["recording_error"]:
            note += " · 证据导出不完整"
        timing = f'{r["elapsed"]:.2f} s' if r["elapsed"] is not None else "—"
        yield (
            f'<tr><td><a href="#run{i}">{i:02d}　{show(r["task"])}</a></td>'
            f'<td>{show(LABEL.get(r["status"], r["status"]))}</td><td>{r["steps"]} / {r["sent"]}</td>'
            f"<td>{timing}</td><td>{grade(r)}</td><td>{show(note)}</td></tr>"
        )
    lengths = "、".join(f"{n} 次共 {v} 段" for n, v in sorted(ok["click_lengths"].items())) or "无"
    yield (
        "</table><h2>执行行为</h2>"
        f'<p>候选请求 {ok["requests"]}　等待 {ok["waits"]}　答复及接手提议 {ok["terminal"]}　'
        f'重复提醒 {ok["repeat_hints"]} 步　循环提醒 {ok["cycle_hints"]} 步</p>'
        f'<p>相邻点击 {ok["click_ms"]["n"]} 对，P50 为 {show(ok["click_ms"]["p50"])} ms。'
        f"同位置连点　{lengths}。坐标相近不代表目标相同。</p>"
        '<p class="muted">红圈为动作起点，滑动终点用实心点标出。图片优先使用候选输入帧，缺失时显示已归档步骤图。</p></section>'
    )
    for i, run in enumerate(runs, 1):
        folder = root / run["session"]
        for start in range(0, max(1, run["steps"]), 4):
            chunk = run["details"][start : start + 4]
            anchor = f'id="run{i}"' if not start else ""
            yield (
                f'<section {anchor}><header>{head}　 /　 {i:02d}　{show(run["task"])}　'
                f'{show(run["session"][:8])}<a href="#top">返回评估表 ↑</a></header>'
                f'<h2>{show(run["instruction"])}</h2><div class="grid">'
            )
            for d in chunk:
                action = d["action"]
                args = " → ".join(show(v) for k, v in action.items() if k != "action")
                yield (
                    f'<article><b>STEP {d["step"]:02d}　{show(d["tool"])}</b>'
                    f'　<small>第 {show(d["rank"])} 次获选</small>{shot(folder,d)}'
                    f'<div>{args}</div><small>输入帧 {show(d["input"])} → 参照帧 {show(d["reference"])}'
                    f'<br>决策 {show(d["decision_ms"])} ms　{show(d["state"])}</small></article>'
                )
            yield "</div>"
            for d in chunk:
                for k, cls, name in (
                    ("help", "note", "Help"),
                    ("hint", "hint", "操作提醒"),
                    ("error", "hint", "回执"),
                ):
                    if d[k]:
                        yield f'<p class="{cls}"><b>第 {d["step"]} 步 · {name}　</b>{show(d[k])}</p>'
            if start + 4 >= run["steps"]:
                yield (
                    f'<p class="reply"><b>系统回复　</b>{show(run["reply"] or "—")}</p>'
                    f'<p><b>{grade(run)}　</b>{show(run["review"].get("notes",""))}</p>'
                )
            yield "</section>"
    yield "</body></html>"


def render(root, summary, runs, output):
    try:
        from playwright.sync_api import sync_playwright
    except ImportError as e:
        raise RuntimeError("Install specuframe[pdf] and run playwright install chromium") from e
    with NamedTemporaryFile("w", suffix=".html", encoding="utf-8", dir=output.parent) as tmp:
        tmp.writelines(content(root, summary, runs))
        tmp.flush()
        with sync_playwright() as api:
            browser = api.chromium.launch()
            page = browser.new_page(java_script_enabled=False, offline=True)
            page.goto(Path(tmp.name).as_uri(), timeout=180000)
            if not page.evaluate("Array.from(document.images).every(i=>i.naturalWidth>0)"):
                raise RuntimeError("Missing trajectory image")
            page.pdf(path=str(output), prefer_css_page_size=True, print_background=True)
            browser.close()
