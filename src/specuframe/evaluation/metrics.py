"""Rebuild attempt metrics from archived session + trace, including legacy phone runs."""

from collections import Counter, defaultdict
from statistics import mean
import json
import re

from ..telemetry import distribution
from .judge import check_evidence
from ..validation.matching import _same_attempt


def read_log(path):
    if not path.exists():
        return []
    return [
        json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()
    ]


def timings(values):
    data = [x for x in values if x is not None]
    return dict(distribution(data), mean=round(mean(data), 2) if data else None)


def status(entry):
    if entry.get("phase") != "done":
        return "interrupted"
    if entry.get("status"):
        return entry["status"]
    if entry.get("guard"):
        return "policy_blocked"
    if entry.get("error"):
        return {
            "foreground changed": "environment_error",
            "watchdog": "timeout",
            "CancelledError": "interrupted",
        }.get(entry["error"], "runtime_error")
    result = entry.get("turn", {}).get("status", "interrupted")
    return "completed" if result == "answer" else result


def steps(folder, events, trace):
    requests, accepted, receipts, predicted, helpers = {}, {}, {}, {}, defaultdict(list)
    launches, adapter, dispatched, policies = defaultdict(list), {}, {}, {}
    for x in trace:
        k = x["event"]
        if k == "request":
            requests[x["request"]] = x
            launches[x["step"]].append(x)
        elif k == "accept":
            accepted[x["step"]] = x
        elif k == "adapter_start":
            adapter[x["step"]] = x["ms"]
        elif k == "dispatch":
            dispatched[x["step"]] = x["ms"]
        elif k == "policy":
            policies[x["step"]] = x
    for x in read_log(folder / "candidates.jsonl"):
        predicted[x["request"]] = x
    for x in events:
        if x["kind"] == "receipt":
            receipts[x["step"]] = x["result"]
        if x["kind"] == "review" and x.get("text"):
            helpers[x["after"] + 1].append(x["text"])

    out = []
    for event in events:
        if event["kind"] != "step":
            continue
        n, action = event["step"], event["action"]
        win = accepted.get(n, {})
        rid = event.get("request_id", win.get("request"))
        req = requests.get(rid, {})
        candidate = predicted.get(rid, {})
        result = receipts.get(n, {})
        sent = result.get("dispatch_started") is True
        rank = next(
            (i for i, r in enumerate(launches[req.get("step")], 1) if r["request"] == rid), None
        )
        decision = None
        if launches[n] and win and req.get("step") == n:
            decision = round(win["ms"] - launches[n][0]["ms"], 2)
        out.append(
            dict(
                step=n,
                tool=action["action"],
                action=action,
                state=result.get("state", "unknown"),
                sent=sent,
                lane=win.get("lane"),
                request=rid,
                source=req.get("step"),
                rank=rank,
                decision_ms=decision,
                policy_ms=policies.get(n, {}).get("duration_ms"),
                dispatch_ms=dispatched.get(n),
                adapter_ms=adapter.get(n),
                input=candidate.get("input", req.get("frame")),
                reference=candidate.get("reference", event.get("reference_frame")),
                age_ms=req.get("age_ms"),
                hint=req.get("repeat_feedback") or req.get("cycle_feedback") or "",
                help="\n".join(helpers[n]),
                error=result.get("error_code") or result.get("error", ""),
            )
        )
    return out


def behavior(rows):
    runs, pairs, intervals, adapter_intervals = [], [], [], []
    for i, current in enumerate(rows):
        if current["tool"] != "click" or not current["sent"]:
            continue
        prev = rows[i - 1] if i else None
        if (
            prev
            and prev["tool"] == "click"
            and prev["sent"]
            and prev["step"] + 1 == current["step"]
        ):
            for key, values in (("dispatch_ms", intervals), ("adapter_ms", adapter_intervals)):
                if current[key] is not None and prev[key] is not None:
                    values.append(round(current[key] - prev[key], 3))
            if _same_attempt(current["action"], prev["action"]):
                runs[-1][1] = current["step"]
                continue
        runs.append([current["step"], current["step"]])
    # Coordinate patterns are descriptive. Only the live tracker checks screen similarity.
    for i in range(3, len(rows)):
        group = rows[i - 3 : i + 1]
        if not all(x["sent"] for x in group):
            continue
        a, b, c, d = (x["action"] for x in group)
        if _same_attempt(a, c) and _same_attempt(b, d) and not _same_attempt(a, b):
            pairs.append([group[0]["step"], group[-1]["step"]])
    return dict(
        click_runs=[r for r in runs if r[1] > r[0]],
        abab_windows=pairs,
        click_intervals_ms=intervals,
        adapter_intervals_ms=adapter_intervals,
    )


def measure(root, entry):
    key = entry["session"]
    folder = (root / key).resolve()
    if not re.fullmatch(r"[a-zA-Z0-9_-]{1,128}", key) or folder.parent != root.resolve():
        raise ValueError("Unexpected session directory")
    events = read_log(folder / "session.jsonl")
    trace = read_log(folder / "trace.jsonl")
    rows = steps(folder, events, trace)
    counts = Counter(r["event"] for r in trace)
    turn = entry.get("turn") or {}
    user = next((e["text"] for e in events if e["kind"] == "user"), "")
    reply = next((e["text"] for e in reversed(events) if e["kind"] == "reply"), "")
    reply = turn.get("reply", reply)
    checks = {}
    if status(entry) in ("completed", "handoff", "step_limit"):
        checks = check_evidence(entry.get("checks", {}), events, rows, reply)
    return dict(
        checks=checks,
        task=entry["task"],
        session=key,
        status=status(entry),
        repeat=entry.get("repeat"),
        attempt=entry.get("attempt"),
        elapsed=entry.get("elapsed"),
        error=entry.get("error"),
        guard=entry.get("guard"),
        cleanup_error=entry.get("cleanup_error"),
        recording_error=entry.get("recording_error"),
        frame_errors=entry.get("frame_errors", 0),
        instruction=entry.get("instruction") or turn.get("instruction") or user,
        reply=reply,
        steps=len(rows),
        requests=counts["request"],
        sent=sum(r["sent"] for r in rows),
        waits=sum(r["tool"] == "wait" for r in rows),
        terminal=sum(r["tool"] in ("answer", "finish", "interact") for r in rows),
        repeat_hints=sorted({r["step"] for r in trace if r.get("repeat_feedback")}),
        cycle_hints=sorted({r["step"] for r in trace if r.get("cycle_feedback")}),
        cycles=counts["action_cycle"],
        rejects=Counter(r["reason"] for r in trace if r["event"] == "reject"),
        policy_blocks=[
            dict(step=r["step"], reason=r["reason"])
            for r in trace
            if r["event"] == "policy" and r.get("reason")
        ],
        reviews=[
            {k: r.get(k) for k in ("event", "through", "duration_ms", "kind", "decision", "status")}
            for r in trace
            if r["event"] in ("ordinary_end", "decision_return")
        ],
        details=rows,
        **behavior(rows),
    )


def summarize(runs):
    flat = [row for r in runs for row in r["details"]]
    summary = dict(
        attempts=len(runs),
        tasks=len({r["task"] for r in runs}),
        statuses=Counter(r["status"] for r in runs),
        **{
            k: sum(r[k] for r in runs)
            for k in ("steps", "requests", "sent", "waits", "terminal", "cycles")
        },
        wins=Counter(row["rank"] for row in flat if row["rank"] is not None),
        click_ms=timings(d for r in runs for d in r["click_intervals_ms"]),
        adapter_click_ms=timings(d for r in runs for d in r["adapter_intervals_ms"]),
        decision_ms=timings(row["decision_ms"] for row in flat),
        policy_ms=timings(row["policy_ms"] for row in flat),
        review_ms=timings(
            x["duration_ms"] for r in runs for x in r["reviews"] if x["event"] == "decision_return"
        ),
        policies=Counter(x["reason"] for r in runs for x in r["policy_blocks"]),
        repeat_hints=sum(len(r["repeat_hints"]) for r in runs),
        cycle_hints=sum(len(r["cycle_hints"]) for r in runs),
        click_lengths=Counter(b - a + 1 for r in runs for a, b in r["click_runs"]),
        abab_windows=sum(len(r["abab_windows"]) for r in runs),
        rejects=sum((r["rejects"] for r in runs), Counter()),
    )
    summary["cleanup_errors"] = sum(bool(r.get("cleanup_error")) for r in runs)
    summary["recording_errors"] = sum(
        bool(r.get("recording_error") or r.get("frame_errors")) for r in runs
    )
    for field in ("goal", "handling", "answer"):
        labels = Counter(r["review"][field] for r in runs if r["review"].get(field))
        total = sum(labels.values())
        sources = Counter(r["grade_sources"][field] for r in runs if field in r["grade_sources"])
        summary[field] = dict(
            counts=labels,
            sources=sources,
            reviewed=total,
            pending=len(runs) - total,
            pass_rate=round(labels["pass"] / total, 4) if total else None,
        )
    return summary
