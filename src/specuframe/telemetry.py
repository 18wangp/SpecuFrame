"""Monotonic, content-free scheduling traces."""

from collections import Counter, defaultdict
import json
import time
import uuid


def distribution(values):
    ordered = sorted(v for v in values if v is not None)

    def percentile(q):
        return round(ordered[round((len(ordered) - 1) * q)], 2) if ordered else None

    return dict(n=len(ordered), p50=percentile(0.5), p95=percentile(0.95), p99=percentile(0.99))


def click_breakdown(pairs, events):
    """Decompose sequential clicks. Overlapping continuous steps have no additive split."""
    first, requests, wins, checks, receipts = {}, {}, {}, {}, {}
    for r in events["request"]:
        first.setdefault((r["run"], r["step"]), r["ms"])
        requests[r["run"], r["step"], r["request"]] = r["ms"]
    for r in events["validate"]:
        checks[r["run"], r["step"], r["request"]] = r
    for r in events["accept"]:
        wins[r["run"], r["step"]] = r["request"]
    for r in events["receipt"]:
        receipts[r["run"], r["step"]] = r["ms"]
    parts = defaultdict(list)
    for prev, cur in pairs:
        run, n = cur["run"], cur["step"]
        key = run, n, wins.get((run, n))
        receipt = receipts.get((run, n - 1))
        start = first.get((run, n))
        sent = requests.get(key)
        check = checks.get(key)
        if None in (receipt, start, sent, check):
            continue
        end = check["ms"]
        returned = end - check["duration_ms"]
        if not prev["ms"] <= receipt <= start <= sent <= returned <= end <= cur["ms"]:
            continue
        parts["dispatch_to_receipt"].append(receipt - prev["ms"])
        parts["receipt_to_first_request"].append(start - receipt)
        parts["first_to_winning_request"].append(sent - start)
        parts["winning_request_to_validation"].append(returned - sent)
        parts["validation"].append(end - returned)
        parts["validation_to_dispatch"].append(cur["ms"] - end)
    return {
        name: dict(distribution(values), mean=round(sum(values) / len(values), 2))
        for name, values in parts.items()
    }


class Trace:
    def __init__(self, path=None):
        self.path = path
        self.start = time.monotonic()
        self.run = uuid.uuid4().hex
        self.rows = []

    def __call__(self, event, **fields):
        row = dict(
            run=self.run, event=event, ms=round((time.monotonic() - self.start) * 1000, 3), **fields
        )
        self.rows.append(row)
        if self.path:
            with self.path.open("a", encoding="utf-8") as out:
                out.write(json.dumps(row, ensure_ascii=False) + "\n")
        if len(self.rows) > 10000:
            del self.rows[:5000]

    def report(self):
        events = defaultdict(list)
        starts = {}
        first = {}
        previous = None
        pairs = []
        for r in self.rows:
            events[r["event"]].append(r)
            key = (r.get("run"), r.get("instruction"))
            if r["event"] == "instruction":
                starts[key] = r["ms"]
            if r["event"] == "dispatch":
                first.setdefault(key, r["ms"] - starts.get(key, 0))
                if (
                    r["kind"] == "click"
                    and previous
                    and previous[0] == key
                    and previous[1]["kind"] == "click"
                    and r["step"] == previous[1]["step"] + 1
                ):
                    pairs.append((previous[1], r))
                previous = (key, r)

        # Each new instruction has its own scheduler and request numbering.
        def identity(r):
            return r["run"], r.get("instruction"), r["request"]

        aborted = {identity(r) for r in events["terminal_abort"]}
        events["accept"] = [r for r in events["accept"] if identity(r) not in aborted]
        clicks = [cur["ms"] - prev["ms"] for prev, cur in pairs]
        times = distribution(clicks)
        layouts = [r["ocr_layout"] for r in events["validate"] if r.get("ocr_layout")]
        loads = [r["load_after_wait"] for r in events["validate"] if r.get("load_after_wait")]

        def count(event, field):
            return dict(Counter(r[field] for r in events[event]))

        return dict(
            requests=len(events["request"]),
            actions=len(events["dispatch"]),
            first_action_ms=next(iter(first.values()), None),
            first_actions_ms=distribution(first.values()),
            click_pairs=len(clicks),
            click_mean_ms=round(sum(clicks) / len(clicks), 2) if clicks else None,
            click_breakdown_ms=click_breakdown(pairs, events),
            click_settle_reasons=count("click_settle", "reason"),
            load_after_wait=dict(
                checked=len(loads), triggered=sum(r["expanded"] for r in loads),
                duration_ms=distribution(r["duration_ms"] for r in loads),
            ),
            action_cycles=dict(
                detections=len(events["action_cycle"]), periods=count("action_cycle", "period"),
                max_repetitions=max((r["repetitions"] for r in events["action_cycle"]), default=0),
            ),
            ocr_layout=dict(
                checked=len(layouts),
                would_reject=sum(r["would_reject"] is True for r in layouts),
                inconclusive=sum(r["would_reject"] is None for r in layouts),
                reasons=dict(Counter(r["reason"] for r in layouts)),
                duration_ms=distribution(r["duration_ms"] for r in layouts),
            ),
            click_p50_ms=times["p50"],
            click_p95_ms=times["p95"],
            by_instance=count("request", "lane"),
            wins=count("accept", "lane"),
            cancellations=len(events["cancel"]),
            rejects=count("reject", "reason"),
            late_accepted=sum(r.get("late", False) for r in events["accept"]),
            review_peak=max((r["parallel"] for r in events["ordinary"]), default=0),
            review_lag=distribution(r["lag"] for r in events["publish"]),
            coalesced=len(events["review_coalesced"]),
            milliseconds={
                metric: distribution(r.get(field) for r in events[event])
                for metric, event, field in [
                    ("frame_age", "request", "age_ms"),
                    ("observe", "request", "observe_ms"),
                    ("click_settle", "click_settle", "duration_ms"),
                    ("validation", "validate", "duration_ms"),
                    ("reference", "validate", "reference_ms"),
                    ("compare", "validate", "compare_ms"),
                    ("inference", "result", "duration_ms"),
                    ("terminal_name", "result", "name_ms"),
                    ("verification_ttft", "verification_model", "ttft_ms"),
                    ("verification_output", "verification_model", "output_ms"),
                    ("verification_tpot", "verification_model", "tpot_estimate_ms"),
                    ("verification_request", "verification_model", "request_ms"),
                    ("prefill_wait", "prefill_wait", "wait_ms"),
                    ("prefill", "prefill", "duration_ms"),
                    ("group_wait", "compression_wait", "wait_ms"),
                    ("ready_wait", "request", "pool_wait_ms"),
                ]
            },
        )
