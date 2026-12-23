"""One fresh Runtime per attempt, one device per batch, durable boundaries."""

import asyncio
from contextlib import asynccontextmanager, AsyncExitStack
from dataclasses import replace
import fcntl
import json
from pathlib import Path
from time import monotonic
import uuid

from ..common.protocol import append_jsonl
from ..session import Session
from .phone import Phone, PhoneEnvironmentError
from .plan import manifest
from .record import EvaluatedDevice, RecordedHelper, RecordedModel, Recorder


@asynccontextmanager
async def simulation(cfg, device, key, sample):
    from ..replay import Model, Helper
    from ..runtime import Runtime

    # Synthetic actions only. Never infer task quality from this harness check.
    actions = [dict(action="click", coordinate=[200, 300]), dict(action="answer", text="模拟结束")]
    rt = Runtime(
        cfg,
        Session(cfg.output, key),
        device,
        Model(cfg, actions),
        device,
        Helper() if cfg.helper.enabled else None,
    )
    try:
        yield rt
    finally:
        await rt.close()


def classify(exc, device, session):
    if device.failure:
        return device.failure
    if any(r.get("state") == "unknown" for r in session.receipts.values()):
        return "device_error"
    if any(x["event"] == "decision_error" for x in session.trace.rows):
        return "model_error"
    if isinstance(exc, asyncio.CancelledError):
        return "interrupted"
    if isinstance(exc, TimeoutError):
        return "timeout"
    if str(exc).startswith("Prediction failed:") or type(exc).__module__.startswith("httpx"):
        return "model_error"
    return "runtime_error"


def instrument(rt, env, plan):
    recorder = Recorder(rt.session, plan)
    device = EvaluatedDevice(rt.device, env, recorder, rt.stop)
    rt.device = rt.dispatcher.device = device
    if rt.helper:
        rt.helper = rt.board.helper = RecordedHelper(rt.helper, rt.session.trace)
    if plan.candidates:
        rt.model = RecordedModel(rt.model, recorder)
    return recorder, device


async def attempt(cfg, sample, plan, env, device, factory, key):
    result = dict(status="environment_error", elapsed=None, turn={}, retry_safe=False)
    recorder = None
    stage = "environment_error"
    try:
        if env:
            result["removed_recents"] = await device.call(env.prepare, sample)
        stage = "model_error"
        async with factory(cfg, device, key=key, sample=sample) as rt:
            stage = "runtime_error"
            recorder, observed = instrument(rt, env, plan)
            start = monotonic()
            try:
                task = rt.start(sample["task_name"])
                done, _ = await asyncio.wait([task], timeout=plan.timeout_s or None)
                if not done:
                    rt.stop()
                    result.update(status="timeout", error="watchdog")
                else:
                    turn = task.result()
                    status = turn["status"]
                    result.update(turn=turn, status="completed" if status == "answer" else status)
            except (Exception, asyncio.CancelledError) as exc:
                if isinstance(exc, asyncio.CancelledError) and asyncio.current_task().cancelling():
                    raise
                status = classify(exc, observed, rt.session)
                result.update(status=status, error=type(exc).__name__)
            finally:
                result["elapsed"] = round(monotonic() - start, 6)
        policy = [r for r in rt.session.trace.rows if r["event"] == "policy" and r["reason"]]
        if policy:
            result["guard"] = policy[-1]["reason"]
        if result["status"] == "model_error" and not rt.session.steps:
            result["retry_safe"] = True
    except Exception as exc:
        result.update(
            status=stage,
            error=str(exc) if isinstance(exc, PhoneEnvironmentError) else type(exc).__name__,
            retry_safe=stage == "model_error",
        )
    finally:
        if recorder:
            try:
                result["frame_errors"] = await recorder.finish()
            except Exception as exc:
                result["recording_error"] = type(exc).__name__
    return result


def pending(root, tasks, plan, resume, retry_failed):
    events = read_index(root)
    if events and not resume:
        raise ValueError("Run directory already used. Choose another output or use --resume.")
    latest = {(r["task"], r["repeat"]): r for r in events}
    for repeat in range(1, plan.repeats + 1):
        for item in tasks:
            last = latest.get((item["task_id"], repeat))
            if last and (
                not retry_failed
                or last.get("status") in ("completed", "handoff", "step_limit", "policy_blocked")
            ):
                continue
            yield item, repeat, (last["attempt"] + 1 if last else 1)


def read_index(root):
    path = root / "index.jsonl"
    if not path.exists():
        return []
    return [
        json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()
    ]


async def batch(
    root,
    tasks,
    cfg,
    plan,
    *,
    resume=False,
    retry_failed=False,
    simulate=False,
    factory=None,
    device=None,
    env=None,
    emit=print,
):
    root = Path(root).expanduser().resolve()
    root.mkdir(mode=0o700, parents=True, exist_ok=True)
    cfg = replace(cfg, output=str(root))
    if retry_failed and not resume:
        raise ValueError("Retry requires --resume")
    if not simulate and factory is None and plan.guard and plan.restrict_apps:
        if any(not (r.get("package") or r.get("app_name_CHN") or r.get("app_name")) for r in tasks):
            raise ValueError(
                "Live evaluation needs a target package or app_name_CHN for every task"
            )
    meta = manifest(tasks, cfg, plan, simulate)
    info = root / "manifest.json"
    journal = root / "index.jsonl"
    async with AsyncExitStack() as stack:
        lock = stack.enter_context((root / ".evaluation.lock").open("a"))
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if info.exists():
            if not resume or json.loads(info.read_text())["fingerprint"] != meta["fingerprint"]:
                raise ValueError("Use --resume with the original dataset, settings and selection")
        elif resume or journal.exists():
            raise ValueError("New evaluation needs a fresh output directory")
        else:
            info.write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
        jobs = list(pending(root, tasks, plan, resume, retry_failed))
        if not jobs:
            return
        if simulate:
            from ..replay import Device

            device, factory = Device(), simulation
        elif factory is None:
            from ..cli import live
            from ..device.adapter import Android

            folder = root / "device"
            folder.mkdir(mode=0o700, exist_ok=True)
            try:
                device = await stack.enter_async_context(Android(cfg.device, folder))
            except Exception as exc:
                append_jsonl(
                    root / "setup.jsonl", dict(status="environment_error", error=type(exc).__name__)
                )
                raise
            env, factory = Phone(device, plan), live

        for item, repeat, first in jobs:
            for number in range(first, first + plan.retries + 1):
                key = uuid.uuid4().hex
                base = dict(
                    session=key,
                    task=item["task_id"],
                    repeat=repeat,
                    attempt=number,
                    instruction=item["task_name"],
                    group=cfg.executor.execution,
                    checks={} if simulate else item.get("evaluation_checks", {}),
                )
                append_jsonl(journal, dict(base, phase="start"))
                emit(
                    dict(
                        phase="start", task=base["task"], session=key, repeat=repeat, attempt=number
                    )
                )
                try:
                    result = await attempt(cfg, item, plan, env, device, factory, key)
                except asyncio.CancelledError:
                    append_jsonl(journal, dict(base, phase="done", status="interrupted"))
                    raise
                if (
                    env
                    and result["status"]
                    not in ("environment_error", "device_error", "interrupted", "timeout")
                    and result.get("guard") != "unexpected_foreground"
                ):
                    try:
                        await device.call(env.finish)
                    except Exception as exc:
                        result["cleanup_error"] = (
                            str(exc)
                            if isinstance(exc, PhoneEnvironmentError)
                            else type(exc).__name__
                        )
                row = dict(base, phase="done", **result)
                append_jsonl(journal, row)
                emit({k: row[k] for k in ("phase", "task", "session", "status", "elapsed")})
                if (
                    result.get("cleanup_error")
                    or result["status"]
                    in ("device_error", "environment_error", "interrupted", "timeout")
                    or result.get("guard") == "unexpected_foreground"
                ):
                    return
                if not result["retry_safe"]:
                    break
