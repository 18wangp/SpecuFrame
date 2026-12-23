"""Per-attempt adapters. Session/trace remain the source of truth for acceptance."""

import asyncio
import json
from time import monotonic

from .policy import check_action


def write_frame(folder, obs):
    data = obs.data
    if not data.image:
        return
    suffix = ".jpg" if data.image.startswith(b"\xff\xd8") else ".png"
    stem = folder / str(obs.frame_id)
    stem.with_suffix(suffix).write_bytes(data.image)
    metrics = {
        k: data.metrics[k]
        for k in (
            "source",
            "frame_pts_us",
            "frame_age_at_read_ms",
            "ocr_status",
            "video_fallback",
            "static_reuse",
            "confirmation_age_ms",
            "click_luma",
        )
        if k in data.metrics
    }
    stem.with_suffix(".json").write_text(
        json.dumps(dict(metrics=metrics, tree=data.tree), ensure_ascii=False), encoding="utf-8"
    )


class Recorder:
    def __init__(self, session, plan):
        self.session, self.plan = session, plan
        self.rows, self.writes = {}, {}
        self.folder = session.directory / "evidence"
        if plan.candidates and plan.save_frames:
            self.folder.mkdir(mode=0o700, exist_ok=True)

    def frame(self, obs):
        if self.plan.save_frames and obs.frame_id not in self.writes:
            self.writes[obs.frame_id] = asyncio.get_running_loop().run_in_executor(
                None, write_frame, self.folder, obs
            )
        return obs.frame_id

    async def finish(self):
        results = await asyncio.gather(*self.writes.values(), return_exceptions=True)
        errors = sum(isinstance(r, BaseException) for r in results)
        if self.plan.candidates:
            rejected = {
                r["request"]: r["reason"] for r in self.session.trace.rows if r["event"] == "reject"
            }
            with (self.session.directory / "candidates.jsonl").open("w", encoding="utf-8") as out:
                for key, row in sorted(self.rows.items()):
                    row["reject"] = rejected.get(key)
                    out.write(json.dumps(row, ensure_ascii=False) + "\n")
        return errors


class RecordedModel:
    def __init__(self, model, recorder):
        self.model, self.recorder = model, recorder

    def __getattr__(self, name):
        return getattr(self.model, name)

    async def predict(self, req):
        row = self.recorder.rows[req.request_id] = dict(
            request=req.request_id,
            lane=req.instance,
            step=req.step.step_id,
            input=self.recorder.frame(req.observation),
            hint=req.feedback,
            epoch=req.step.epoch,
            before_receipt=req.before_receipt,
            repeat_count=req.repeat_count,
            omitted_steps=req.omitted_steps,
            help=[
                dict(through=r["through"], text=r.get("text", ""))
                for r in req.step.history
                if r["kind"] == "review"
            ],
            history_steps=[r["step"] for r in req.step.history if r["kind"] == "step"],
        )

        if req.on_terminal:
            from dataclasses import replace

            original = req.on_terminal

            async def announce(name):
                row["action"] = {"action": name}
                await original(name)

            req = replace(req, on_terminal=announce)
        try:
            action, stats = await self.model.predict(req)
            row.update(action=action, stats=stats)
            return action, stats
        except asyncio.CancelledError:
            row["cancelled"] = True
            raise
        except Exception as exc:
            row["error"] = type(exc).__name__
            raise


class RecordedHelper:
    """Time asynchronous reviews without installing class-level patches."""

    def __init__(self, helper, trace):
        self.helper, self.trace = helper, trace

    def __getattr__(self, name):
        return getattr(self.helper, name)

    async def ordinary(self, history, through, observation, owner):
        start = monotonic()
        try:
            return await self.helper.ordinary(history, through, observation, owner)
        finally:
            self.trace("ordinary_end", through=through, duration_ms=(monotonic() - start) * 1000)

    async def review(self, history, action, *args, **kwargs):
        start = monotonic()
        try:
            reply = await self.helper.review(history, action, *args, **kwargs)
        except Exception as exc:
            self.trace("decision_error", error=type(exc).__name__)
            raise
        self.trace(
            "decision_return",
            kind=action["action"],
            decision=reply["decision"],
            duration_ms=(monotonic() - start) * 1000,
        )
        return reply


class EvaluatedDevice:
    """The only measurement layer allowed to refuse a physical action."""

    def __init__(self, device, env, recorder, stop):
        self.device, self.env, self.recorder = device, env, recorder
        self.stop = stop
        self.failure = None
        self.trace = recorder.session.trace

    def __getattr__(self, name):
        return getattr(self.device, name)

    async def settle(self, check):
        try:
            return await self.device.settle(check)
        except Exception:
            self.failure = "device_error"
            raise

    async def observe(self, confirmed):
        try:
            return await self.device.observe(confirmed)
        except Exception:
            self.failure = "device_error"
            raise

    async def reference(self, request, confirmed):
        try:
            obs = await self.device.reference(request, confirmed)
        except TimeoutError:
            raise
        except Exception:
            self.failure = "device_error"
            raise
        if request and self.recorder.plan.candidates:
            row = self.recorder.rows.get(request.request_id)
            if row is not None:
                row.update(
                    reference=self.recorder.frame(obs),
                    admission=confirmed + 1,
                    late=request.step.step_id != confirmed + 1,
                )
        return obs

    async def execute(self, check, current):
        n, kind = check.current.step_id, check.action["action"]
        if self.env and self.env.plan.guard:
            start = monotonic()
            try:
                if self.env.plan.check_foreground:
                    reason, refusal = await self.device.call(check_action, self.env, check)
                else:
                    reason, refusal = check_action(self.env, check)
            except Exception as exc:
                self.failure = "environment_error"
                reason, refusal = type(exc).__name__, None
            self.trace(
                "policy",
                step=n,
                reason=reason or (refusal or {}).get("error_code"),
                duration_ms=(monotonic() - start) * 1000,
            )
            if reason == "dialog_requires_dismiss":
                return dict(state="failed", dispatch_started=False, error=reason)
            if reason:
                self.failure = self.failure or "policy_blocked"
                self.stop()
                return dict(state="failed", dispatch_started=False, error=reason)
            if refusal:
                return refusal
        if not current():
            return dict(state="cancelled", dispatch_started=False)
        self.trace("adapter_start", step=n, kind=kind)
        try:
            return await self.device.execute(check, current)
        except Exception:
            self.failure = "device_error"
            raise
