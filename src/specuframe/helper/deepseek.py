"""Independent ordinary and delivery branches on the Helper transport loop."""

import asyncio
from dataclasses import dataclass

from ..common.helper_evidence import review_frame, helper_action, helper_feedback
from .native.client import PythonHelperClient
from .native.background_web import BackgroundWeb
from .ordinary import ordinary_plan
from .prompts import review_request, review_system_prompt
from .verification import verify
from .config import PlannerConfig


def dialogue(history):
    messages, records = [], []
    for row in history:
        if row["kind"] == "step":
            action = row["action"]
            # Restored sessions may contain pre-delegation executor drafts.
            if action["action"] in ("answer", "interact", "finish"):
                action = {"action": action["action"]}
            record = dict(
                row.get("result", {}),
                step_id=row["step"],
                **row["frame"],
                tool_call=dict(name="mobile_use", arguments=action),
            )
            records.append(record)
            text = (
                f"Step {row['step']} "
                + helper_action(record)
                + " "
                + helper_feedback(record, general=True)
            )
            messages.append(
                dict(role="user", content=[*review_frame(row["frame"]), dict(type="text", text=text)])
            )
        elif row["kind"] == "review" and row.get("tail"):
            messages.extend(row["tail"])
        elif row.get("text"):
            messages.append(
                dict(role="user" if row["kind"] == "user" else "assistant", content=row["text"])
            )
    return messages, records


@dataclass
class StopSnapshot:
    # All earlier frames are in history. Only the current candidate is new.
    summary_through: int
    has_next_frame: bool = False
    summary: str | None = None

    def promote(self, step, history, blocks, raw, shots, summary):
        # The caller commits the accepted step, never this speculative branch.
        self.summary = summary


class DeepSeek:
    def __init__(self, settings, session, apps="", **kwargs):
        cfg = settings.helper
        self.config = PlannerConfig(
            instruction="会话",
            work_dir=session.directory,
            provider="deepseek",
            harness="python",
            prompt_profile="general",
            base_url=cfg.base_url,
            model=cfg.model,
            api_key_env=cfg.api_key_env,
            verification_mode="delegate",
            verification_include_answer=False,
            reuse_finish_context=True,
            verification_step_limit_only=True,
            finish_enable_thinking=True,
            handoff_enable_thinking=True,
            async_web=True,
            web_budget_enabled=False,
            reasoning_effort=cfg.reasoning_effort,
            image_transport="data_url",
            max_tokens=8192,
            timeout=600,
            verification_summary_interval=cfg.summary_interval,
            user_preferences=settings.preferences,
            direct_api=cfg.direct_api,
            prefetch_wait_ms=cfg.prefetch_wait_ms,
            prefetch_images=cfg.prefetch_images,
        )
        self.client = PythonHelperClient(
            self.config,
            continuous=True,
            system_prompt=(review_system_prompt(self.config) + "\n" + settings.preferences).strip(),
            result_tools=False,
            **kwargs,
        )
        self.client.launcher_prompt = apps
        self.trace = session.trace
        self.frames = {}
        self.owner = None

    async def _run(self, coro):
        return await asyncio.wrap_future(asyncio.run_coroutine_threadsafe(coro, self.client.loop))

    def prefetch_step(self, step, frame):
        if self.config.prefetch_images:
            self.client.prefetch_step(step, frame["screenshot"])

    async def ordinary(self, history, through, observation, owner):
        if self.owner != owner:
            self.client.loop.call_soon_threadsafe(self.client.background_web.close)
            self.client.background_web = BackgroundWeb()
            self.owner = owner
        messages, _ = dialogue(history)
        directory = self.config.work_dir / "ordinary" / str(owner)
        directory.mkdir(parents=True, exist_ok=True)
        frame = observation.data.save(directory, through + 1, review=True)
        result = await self._run(
            self._plan(
                messages,
                through,
                frame["screenshot"],
                self.client.background_web,
                tree=frame["ui_tree"],
            )
        )
        return dict(result["plan"], tail=result["tail"])

    async def review(self, history, action, frame, can_continue, limit=False):
        messages, rows = dialogue(history)
        through = max((r["through"] for r in history if r.get("summary")), default=0)
        candidate = dict(
            step=len(rows) + 1,
            trigger="step_limit" if limit else "executor",
            can_continue=can_continue,
            tool_call=dict(name="mobile_use", arguments={"action": action["action"]}),
            **frame,
        )
        for attempt in range(self.config.max_retries):
            try:
                result = await self._run(self._verify(messages, rows, candidate, through))
                break
            except Exception:
                if attempt + 1 == self.config.max_retries:
                    raise
        metrics = result.get("metrics", {})
        self.trace(
            "verification_model",
            step=candidate["step"],
            kind=action["action"],
            decision=result["decision"],
            **{k: metrics.get(k) for k in (
                "request_ms", "ttft_ms", "output_ms", "tpot_estimate_ms",
                "prompt_tokens", "completion_tokens", "prepare_ms", "first_text_ms",
            )},
        )
        decision = result["decision"]
        if decision == "accept":
            raise ValueError("Delegated reviews require a Helper-authored message")
        if decision != "continue":
            result["decision"] = (
                "handoff"
                if decision == "handoff" and action["action"] == "interact"
                else "answer"
            )
        return result

    async def close(self):
        await asyncio.to_thread(self.client.close)

    async def _history(self, messages):
        # Admitted images are immutable and content-addressed. Do not re-decode
        # the session's screenshots on each review or share mutable branches.
        out = []
        for message in messages:
            content = message["content"]
            if isinstance(content, str):
                content = [dict(type="text", text=content)]
            elif any(b["type"] == "image_url" for b in content):
                path = next(b["image_url"]["url"] for b in content if b["type"] == "image_url")
                if path not in self.frames:
                    self.frames[path] = await self.client._content(content)
                content = self.frames[path]
            out.append(dict(role=message["role"], content=content))
        return out

    async def _plan(self, messages, through, frame=None, web=None, *, tree=None):
        history = await self._history(messages)
        text = review_request(
            dict(after_step=through),
            advice_mode=self.config.advice_mode,
            result_tools=self.client.result_tools,
        )
        visual = review_frame(dict(screenshot=frame, ui_tree=tree)) if frame is not None else []
        prompt = dict(role="user", content=[dict(type="text", text=text), *visual])
        for attempt in range(self.config.max_retries):
            branch = self.client.fork_review()
            if web is not None:
                branch.background_web = web
            branch.history = list(history)
            branch.last_user = None
            branch.set_review_context(initial=through == 0)
            try:
                raw = await branch._predict([prompt])
                plan = raw if branch.result_tools else ordinary_plan(raw)
                # Keep tool use/result pairs, never private thinking. The next
                # committed step supplies the actual screenshot for this boundary.
                # Drop the speculative frame and its optional tree, keeping
                # background search results prepended to the prompt.
                evidence = [
                    b
                    for b in branch.history[len(history)]["content"]
                    if b["type"] == "text" and b not in visual
                ]
                tail = [dict(role="user", content=evidence if len(evidence) > 1 else text)]
                for row in branch.history[len(history) + 1 :]:
                    blocks = [b for b in row["content"] if b["type"] != "thinking"]
                    if blocks:
                        tail.append(dict(role=row["role"], content=blocks))
                return dict(prefix=len(messages), through=through, plan=plan, tail=tail)
            except Exception:
                if attempt + 1 == self.config.max_retries:
                    raise

    async def _verify(self, messages, rows, candidate, through):
        branch = self.client.fork_review()
        history = await self._history(messages)
        snapshot = StopSnapshot(through)
        result = await verify(
            branch,
            self.config.work_dir,
            rows,
            candidate,
            prefix=(len(rows), history),
            branches=snapshot,
            on_text=lambda _: None,
        )
        if snapshot.summary:
            result["summary"] = snapshot.summary
        return result
