"""CPU-only reference adapters, without inference or phone side effects."""

import asyncio
from .candidates import Observation
from .executor.pool import Pool
from .observation.frame import Frame


class Device:
    def __init__(self):
        self.sequence = 0
        self.actions = []

    async def observe(self, confirmed):
        self.sequence += 1
        return Observation(self.sequence, confirmed, Frame(tree={"text": str(len(self.actions))}))

    async def reference(self, request, confirmed):
        return await self.observe(confirmed)

    async def execute(self, check, current):
        if not current():
            return dict(state="cancelled", dispatch_started=False)
        self.actions.append(check.action)
        return dict(state="completed", dispatch_started=True)

    async def settle(self, check):
        await asyncio.sleep(0)

    def validate(self, check):
        return True

    def allow_reuse(self, check):
        return False


class Model:
    def __init__(self, cfg, actions):
        self.pool = Pool(cfg.executor.instances)
        self.actions = actions
        self.requests = []
        self.prefills = []

    async def predict(self, request):
        self.requests.append(request)
        await asyncio.sleep(0.003)
        action = self.actions[request.step.step_id - 1]
        return action, {"tokens": request.step.step_id * 1400}

    async def warm(self, lane, history):
        async with self.pool.locks[lane]:
            self.prefills.append((lane, history))
            await asyncio.sleep(0.001)

    def score(self, lane, history):
        return 0


class Helper:
    def __init__(self, answer="模拟执行完成。"):
        self.answer = answer

    async def ordinary(self, history, through, observation, owner):
        await asyncio.sleep(0)
        return dict(summary=f"已执行 {through} 步", planning_advice="按要求选择年份和类型。")

    async def review(self, history, action, frame, can_continue, limit=False):
        if action["action"] == "interact":
            return dict(decision="handoff", text="请接手模拟操作。")
        return dict(decision="answer", text="已达上限" if limit else self.answer)


async def run(cfg, session):
    from .runtime import Runtime

    device = Device()
    actions = [
        dict(action="click", coordinate=[240, 210]),
        dict(action="click", coordinate=[530, 310]),
        dict(action="answer", text="已选 2023 年、悬疑。"),
    ]

    class Race(Model):
        async def predict(self, request):
            # First request is slow so a second replica can win even on a CPU.
            if request.request_id == 1 and cfg.executor.instances > 1:
                await asyncio.sleep(min(0.5, cfg.executor.request_interval_ms / 1000 + 0.04))
            return await super().predict(request)

    model = Race(cfg, actions)
    helper = Helper("已选 2023 年、悬疑。") if cfg.helper.enabled else None
    runtime = Runtime(cfg, session, device, model, device, helper)
    try:
        turn = await runtime.start("筛选 2023 年的悬疑片")
        return dict(
            source="simulation",
            reply=turn["reply"],
            session=session.key,
            actions=device.actions,
            prefills=len(model.prefills),
            timing=session.trace.report(),
        )
    finally:
        await runtime.close()


async def trajectory(cfg, session, path):
    """Replay saved actions against their own archived images. Never call a real provider."""
    import json
    from pathlib import Path
    from .common.actions import validate_tool_call
    from .runtime import Runtime
    from .validation.screen import Screen

    src = Path(path).resolve(strict=True)
    rows = [json.loads(line) for line in src.read_text().splitlines() if line.strip()]
    actions = []
    frames = []
    for n, row in enumerate(rows, 1):
        if row["step_id"] != n:
            raise ValueError("Expected a contiguous step sequence starting at 1")
        args = validate_tool_call(row["tool_call"])["arguments"]
        actions.append(args)
        shot = row["screenshot"]
        image = (src.parent / Path(shot["path"]).name).resolve(strict=True)
        if image.parent != src.parent:
            raise ValueError("Archived screenshot outside the recording directory")
        frames.append((image.read_bytes(), row.get("ui_tree"), (shot["width"], shot["height"])))
    if not actions or actions[-1]["action"] not in ("answer", "interact", "finish"):
        raise ValueError("Expected a completed recording")

    class Archive(Device):
        async def observe(self, confirmed):
            frame = Frame(*frames[confirmed])
            return Observation(confirmed + 1, confirmed, frame)

    device = Archive()
    model = Model(cfg, actions)
    rt = Runtime(cfg, session, device, model, Screen(), Helper() if cfg.helper.enabled else None)
    try:
        await rt.start("离线回放")
        return dict(
            source="archived-actions",
            session=session.key,
            recorded=len(rows),
            committed=len(session.steps),
            timing=session.trace.report(),
        )
    finally:
        await rt.close()
