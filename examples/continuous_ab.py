"""Same two-filter UI and replica completions with both late-result policies."""

import asyncio
from dataclasses import replace

from specuframe import ContinuousScheduler, LatePolicy, Observation, Step
from specuframe.targets import Screen, Target, stable_click


async def replay(policy: LatePolicy):
    initial = Step("demo", 1, 1, ("筛选 2023 年、悬疑",))
    filters = {
        "2023": Target("year:2023", (50, 100, 250, 200)),
        "悬疑": Target("genre:mystery", (500, 100, 700, 200)),
    }
    accepted = []
    rejected = []
    second_started = asyncio.Event()
    first_committed = asyncio.Event()
    stale_processed = asyncio.Event()

    def observe():
        screen = Screen("movies/filters", tuple(filters.values()))
        return Observation(len(accepted) + 1, len(accepted), screen)

    async def predict(request):
        # Coordinate completions explicitly so machine speed cannot affect the winner.
        if request.request_id == 1:
            await second_started.wait()
            return {"action": "click", "coordinate": (150, 150)}
        if request.request_id == 2:
            second_started.set()
            await first_committed.wait()
        else:
            await stale_processed.wait()
        return {"action": "click", "coordinate": (600, 150)}

    def needed(check):
        hit = check.latest.data.hit(*check.action["coordinate"])
        return (
            not hit.selected and hit.key in {"year:2023", "genre:mystery"}
            and hit.key not in check.current.history
        )

    def commit(check):
        target = check.latest.data.hit(*check.action["coordinate"])
        name = next(k for k, v in filters.items() if v == target)
        filters[name] = replace(target, selected=True)
        accepted.append((check.current.step_id, check.request.step.step_id, name))
        first_committed.set()
        if len(accepted) == 2:
            return None
        return replace(check.current, step_id=2, history=check.current.history + (target.key,))

    def on_reject(request, reason):
        rejected.append((request.request_id, reason))
        if request.request_id == 2:
            stale_processed.set()

    scheduler = ContinuousScheduler.from_config(dict(
        instances=2, request_interval_ms=1, execution="SF-S2", reuse_cross_step=policy == LatePolicy.REVALIDATE
    ))
    await asyncio.wait_for(scheduler.run(
        initial, observe=observe, predict=predict, validate=stable_click,
        allow_reuse=needed, commit=commit, on_reject=on_reject,
    ), timeout=3)
    return accepted, rejected


async def main():
    for policy in LatePolicy:
        accepted, rejected = await replay(policy)
        print("SF-S2  reuse_cross_step =", str(policy == LatePolicy.REVALIDATE).lower())
        for step, source, name in accepted:
            print(f"  第 {step} 步选中「{name}」，候选来自第 {source} 步")
        for req, reason in rejected:
            print(f"  请求 {req} 被丢弃，原因 {reason}")


if __name__ == "__main__":
    asyncio.run(main())
