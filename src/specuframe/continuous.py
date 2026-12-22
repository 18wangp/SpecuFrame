"""A single launch clock per active user instruction."""

import asyncio
from collections.abc import Awaitable, Callable
from dataclasses import InitVar, dataclass
from typing import Mapping

from .candidates import Action, Check, LatePolicy, Observation, Request, Step, Validator, reject_reason
from .config import ExecutorConfig, request_interval
from .executor.pool import RequestClock


@dataclass(frozen=True)
class ContinuousScheduler:
    instances: int = 2
    request_interval_ms: int | None = None
    late_policy: LatePolicy = LatePolicy.DISCARD
    repeat_delay_ms: InitVar[int | None] = None
    stagger_ms: InitVar[int | None] = None

    def __post_init__(self, repeat_delay_ms, stagger_ms):
        if type(self.instances) is not int or self.instances < 1:
            raise ValueError("instances must be a positive integer")
        interval = request_interval(self.request_interval_ms, stagger_ms, repeat_delay_ms)
        object.__setattr__(self, "request_interval_ms", interval)
        object.__setattr__(self, "late_policy", LatePolicy(self.late_policy))

    @classmethod
    def from_config(cls, config: Mapping) -> "ContinuousScheduler":
        keys = (
            "execution", "instances", "request_interval_ms", "reuse_cross_step",
            "late_policy", "stagger_ms", "repeat_delay_ms",
        )
        executor = ExecutorConfig(**{k: config[k] for k in keys if k in config})
        if executor.execution != "SF-S2":
            raise ValueError("expected executor.execution = 'SF-S2'")
        policy = LatePolicy.REVALIDATE if executor.reuse_cross_step else LatePolicy.DISCARD
        return cls(executor.instances, executor.request_interval_ms, policy)

    async def run(
        self,
        initial: Step,
        *,
        observe: Callable[[], Observation],
        predict: Callable[[Request], Awaitable[Action]],
        validate: Validator,
        commit: Callable[[Check], Step | None],
        allow_reuse: Validator | None = None,
        wait_ready: Callable[[Step], Awaitable[None]] | None = None,
        on_reject: Callable[[Request, str], None] | None = None,
    ) -> None:
        """Publish each new step without cancelling other in-flight requests.

        commit is the sole synchronous submission hook. Return the next snapshot
        or None to stop. wait_ready may wait for a device receipt or a page gate
        while prediction continues. Cancel run on a user interruption.
        """
        if self.late_policy == LatePolicy.REVALIDATE and allow_reuse is None:
            raise ValueError("revalidate requires a current-step allow_reuse check")
        current = initial
        previous_action = None
        results = asyncio.Queue(maxsize=self.instances)
        clock = RequestClock(self.request_interval_ms)
        launch = asyncio.Lock()
        request_id = 0

        async def infer(lane: int):
            nonlocal request_id
            while True:
                # The lock protects only launch timing and sampling. Inference overlaps.
                async with launch:
                    await clock.wait()
                    request_id += 1
                    request = Request(request_id, lane, current, observe())
                    clock.launched()
                action = await predict(request)
                # A queued result cannot become a late arrival in the next step.
                await results.put((request, action, current))
                await asyncio.sleep(0)  # Yield even for immediate simulated predictions.

        async def dispatch():
            async with asyncio.TaskGroup() as workers:
                for lane in range(self.instances):
                    workers.create_task(infer(lane))

        async with asyncio.TaskGroup() as tasks:
            producer = tasks.create_task(dispatch())
            while True:
                request, action, arrived_in = await results.get()
                if arrived_in is not current:
                    reason = "already_decided"
                elif request.step is not current and self.late_policy == LatePolicy.DISCARD:
                    reason = "discarded"
                else:
                    if wait_ready is not None:
                        await wait_ready(current)
                    # There is no await between the latest-frame check, the
                    # submission and publication of the next immutable prefix.
                    check = Check(request, action, current, observe(), previous_action)
                    reason = reject_reason(check, self.late_policy, validate, allow_reuse)
                    if reason is None:
                        following = commit(check)
                        if following is None:
                            producer.cancel()
                            return
                        if (following.session_id, following.instruction_id, following.step_id) != (
                            current.session_id, current.instruction_id, current.step_id + 1
                        ):
                            raise ValueError("commit must advance this instruction by one step")
                        previous_action = action
                        current = following
                        continue
                if on_reject is not None:
                    on_reject(request, reason)
