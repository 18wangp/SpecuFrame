"""Only publish ordinary suggestions between decisions."""

import asyncio


class Board:
    def __init__(self, cfg, helper, session):
        self.cfg, self.helper, self.session = cfg, helper, session
        self.jobs = set()
        self.pending = None
        self.ready = []
        self.last = None
        self.owner = None
        self.applied = -1

    def reset(self, owner):
        self.pending = self.last = None
        self.ready.clear()
        self.owner = owner
        self.applied = -1

    def offer(self, step, observation):
        n = step.step_id - 1
        if not self.helper or self.owner != step.instruction_id:
            return
        if self.last is not None and n - self.last < self.cfg.review_interval_steps:
            return
        self.last = n
        if self.pending:
            self.session.trace("review_coalesced", through=self.pending[1])
        self.pending = (self.owner, n, self.session.history(), observation)
        self._schedule()

    def _schedule(self):
        if self.pending and len(self.jobs) < self.cfg.max_parallel_reviews:
            job = asyncio.create_task(self._review(*self.pending))
            self.jobs.add(job)
            self.pending = None
            job.add_done_callback(self._done)

    def _done(self, job):
        self.jobs.discard(job)
        self._schedule()

    async def _review(self, owner, through, history, observation):
        self.session.trace("ordinary", through=through, parallel=len(self.jobs))
        try:
            plan = await self.helper.ordinary(history, through, observation, owner)
        except Exception as e:
            self.session.trace("ordinary_error", error=type(e).__name__)
            return
        if owner == self.owner and through > self.applied:
            self.ready.append((through, plan))
        else:
            self.session.trace("obsolete_review", through=through)

    def publish(self):
        if not self.ready:
            return
        through, plan = max(self.ready, key=lambda p: p[0])
        self.ready.clear()
        if through <= self.applied:
            return
        self.applied = through
        text = "\n".join(plan[k] for k in ("feedback", "planning_advice") if plan.get(k))
        self.session.append(
            "review",
            through=through,
            text=text,
            summary=plan.get("summary", ""),
            tail=plan.get("tail", []),
        )
        self.session.trace("publish", through=through, lag=len(self.session.steps) - through)

    async def close(self):
        self.reset(None)
        for t in self.jobs:
            t.cancel()
        await asyncio.gather(*self.jobs, return_exceptions=True)
