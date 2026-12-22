"""Stress all combinations of replica count, prefill, compression and worker lifetime."""

import asyncio
from itertools import product
from tempfile import TemporaryDirectory

from specuframe.config import ExecutorConfig, Settings, HelperConfig, ContextConfig
from specuframe.session import Session
from specuframe.runtime import Runtime
from specuframe.replay import Device, Model, Helper


async def run(root):
    cases = list(
        product(
            (1, 2, 3, 4), ("off", "ahead"), ("rolling", "sync"),
            (("SF-S1", None), ("SF-S2", True), ("SF-S2", False)),
        )
    )
    actions = [dict(action="click", coordinate=[i * 40, 50]) for i in range(12)]
    for n, prefill, compaction, (execution, reuse) in cases:
        cfg = Settings(
            executor=ExecutorConfig(
                instances=n, request_interval_ms=1, prefill=prefill, execution=execution, reuse_cross_step=reuse
            ),
            helper=HelperConfig(review_interval_steps=2, max_parallel_reviews=2),
            # Force switches on short synthetic histories to exercise both cohorts.
            context=ContextConfig(compaction=compaction, min_compaction_gap=4, gain_per_step=1),
        )
        session = Session(root)
        model = Model(cfg, actions + [dict(action="answer", text="ok")])
        device = Device()
        rt = Runtime(cfg, session, device, model, device, Helper())
        try:
            await asyncio.wait_for(rt.start("依次点击十二个目标"), 5)
            assert device.actions == actions, (n, prefill, compaction, execution)
            assert any(r["kind"] == "compact" for r in session.events)
            for row in session.steps:
                assert session.receipts[row["step"]]["state"] in {"completed", "review"}
        finally:
            await rt.close()
    print(f"{len(cases)} combinations passed")


if __name__ == "__main__":
    with TemporaryDirectory() as directory:
        asyncio.run(run(directory))
