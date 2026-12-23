"""An instance is available iff its lease is free and its prefix is ready."""

import asyncio
from collections import deque
from time import monotonic


class RequestClock:
    """One launch deadline shared by all replicas. A missed slot never accumulates."""

    def __init__(self, interval_ms):
        self.interval = interval_ms / 1000
        self.sequence = 0
        self.reset()

    def reset(self):
        self.next_at = 0.0

    async def wait(self):
        # Wait before selecting a frame. Kernel timers can wake slightly early.
        while (remaining := self.next_at - monotonic()) > 0:
            await asyncio.sleep(remaining)

    def launched(self):
        self.sequence += 1
        self.next_at = monotonic() + self.interval


class Pool:
    def __init__(self, count):
        self.locks = [asyncio.Lock() for _ in range(count)]
        self.order = deque(range(count))

    def choose(self, group, busy, prefill, score):
        ready = [
            i
            for i in self.order
            if i in group
            and i not in busy
            and not self.locks[i].locked()
            and (i not in prefill or prefill[i].done())
        ]
        if not ready:
            return None
        winner = max(ready, key=score)
        self.order.remove(winner)
        self.order.append(winner)
        return winner
