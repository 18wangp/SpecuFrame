"""An instance is available iff its lease is free and its prefix is ready."""

import asyncio
from collections import deque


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
