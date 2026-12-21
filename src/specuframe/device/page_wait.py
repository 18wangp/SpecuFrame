"""Phone bridge wait policy. The execution runtime owns scheduling."""
from dataclasses import dataclass


@dataclass(frozen=True)
class WaitPolicy:
    name: str
    first_ms: int
    quiet_ms: int
    max_ms: int
    signal: str = "any"


class PageWaiter:
    def __init__(self, config, device, *, bridge=None):
        self.config = config

    def policy(self, action):
        first = round(self.config.page_wait_first_seconds * 1000)
        quiet = round(self.config.page_wait_quiet_seconds * 1000)
        maximum = round(self.config.page_wait_timeout_seconds * 1000)
        # Match MainScreenDriver.after(): ordinary scroll is NOT collect's
        # per-page scroll. Do not invent per-action thresholds or event filters.
        profiles = {
            "click": (first, quiet, "any"),
            "long_press": (first, quiet, "any"),
            "scroll": (first, quiet, "any"),
            "swipe": (first, quiet, "any"),
            "type": (first, quiet, "any"),
            "system_button": (first, quiet, "any"),
            "open": (first, 400, "any"),
        }
        a, b, signal = profiles[action]
        return WaitPolicy(action, min(a, maximum), min(b, maximum), maximum, signal)
