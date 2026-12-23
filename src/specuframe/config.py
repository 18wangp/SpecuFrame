"""Typed, path-independent configuration. Optional backends are lazy imports."""

from dataclasses import InitVar, dataclass, field, fields
from pathlib import Path
import tomllib
import warnings


def request_interval(value, stagger_ms, repeat_delay_ms):
    """Migrate old launch spacing without adding a post-return delay."""
    for name, delay in (("request_interval_ms", value), ("stagger_ms", stagger_ms),
                        ("repeat_delay_ms", repeat_delay_ms)):
        if delay is not None and (type(delay) is not int or delay < 0):
            raise ValueError(f"{name} expects a non-negative integer")
    if stagger_ms is not None or repeat_delay_ms is not None:
        if value is not None and stagger_ms is not None and value != stagger_ms:
            raise ValueError("Conflicting request_interval_ms and legacy stagger_ms")
        warnings.warn(
            "Use request_interval_ms instead of stagger_ms. The global launch interval "
            "replaces per-replica delays, so repeat_delay_ms is ignored.",
            FutureWarning, stacklevel=3,
        )
        if value is None:
            value = stagger_ms
    return 100 if value is None else value


@dataclass(frozen=True)
class ExecutorConfig:
    instances: int = 2
    endpoints: tuple[str, ...] = ("http://127.0.0.1:8000/v1", "http://127.0.0.1:8001/v1")
    model: str = "qwen4-35b-a3b"
    api_key_env: str = "MOBILE_AGENT_API_KEY"
    # Global minimum between launches, per step in SF-S1 and per instruction in SF-S2.
    request_interval_ms: int | None = None
    # SF-S1 frees scarce replicas on acceptance. SF-S2 keeps a continuous
    # stream when there are enough replicas to overlap consecutive steps.
    execution: str = "SF-S1"
    prefill: str = "ahead"
    late_policy: InitVar[str | None] = None  # Legacy configuration input.
    max_steps: int = 64
    timeout: float = 180.0
    max_errors: int = 3
    reuse_cross_step: bool | None = None
    repeat_feedback: bool = True
    repeat_recovery: bool = False
    repeat_delay_ms: InitVar[int | None] = None
    stagger_ms: InitVar[int | None] = None

    def __post_init__(self, late_policy, repeat_delay_ms, stagger_ms):
        interval = request_interval(self.request_interval_ms, stagger_ms, repeat_delay_ms)
        object.__setattr__(self, "request_interval_ms", interval)
        mode = {"cancel_on_accept": "SF-S1", "continuous": "SF-S2"}.get(
            self.execution, self.execution
        )
        if mode not in ("SF-S1", "SF-S2", "serial"):
            raise ValueError(f"Invalid execution={self.execution}")
        reuse = self.reuse_cross_step
        if reuse is not None and type(reuse) is not bool:
            raise ValueError("executor.reuse_cross_step expects a boolean")
        if late_policy is not None:
            if late_policy not in ("discard", "revalidate"):
                raise ValueError(f"Invalid late_policy={late_policy}")
            if reuse is not None:
                raise ValueError("Specify only one of reuse_cross_step and late_policy")
            reuse = late_policy == "revalidate"
        if reuse is None and mode == "SF-S2":
            # Old continuous configurations discarded late results by default.
            reuse = self.execution != "continuous"
        if reuse and mode != "SF-S2":
            raise ValueError("Cross-step reuse requires SF-S2")
        object.__setattr__(self, "execution", mode)
        object.__setattr__(self, "reuse_cross_step", reuse)


@dataclass(frozen=True)
class HelperConfig:
    enabled: bool = True
    model: str = "deepseek-flash"
    base_url: str = "https://api.deepseek.com/anthropic/v1"
    api_key_env: str = "DEEPSEEK_API_KEY"
    review_interval_steps: int = 4
    max_parallel_reviews: int = 1
    summary_interval: int = 8
    reasoning_effort: str = "low"
    direct_api: bool = True
    prefetch_wait_ms: int = 300
    prefetch_images: bool = True


@dataclass(frozen=True)
class ContextConfig:
    compaction: str = "auto"
    min_compaction_gap: int = 16
    gain_per_step: int = 32000
    ms_per_1k: float = 80.0
    max_input_tokens: int = 240000
    wait_for_sync: bool | None = None


@dataclass(frozen=True)
class CacheConfig:
    shared: bool = False


@dataclass(frozen=True)
class DeviceConfig:
    work_dir: Path = Path(".")
    adb_path: str = "adb"
    device: str = ""
    phone_connection: str = ""
    video_ocr: bool = True
    video_observation: bool = True
    video_max_fps: int = 60
    video_bit_rate: int = 2000000
    model_wait_cap_ms: int = 800
    screenshot_max_pixels: int = 716800
    screenshot_resize_factor: int = 32
    video_capture_signal: bool = True
    video_yuv_jpeg: bool = True
    video_retry_window_ms: int = 1000
    early_click_settle: bool = True
    stable_click_transition: bool = True
    dynamic_click: bool = True
    click_retry: bool = True
    check_load_after_wait: bool = True
    launcher_catalog: bool = True
    swipe_gesture: str = "f80"
    # Bridge capabilities of the Stage 2 video profile.
    page_wait_first_seconds = 1.0
    page_wait_quiet_seconds = 0.15
    page_wait_timeout_seconds = 2.0
    video_continuous_jpeg = video_prefetch = model_page_wait = True
    click_change_monitor = early_frame = ui_tree_observation = False
    ocr_fallback_observation = False
    frame_codec = "jpeg95_binary"
    post_action_delay_ms = ocr_short_edge = 0

    def __post_init__(self):
        if type(self.click_retry) is not bool:
            raise ValueError("device.click_retry expects a boolean")
        if type(self.check_load_after_wait) is not bool:
            raise ValueError("device.check_load_after_wait expects a boolean")
        if self.swipe_gesture not in ("f80", "d", "glide", "adb"):
            raise ValueError("device.swipe_gesture expects f80, d, glide or adb")

    @property
    def glide_mode(self):
        # Explicit "glide" in older profiles selected the D gesture.
        return "f80" if self.swipe_gesture == "f80" else "d"


@dataclass(frozen=True)
class Settings:
    executor: ExecutorConfig = field(default_factory=ExecutorConfig)
    helper: HelperConfig = field(default_factory=HelperConfig)
    context: ContextConfig = field(default_factory=ContextConfig)
    cache: CacheConfig = field(default_factory=CacheConfig)
    device: DeviceConfig = field(default_factory=DeviceConfig)
    preferences: str = ""
    output: str = "runs"

    @property
    def compaction(self):
        """Resolve the default after selecting the executor, including via replace()."""
        if self.context.compaction != "auto":
            return self.context.compaction
        return "sync" if self.executor.execution in ("SF-S2", "serial") else "rolling"

    @property
    def wait_for_sync(self):
        if self.context.wait_for_sync is not None:
            return self.context.wait_for_sync
        return self.executor.execution != "SF-S2"

    def __post_init__(self):
        e, h, c = self.executor, self.helper, self.context
        if type(self.wait_for_sync) is not bool:
            raise ValueError("context.wait_for_sync expects a boolean")
        for key, value, choices in (
            ("prefill", e.prefill, ("ahead", "off")),
            ("compaction", c.compaction, ("auto", "rolling", "sync", "off")),
        ):
            if value not in choices:
                raise ValueError(f"Invalid {key}={value}")
        positive = [
            e.instances,
            e.max_steps,
            e.max_errors,
            c.min_compaction_gap,
            c.max_input_tokens,
            self.device.model_wait_cap_ms,
        ]
        if not isinstance(self.output, str) or not isinstance(self.preferences, str):
            raise ValueError("Expected string output and preferences")
        if c.ms_per_1k <= 0 or c.gain_per_step < 0 or self.device.video_retry_window_ms < 0:
            raise ValueError("Invalid context or timing settings")
        if type(h.direct_api) is not bool:
            raise ValueError("helper.direct_api expects a boolean")
        if type(e.repeat_feedback) is not bool:
            raise ValueError("executor.repeat_feedback expects a boolean")
        if type(e.repeat_recovery) is not bool:
            raise ValueError("executor.repeat_recovery expects a boolean")
        if type(h.prefetch_wait_ms) is not int or h.prefetch_wait_ms < 0:
            raise ValueError("helper.prefetch_wait_ms expects a nonnegative integer")
        if h.enabled:
            positive += [h.review_interval_steps, h.max_parallel_reviews]
        if any(type(n) is not int or n < 1 for n in positive):
            raise ValueError("Counts and limits must be positive integers")
        if e.timeout <= 0:
            raise ValueError("Invalid request timing")
        if e.execution == "serial" and e.instances != 1:
            raise ValueError("Serial execution requires one instance")

    @classmethod
    def load(cls, path):
        raw = tomllib.loads(Path(path).read_text(encoding="utf-8")) if path else {}
        for name, kind in (
            ("executor", ExecutorConfig),
            ("context", ContextConfig),
            ("cache", CacheConfig),
            ("helper", HelperConfig),
            ("device", DeviceConfig),
        ):
            section = raw.get(name, {})
            for f in fields(kind):
                if f.name not in section:
                    continue
                value = section[f.name]
                if isinstance(f.default, tuple):
                    if not isinstance(value, list) or not all(isinstance(x, str) for x in value):
                        raise ValueError(f"{name}.{f.name} expects an array of strings")
                    section[f.name] = tuple(value)
                elif f.default is not None and type(value) is not type(f.default) and not (
                    type(f.default) is float and type(value) is int
                ):
                    raise ValueError(f"Invalid type for {name}.{f.name}")
            raw[name] = kind(**section)
        return cls(**raw)
