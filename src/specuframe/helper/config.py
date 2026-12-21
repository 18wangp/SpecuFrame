"""Planner configuration shared by the CLI and Python API."""

from dataclasses import dataclass
from pathlib import Path
import math

from ..common.principles import validate_prompt_settings
from ..common.config import resolve_temperature, validate_generation


@dataclass(frozen=True, kw_only=True)
class PlannerConfig:
    instruction: str
    work_dir: Path
    session_context: str = ""
    prompt_profile: str = "general"
    user_preferences: str = ""
    operation_preferences: str = ""
    advice_mode: str = "always"  # General profile, ordinary reviews only.
    provider: str = "qwen"
    harness: str = "direct"
    base_url: str = "http://127.0.0.1:8002/v1"
    model: str = "qwen3.8-27b"
    api_key_env: str = "MOBILE_AGENT_API_KEY"
    image_transport: str = "file"
    app_note: str = ""
    direct_api: bool = True
    prefetch_wait_ms: int = 300
    prefetch_images: bool = True  # Python helper only, after initial planning.
    inline_last_image: bool = True  # Send the newest review screenshot with Messages.
    async_web: bool = False
    web_budget_enabled: bool = False
    temperature: float | str = "auto"
    final_enable_thinking: bool | None = None  # None inherits review_enable_thinking.
    review_enable_thinking: bool = True  # Ordinary reviews, including step zero in the general profile.
    enable_thinking: bool = True
    reasoning_effort: str = "low"
    max_tokens: int = 4096
    timeout: float = 180.0
    max_retries: int = 3
    verification_mode: str = "off"
    reuse_finish_context: bool | None = None  # Delegate reuses the last published review by default.
    verification_summary_interval: int = 8  # Delegate + shared context. Zero disables.
    verification_action_delta: bool = False
    verification_include_answer: bool = True
    finish_enable_thinking: bool = False
    handoff_enable_thinking: bool = False

    def __post_init__(self):
        validate_generation(self)
        validate_prompt_settings(self.prompt_profile, self.user_preferences)
        if not isinstance(self.session_context, str):
            raise ValueError("session_context must be a string")
        if not isinstance(self.operation_preferences, str):
            raise ValueError("operation_preferences must be a string")
        if self.advice_mode not in ("optional", "always"):
            raise ValueError("advice_mode must be optional or always")
        if self.verification_mode not in ("off", "independent", "reuse", "delegate"):
            raise ValueError("verification_mode must be off, independent, reuse or delegate")
        if self.reuse_finish_context is None:
            object.__setattr__(self, "reuse_finish_context", self.verification_mode == "delegate")
        elif type(self.reuse_finish_context) is not bool or (self.reuse_finish_context and self.verification_mode != "delegate"):
            raise ValueError("reuse_finish_context requires delegated finish")
        if self.verification_mode != "off" and self.harness != "python":
            raise ValueError("Completion verification requires the Python helper")
        if type(self.verification_summary_interval) is not int or self.verification_summary_interval < 0:
            raise ValueError("verification_summary_interval must be a nonnegative integer")
        if type(self.verification_include_answer) is not bool or type(self.verification_action_delta) is not bool:
            raise ValueError("Verification input flags must be boolean")
        if self.verification_action_delta and not self.reuse_finish_context:
            raise ValueError("verification_action_delta requires reuse_finish_context")
        if not self.verification_include_answer and self.verification_mode != "delegate":
            raise ValueError("Hiding answer requires delegate mode")
        if type(self.handoff_enable_thinking) is not bool:
            raise ValueError("handoff_enable_thinking must be boolean")
        if self.handoff_enable_thinking and (
            self.verification_mode != "delegate" or not self.enable_thinking or not self.reasoning_effort
        ):
            raise ValueError("handoff_enable_thinking requires delegate mode, enable_thinking and reasoning_effort")
        if type(self.finish_enable_thinking) is not bool:
            raise ValueError("finish_enable_thinking must be boolean")
        if self.finish_enable_thinking and (
            self.verification_mode != "delegate" or not self.enable_thinking or not self.reasoning_effort
        ):
            raise ValueError("finish_enable_thinking requires delegate mode, enable_thinking and reasoning_effort")
        if self.final_enable_thinking is not None and type(self.final_enable_thinking) is not bool:
            raise ValueError("final_enable_thinking must be boolean or None")
        if type(self.review_enable_thinking) is not bool:
            raise ValueError("review_enable_thinking must be boolean")
        if self.final_enable_thinking is None:
            object.__setattr__(self, "final_enable_thinking", self.review_enable_thinking)
        if self.harness not in {"direct", "dsh", "python"}:
            raise ValueError("harness must be direct, dsh or python")
        if self.harness == "dsh" and self.provider != "deepseek":
            raise ValueError("The DSH helper requires provider=deepseek")
        if self.harness == "python" and self.provider not in {"deepseek", "qwen"}:
            raise ValueError("The Python helper requires provider=deepseek or qwen")
        if self.harness == "python" and self.provider == "qwen":
            if self.image_transport != "data_url":
                raise ValueError("Qwen Messages requires data_url image transport")
            if self.enable_thinking and not self.reasoning_effort:
                raise ValueError("Set reasoning_effort for Qwen Messages thinking")
        if self.image_transport not in {"file", "data_url"}:
            raise ValueError("image_transport must be file or data_url")
        if self.provider == "deepseek" and self.image_transport != "data_url":
            raise ValueError("DeepSeek requires data_url image transport; local file URLs are not accessible")
        if type(self.direct_api) is not bool:
            raise ValueError("direct_api must be boolean")
        if type(self.prefetch_wait_ms) is not int or self.prefetch_wait_ms < 0:
            raise ValueError("prefetch_wait_ms must be a nonnegative integer")
        if type(self.prefetch_images) is not bool:
            raise ValueError("prefetch_images must be boolean")
        if type(self.inline_last_image) is not bool:
            raise ValueError("inline_last_image must be boolean")
        for name in ("async_web", "web_budget_enabled"):
            if type(getattr(self, name)) is not bool:
                raise ValueError(f"{name} must be boolean")
        object.__setattr__(self, "temperature", resolve_temperature(self.temperature, enable_thinking=self.enable_thinking))
        for key in ("instruction", "base_url", "model", "api_key_env"):
            if not isinstance(getattr(self, key), str) or not getattr(self, key).strip():
                raise ValueError(f"{key} must be nonempty")
        if type(self.max_retries) is not int or self.max_retries <= 0:
            raise ValueError("max_retries must be a positive integer")
        if not math.isfinite(self.timeout) or self.timeout <= 0:
            raise ValueError("timeout must be positive and finite")
        if not math.isfinite(self.temperature) or self.temperature < 0:
            raise ValueError("temperature must be nonnegative and finite")
        object.__setattr__(self, "work_dir", Path(self.work_dir).expanduser().resolve())
