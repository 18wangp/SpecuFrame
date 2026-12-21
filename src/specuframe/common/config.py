"""Shared parsing and validation for per-request generation options."""


def parse_bool(value):
    if isinstance(value, bool):
        return value
    text = str(value).strip().lower()
    if text in {"true", "1", "yes", "on"}:
        return True
    if text in {"false", "0", "no", "off"}:
        return False
    raise ValueError(f"Expected true or false, got {value!r}")


def resolve_temperature(value, *, enable_thinking: bool) -> float:
    """Qwen3.8 model-card temperatures; explicit numeric overrides remain supported."""
    if isinstance(value, str) and value.strip().lower() == "auto":
        return 1.0 if enable_thinking else 0.7
    if isinstance(value, bool):
        raise ValueError("temperature must be auto or a number")
    return float(value)


def validate_generation(config):
    if type(config.enable_thinking) is not bool:
        raise ValueError("enable_thinking must be a boolean")
    if type(config.max_tokens) is not int or config.max_tokens <= 0:
        raise ValueError("max_tokens must be a positive integer")
    provider = getattr(config, "provider", "qwen")
    if provider not in {"qwen", "qwen4", "deepseek"}:
        raise ValueError("provider must be qwen, qwen4 or deepseek")
    efforts = ({"", "low", "high", "max"} if provider == "deepseek" else
               {"", "low", "high", "xhigh"} if provider == "qwen4" else
               {"", "low", "medium", "xhigh"})
    if config.reasoning_effort not in efforts:
        raise ValueError(f"Unsupported reasoning_effort for {provider}: {config.reasoning_effort}")
