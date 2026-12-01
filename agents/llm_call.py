from __future__ import annotations

import json
import os
from typing import Any

from dotenv import load_dotenv
from openai import AsyncOpenAI


def resolve_model(env_name: str, default_model: str) -> str:
    load_dotenv()
    value = os.getenv(env_name)
    if isinstance(value, str) and value.strip():
        return value.strip()
    return default_model


def resolve_timeout_seconds(default_value: float) -> float:
    value = os.getenv("DASHBOARD_AGENT_LLM_TIMEOUT_SECONDS")
    if value is None:
        return default_value
    try:
        timeout = float(value)
    except ValueError:
        return default_value
    if timeout <= 0:
        return default_value
    return timeout


def resolve_retry_limit(default_value: int) -> int:
    value = os.getenv("DASHBOARD_AGENT_LLM_RETRY_LIMIT")
    if value is None:
        return default_value
    try:
        retry_limit = int(value)
    except ValueError:
        return default_value
    if retry_limit < 0:
        return default_value
    return retry_limit


def resolve_retry_backoff_seconds(default_value: float) -> float:
    value = os.getenv("DASHBOARD_AGENT_LLM_RETRY_BACKOFF_SECONDS")
    if value is None:
        return default_value
    try:
        backoff_seconds = float(value)
    except ValueError:
        return default_value
    if backoff_seconds < 0:
        return default_value
    return backoff_seconds


def resolve_max_output_tokens(env_name: str, default_value: int | None = None) -> int | None:
    value = os.getenv(env_name)
    if value is None:
        return default_value if isinstance(default_value, int) and default_value > 0 else None

    raw = value.strip()
    if not raw:
        return default_value if isinstance(default_value, int) and default_value > 0 else None

    try:
        max_tokens = int(raw)
    except ValueError:
        return default_value if isinstance(default_value, int) and default_value > 0 else None

    if max_tokens <= 0:
        return default_value if isinstance(default_value, int) and default_value > 0 else None
    return max_tokens


def classify_llm_error(error: Exception) -> str:
    text = f"{type(error).__name__}:{error}".lower()
    if "budget_exhausted" in text or "provider_call_budget_exhausted" in text:
        return "budget_exhausted"
    if "llm_output_truncated" in text or "output_truncated" in text:
        return "output_truncated"
    if "timeout" in text:
        return "timeout"
    if "api_key" in text or "unauthorized" in text or "authentication" in text:
        return "authentication"
    if "llm_invalid_json_response" in text or "json" in text:
        return "invalid_response_format"
    if "llm_empty_response" in text or "empty_response" in text:
        return "empty_response"
    return "runtime_error"


def create_openai_client(
    default_openai_base_url: str,
    *,
    max_retries: int | None = None,
    http_client: Any | None = None,
) -> AsyncOpenAI:
    load_dotenv()
    api_key = os.getenv("OPENROUTER_API_KEY")
    if not api_key:
        raise RuntimeError("OPENROUTER_API_KEY is not set")
    base_url = os.getenv("OPENAI_BASE_URL", default_openai_base_url)
    kwargs: dict[str, Any] = {
        "base_url": base_url,
        "api_key": api_key,
    }
    if isinstance(max_retries, int):
        kwargs["max_retries"] = max_retries
    if http_client is not None:
        kwargs["http_client"] = http_client
    return AsyncOpenAI(**kwargs)


def extract_json_object(raw_text: str) -> dict | None:
    text = raw_text.strip()
    if not text:
        return None

    if text.startswith("```"):
        blocks = text.split("```")
        text = ""
        for block in blocks:
            candidate = block.strip()
            if candidate.startswith("json"):
                candidate = candidate[4:].strip()
            if candidate.startswith("{") and candidate.endswith("}"):
                text = candidate
                break
        if not text:
            return None

    try:
        payload = json.loads(text)
    except json.JSONDecodeError:
        return None

    if not isinstance(payload, dict):
        return None
    return payload


def coerce_str_list(value: Any) -> list[str]:
    if not isinstance(value, list):
        return []
    result: list[str] = []
    for item in value:
        if isinstance(item, str) and item.strip():
            result.append(item.strip())
    return result


def coerce_bool(value: Any, default: bool = False) -> bool:
    if isinstance(value, bool):
        return value
    return default


def coerce_str(value: Any, default: str) -> str:
    if isinstance(value, str) and value.strip():
        return value.strip()
    return default


def _extract_completion_tokens_details(usage: Any) -> dict[str, int] | None:
    details = getattr(usage, "completion_tokens_details", None)
    if details is None:
        return None

    output: dict[str, int] = {}
    if isinstance(details, dict):
        for key, value in details.items():
            if isinstance(key, str) and isinstance(value, int):
                output[key] = value
    else:
        for key in (
            "reasoning_tokens",
            "accepted_prediction_tokens",
            "rejected_prediction_tokens",
            "audio_tokens",
        ):
            value = getattr(details, key, None)
            if isinstance(value, int):
                output[key] = value

    if output:
        return output
    return None


def extract_usage_dict(response: Any) -> dict[str, Any] | None:
    usage = getattr(response, "usage", None)
    if usage is None:
        return None

    payload: dict[str, Any] = {}
    for field in ("prompt_tokens", "completion_tokens", "total_tokens"):
        value = getattr(usage, field, None)
        if isinstance(value, int):
            payload[field] = value

    completion_tokens_details = _extract_completion_tokens_details(usage)
    if isinstance(completion_tokens_details, dict):
        payload["completion_tokens_details"] = completion_tokens_details
        reasoning_tokens = completion_tokens_details.get("reasoning_tokens")
        if isinstance(reasoning_tokens, int):
            payload["reasoning_tokens"] = reasoning_tokens
    else:
        reasoning_tokens = getattr(usage, "reasoning_tokens", None)
        if isinstance(reasoning_tokens, int):
            payload["reasoning_tokens"] = reasoning_tokens

    if not payload:
        return None
    return payload
