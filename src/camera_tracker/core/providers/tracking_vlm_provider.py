from __future__ import annotations

import asyncio
from dataclasses import dataclass
from typing import Any

from camera_tracker.core.providers import llm_execution
from camera_tracker.core.providers import llm_call
from camera_tracker.core.providers import provider_call_budget


@dataclass(slots=True)
class TrackingProviderSuccess:
    response: Any
    usage: dict[str, Any] | None
    latency_ms: float
    attempt_id: str | None


@dataclass(slots=True)
class TrackingProviderFailure:
    kind: str
    latency_ms: float
    attempt_id: str | None
    exception: Exception | None = None
    exception_fields: dict[str, object] | None = None


async def execute_tracking_vlm_request(
    *,
    client: Any,
    model: str,
    messages: list[dict[str, Any]],
    timeout_seconds: float,
    correlation_id: str | None,
    max_output_tokens: int | None = None,
    response_format: dict[str, Any] | None = None,
    extra_request_kwargs: dict[str, Any] | None = None,
    timing_markers: dict[str, float | None] | None = None,
    extract_exception_fields: Any = None,
) -> TrackingProviderSuccess | TrackingProviderFailure:
    provider_result = await llm_execution.execute_provider_chat_completion(
        model=model,
        messages=messages,
        timeout_seconds=timeout_seconds,
        provider_budget_role=provider_call_budget.ROLE_TRACKING_VLM,
        telemetry_role="tracking_agent",
        telemetry_stage="tracking_agent_llm_request",
        correlation_id=correlation_id,
        max_output_tokens=max_output_tokens,
        response_format=response_format,
        extra_request_kwargs=extra_request_kwargs,
        client=client,
        close_client=False,
        timing_markers=timing_markers,
        extract_exception_fields=extract_exception_fields,
        classify_error_code_fn=lambda _error: "runtime_error",
    )

    if isinstance(provider_result, llm_execution.ProviderExecutionFailure):
        return TrackingProviderFailure(
            kind=provider_result.kind,
            latency_ms=provider_result.latency_ms,
            attempt_id=provider_result.attempt_id,
            exception=provider_result.error,
            exception_fields=provider_result.exception_fields,
        )

    return TrackingProviderSuccess(
        response=provider_result.response,
        usage=provider_result.usage,
        latency_ms=provider_result.latency_ms,
        attempt_id=provider_result.attempt_id,
    )
