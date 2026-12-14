from __future__ import annotations

import asyncio
import json
import time
from dataclasses import dataclass
from typing import Any, Awaitable, Callable

from camera_tracker.core.observability import latency_instrumentation
from . import llm_call
from . import provider_call_budget


@dataclass(slots=True)
class ProviderExecutionSuccess:
    response: Any
    usage: dict[str, Any] | None
    finish_reason: str | None
    latency_ms: float
    attempt_id: str | None


@dataclass(slots=True)
class ProviderExecutionFailure:
    kind: str
    latency_ms: float
    attempt_id: str | None
    error: Exception | None = None
    exception_fields: dict[str, object] | None = None


async def execute_provider_chat_completion(
    *,
    model: str,
    messages: list[dict[str, Any]],
    timeout_seconds: float,
    provider_budget_role: str,
    telemetry_role: str,
    telemetry_stage: str,
    correlation_id: str | None = None,
    max_output_tokens: int | None = None,
    response_format: dict[str, Any] | None = None,
    create_client_fn: Callable[[], Any] | None = None,
    client: Any | None = None,
    close_client: bool = True,
    extra_request_kwargs: dict[str, Any] | None = None,
    timing_markers: dict[str, float | None] | None = None,
    extract_exception_fields: Callable[[Exception], dict[str, object]] | None = None,
    classify_error_code_fn: Callable[[Exception], str] | None = None,
) -> ProviderExecutionSuccess | ProviderExecutionFailure:
    classify_error_code = classify_error_code_fn or llm_call.classify_llm_error

    try:
        reservation = provider_call_budget.reserve_or_raise(
            provider_budget_role,
            model=model,
        )
    except provider_call_budget.ProviderCallBudgetExceeded:
        return ProviderExecutionFailure(
            kind="budget_exhausted",
            latency_ms=0.0,
            attempt_id=None,
            error=None,
            exception_fields=None,
        )

    attempt_id = getattr(reservation, "attempt_id", None)
    invoke_started = time.perf_counter()
    started = time.perf_counter()
    attempt_context = latency_instrumentation.get_llm_attempt_context() or {}

    active_client = client
    owns_client = False
    try:
        if active_client is None:
            if create_client_fn is None:
                raise RuntimeError("create_client_fn_required_when_client_is_none")
            active_client = create_client_fn()
            owns_client = close_client
    except Exception as error:
        if isinstance(timing_markers, dict):
            timing_markers["provider_error_at"] = time.time()

        latency_ms = round((time.perf_counter() - started) * 1000.0, 3)
        error_code = classify_error_code(error)
        provider_call_budget.finalize_provider_call_attempt(
            reservation,
            outcome="error",
            latency_ms=latency_ms,
            usage=None,
            finish_reason=None,
            error_code=error_code,
        )

        exception_fields: dict[str, object] = {}
        if callable(extract_exception_fields):
            try:
                candidate = extract_exception_fields(error)
                if isinstance(candidate, dict):
                    exception_fields = candidate
            except Exception:
                exception_fields = {}

        latency_instrumentation.emit_event(
            "llm_request_completed",
            stage=telemetry_stage,
            duration_ms=round((time.perf_counter() - invoke_started) * 1000.0, 3),
            role=telemetry_role,
            provider="openai_compatible",
            model=model,
            timeout_seconds=timeout_seconds,
            attempt_number=attempt_context.get("attempt_number"),
            attempts_total=attempt_context.get("attempts_total"),
            retry_limit=attempt_context.get("retry_limit"),
            correlation_id=correlation_id,
            status="error",
            usage=None,
            finish_reason=None,
            error_code=error_code,
            error=f"{type(error).__name__}:{error}",
            **exception_fields,
        )

        return ProviderExecutionFailure(
            kind="runtime_error",
            latency_ms=latency_ms,
            attempt_id=attempt_id,
            error=error,
            exception_fields=exception_fields,
        )

    latency_instrumentation.emit_event(
        "llm_request_started",
        stage=telemetry_stage,
        duration_ms=0.0,
        role=telemetry_role,
        provider="openai_compatible",
        model=model,
        timeout_seconds=timeout_seconds,
        attempt_number=attempt_context.get("attempt_number"),
        attempts_total=attempt_context.get("attempts_total"),
        retry_limit=attempt_context.get("retry_limit"),
        correlation_id=correlation_id,
    )

    if isinstance(timing_markers, dict):
        timing_markers["provider_request_started_at"] = time.time()

    finish_reason: str | None = None
    usage_payload: dict[str, Any] | None = None

    try:
        request_kwargs: dict[str, Any] = {
            "model": model,
            "messages": messages,
        }
        if isinstance(max_output_tokens, int) and max_output_tokens > 0:
            request_kwargs["max_tokens"] = max_output_tokens
        if isinstance(response_format, dict):
            request_kwargs["response_format"] = dict(response_format)
        if isinstance(extra_request_kwargs, dict):
            request_kwargs.update(extra_request_kwargs)

        response = await asyncio.wait_for(
            active_client.chat.completions.create(**request_kwargs),
            timeout=timeout_seconds,
        )

        if isinstance(timing_markers, dict):
            timing_markers["provider_response_completed_at"] = time.time()

        usage_payload = llm_call.extract_usage_dict(response)
        finish_reason_value = getattr(response.choices[0], "finish_reason", None) if response.choices else None
        if isinstance(finish_reason_value, str):
            finish_reason = finish_reason_value

        latency_ms = round((time.perf_counter() - started) * 1000.0, 3)
        provider_call_budget.finalize_provider_call_attempt(
            reservation,
            outcome="ok",
            latency_ms=latency_ms,
            usage=usage_payload,
            finish_reason=finish_reason,
        )
        latency_instrumentation.emit_event(
            "llm_request_completed",
            stage=telemetry_stage,
            duration_ms=round((time.perf_counter() - invoke_started) * 1000.0, 3),
            role=telemetry_role,
            provider="openai_compatible",
            model=model,
            timeout_seconds=timeout_seconds,
            attempt_number=attempt_context.get("attempt_number"),
            attempts_total=attempt_context.get("attempts_total"),
            retry_limit=attempt_context.get("retry_limit"),
            correlation_id=correlation_id,
            status="ok",
            usage=usage_payload,
            finish_reason=finish_reason,
        )

        return ProviderExecutionSuccess(
            response=response,
            usage=usage_payload,
            finish_reason=finish_reason,
            latency_ms=latency_ms,
            attempt_id=attempt_id,
        )
    except asyncio.TimeoutError:
        if isinstance(timing_markers, dict):
            timing_markers["provider_timeout_at"] = time.time()

        latency_ms = round((time.perf_counter() - started) * 1000.0, 3)
        provider_call_budget.finalize_provider_call_attempt(
            reservation,
            outcome="error",
            latency_ms=latency_ms,
            usage=usage_payload,
            finish_reason=finish_reason,
            error_code="timeout",
        )
        latency_instrumentation.emit_event(
            "llm_request_completed",
            stage=telemetry_stage,
            duration_ms=round((time.perf_counter() - invoke_started) * 1000.0, 3),
            role=telemetry_role,
            provider="openai_compatible",
            model=model,
            timeout_seconds=timeout_seconds,
            attempt_number=attempt_context.get("attempt_number"),
            attempts_total=attempt_context.get("attempts_total"),
            retry_limit=attempt_context.get("retry_limit"),
            correlation_id=correlation_id,
            status="error",
            usage=usage_payload,
            finish_reason=finish_reason,
            error_code="timeout",
            error="TimeoutError:provider_request_timeout",
        )

        return ProviderExecutionFailure(
            kind="timeout",
            latency_ms=latency_ms,
            attempt_id=attempt_id,
            error=None,
            exception_fields=None,
        )
    except Exception as error:
        if isinstance(timing_markers, dict):
            timing_markers["provider_error_at"] = time.time()

        latency_ms = round((time.perf_counter() - started) * 1000.0, 3)
        error_code = classify_error_code(error)
        provider_call_budget.finalize_provider_call_attempt(
            reservation,
            outcome="error",
            latency_ms=latency_ms,
            usage=usage_payload,
            finish_reason=finish_reason,
            error_code=error_code,
        )

        exception_fields: dict[str, object] = {}
        if callable(extract_exception_fields):
            try:
                candidate = extract_exception_fields(error)
                if isinstance(candidate, dict):
                    exception_fields = candidate
            except Exception:
                exception_fields = {}

        latency_instrumentation.emit_event(
            "llm_request_completed",
            stage=telemetry_stage,
            duration_ms=round((time.perf_counter() - invoke_started) * 1000.0, 3),
            role=telemetry_role,
            provider="openai_compatible",
            model=model,
            timeout_seconds=timeout_seconds,
            attempt_number=attempt_context.get("attempt_number"),
            attempts_total=attempt_context.get("attempts_total"),
            retry_limit=attempt_context.get("retry_limit"),
            correlation_id=correlation_id,
            status="error",
            usage=usage_payload,
            finish_reason=finish_reason,
            error_code=error_code,
            error=f"{type(error).__name__}:{error}",
            **exception_fields,
        )

        return ProviderExecutionFailure(
            kind="runtime_error",
            latency_ms=latency_ms,
            attempt_id=attempt_id,
            error=error,
            exception_fields=exception_fields,
        )
    finally:
        if owns_client:
            close_method = getattr(active_client, "close", None)
            if callable(close_method):
                close_result = close_method()
                if asyncio.iscoroutine(close_result):
                    await close_result


def parse_response_json_object(response: Any) -> tuple[dict[str, Any] | None, str | None]:
    if not getattr(response, "choices", None):
        return None, "llm_empty_response"

    finish_reason = getattr(response.choices[0], "finish_reason", None)
    if finish_reason == "length":
        return None, "llm_output_truncated"

    content = response.choices[0].message.content or ""
    parsed = llm_call.extract_json_object(content)
    if not isinstance(parsed, dict):
        return None, "llm_invalid_json_response"

    return parsed, None


async def invoke_json_chat_completion(
    *,
    model: str,
    system_prompt: str,
    user_content: str | list[dict[str, Any]],
    timeout_seconds: float,
    max_output_tokens: int | None,
    provider_budget_role: str,
    telemetry_role: str,
    telemetry_stage: str,
    create_client_fn: Callable[[], Any],
    response_format: dict[str, Any] | None = None,
    extra_request_kwargs: dict[str, Any] | None = None,
) -> tuple[dict[str, Any], dict[str, Any]]:
    provider_result = await execute_provider_chat_completion(
        model=model,
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_content},
        ],
        timeout_seconds=timeout_seconds,
        provider_budget_role=provider_budget_role,
        telemetry_role=telemetry_role,
        telemetry_stage=telemetry_stage,
        correlation_id=None,
        max_output_tokens=max_output_tokens,
        response_format=(dict(response_format) if isinstance(response_format, dict) else None),
        create_client_fn=create_client_fn,
        extra_request_kwargs=extra_request_kwargs,
    )

    if isinstance(provider_result, ProviderExecutionFailure):
        if provider_result.kind == "budget_exhausted":
            raise RuntimeError("budget_exhausted")
        if provider_result.kind == "timeout":
            raise asyncio.TimeoutError("provider_request_timeout")
        if isinstance(provider_result.error, Exception):
            raise provider_result.error
        raise RuntimeError("provider_runtime_error")

    parsed, parse_error = parse_response_json_object(provider_result.response)
    if not isinstance(parsed, dict):
        raise RuntimeError(parse_error or "llm_invalid_json_response")

    return parsed, {
        "usage": provider_result.usage,
        "finish_reason": provider_result.finish_reason,
    }


def run_llm_retry_loop(
    *,
    invoke: Callable[[], Awaitable[dict[str, Any]]],
    model: str,
    timeout_seconds: float,
    retry_limit: int,
    retry_backoff_seconds: float,
    classify_error_fn: Callable[[Exception], str],
    telemetry_role: str,
    telemetry_stage: str,
) -> tuple[dict[str, Any] | None, dict[str, Any]]:
    attempts = retry_limit + 1
    last_error: str | None = None
    last_error_code: str | None = None
    started = time.perf_counter()

    for attempt_index in range(attempts):
        attempt_started = time.perf_counter()
        previous_attempt_context = latency_instrumentation.set_llm_attempt_context(
            {
                "attempt_number": attempt_index + 1,
                "attempts_total": attempts,
                "retry_limit": retry_limit,
            }
        )
        try:
            payload = asyncio.run(invoke())
            usage = None
            finish_reason = None
            provider_meta = payload.get("__provider_meta") if isinstance(payload, dict) else None
            if isinstance(provider_meta, dict):
                if isinstance(provider_meta.get("usage"), dict):
                    usage = provider_meta.get("usage")
                if isinstance(provider_meta.get("finish_reason"), str):
                    finish_reason = provider_meta.get("finish_reason")

            latency_instrumentation.emit_event(
                "llm_attempt_completed",
                stage=telemetry_stage,
                duration_ms=round((time.perf_counter() - attempt_started) * 1000.0, 3),
                role=telemetry_role,
                provider="openai_compatible",
                model=model,
                timeout_seconds=timeout_seconds,
                attempt_number=attempt_index + 1,
                attempts_total=attempts,
                retry_limit=retry_limit,
                status="ok",
                usage=usage,
                finish_reason=finish_reason,
            )
            latency_ms = round((time.perf_counter() - started) * 1000.0, 3)
            return payload, {
                "status": "ok",
                "model": model,
                "latency_ms": latency_ms,
                "error": None,
                "error_code": None,
                "attempts": attempt_index + 1,
                "retry_count": attempt_index,
                "finish_reason": finish_reason,
                "usage": usage,
            }
        except Exception as error:
            last_error_code = classify_error_fn(error)
            last_error = f"{type(error).__name__}:{error}"
            latency_instrumentation.emit_event(
                "llm_attempt_completed",
                stage=telemetry_stage,
                duration_ms=round((time.perf_counter() - attempt_started) * 1000.0, 3),
                role=telemetry_role,
                provider="openai_compatible",
                model=model,
                timeout_seconds=timeout_seconds,
                attempt_number=attempt_index + 1,
                attempts_total=attempts,
                retry_limit=retry_limit,
                status="error",
                error_code=last_error_code,
                error=last_error,
            )
            has_more_attempts = attempt_index < attempts - 1
            if has_more_attempts and retry_backoff_seconds > 0:
                time.sleep(retry_backoff_seconds * (2**attempt_index))
        finally:
            latency_instrumentation.set_llm_attempt_context(previous_attempt_context)

    latency_ms = round((time.perf_counter() - started) * 1000.0, 3)
    return None, {
        "status": "error",
        "model": model,
        "latency_ms": latency_ms,
        "error": last_error or "unknown_error",
        "error_code": last_error_code or "runtime_error",
        "attempts": attempts,
        "retry_count": max(0, attempts - 1),
        "finish_reason": None,
        "usage": None,
    }
