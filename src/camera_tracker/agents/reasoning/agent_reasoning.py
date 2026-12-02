from __future__ import annotations

import asyncio
import json
from typing import Any, Awaitable, Callable

from camera_tracker.core.providers import llm_execution
from camera_tracker.core.providers import llm_call
from camera_tracker.core.providers import provider_call_budget

DEFAULT_OPENAI_BASE_URL = "https://128.171.10.83:9443/v1"
DEFAULT_REASONING_AGENT_MODEL = "gpt-oss-120b"
DEFAULT_LLM_TIMEOUT_SECONDS = 8.0
DEFAULT_LLM_RETRY_LIMIT = 1
DEFAULT_LLM_RETRY_BACKOFF_SECONDS = 0.1
DEFAULT_REASONING_AGENT_MAX_OUTPUT_TOKENS = 512
DEFAULT_REASONING_SYSTEM_PROMPT = (
    "You are the Reasoning/Decision-Support Agent. Synthesize observation summaries and evidence "
    "into an explainable operator-facing assessment. Do not infer hostile intent from movement alone. "
    "Return strict JSON with keys: assessment_label, summary, rationale, recommendation, "
    "supporting_observation_ids, uncertainties, limitations, alternative_interpretations, "
    "missing_evidence, contradictory_evidence, request_more_observations. "
    "Keep assessment and rationale concise, but preserve quality and all material alternative interpretations, "
    "limitations, missing evidence, contradictory evidence, and relevant supporting observation IDs. "
    "Return JSON only, with no Markdown or unnecessary explanation."
)


def validate_reasoning_llm_payload(
    payload: dict[str, Any],
    track_id: str,
    created_at: float,
    valid_observation_ids: set[str],
) -> tuple[dict[str, Any], bool]:
    label = llm_call.coerce_str(payload.get("assessment_label"), "requires_more_observation")
    if label not in {"stable_motion", "requires_review", "requires_more_observation"}:
        label = "requires_more_observation"

    supporting_ids = [
        item for item in llm_call.coerce_str_list(payload.get("supporting_observation_ids"))
        if item in valid_observation_ids
    ]

    request_more_observations = llm_call.coerce_bool(
        payload.get("request_more_observations"),
        default=(label == "requires_more_observation"),
    )

    assessment = {
        "track_id": track_id,
        "created_at": created_at,
        "assessment_label": label,
        "summary": llm_call.coerce_str(payload.get("summary"), "Reasoning agent produced no summary."),
        "rationale": llm_call.coerce_str(payload.get("rationale"), "No rationale provided."),
        "recommendation": llm_call.coerce_str(payload.get("recommendation"), "requires_operator_review"),
        "supporting_observation_ids": supporting_ids,
        "uncertainties": llm_call.coerce_str_list(payload.get("uncertainties")),
        "limitations": llm_call.coerce_str_list(payload.get("limitations")),
        "alternative_interpretations": llm_call.coerce_str_list(payload.get("alternative_interpretations")),
        "missing_evidence": llm_call.coerce_str_list(payload.get("missing_evidence")),
        "contradictory_evidence": llm_call.coerce_str_list(payload.get("contradictory_evidence")),
        "source_agent": "reasoning",
        "score": None,
        "score_method": None,
    }

    return assessment, request_more_observations


def build_reasoning_handoff_payload(
    track_id: str,
    created_at: float,
    summary: dict[str, Any],
    history_records: list[dict[str, Any]],
) -> tuple[dict[str, Any], dict[str, Any]]:
    if not isinstance(summary, dict):
        raise ValueError("observation_summary must be a dict")
    if not isinstance(history_records, list):
        raise ValueError("history_records must be a list")

    summary_supporting_ids = summary.get("supporting_observation_ids")
    if not isinstance(summary_supporting_ids, list):
        raise ValueError("supporting_observation_ids must be a list")

    valid_history_ids: set[str] = set()
    normalized_history_records: list[dict[str, Any]] = []
    for record in history_records:
        if not isinstance(record, dict):
            raise ValueError("history record must be an object")
        observation_id = record.get("observation_id")
        if not isinstance(observation_id, str) or not observation_id.strip():
            raise ValueError("history record missing observation_id")
        valid_history_ids.add(observation_id)
        normalized_history_records.append(record)

    normalized_supporting_ids = [
        item
        for item in llm_call.coerce_str_list(summary_supporting_ids)
        if item in valid_history_ids
    ]
    if not normalized_supporting_ids:
        raise ValueError("no valid supporting observation ids for reasoning handoff")

    normalized_summary = dict(summary)
    normalized_summary["supporting_observation_ids"] = normalized_supporting_ids

    handoff_payload = {
        "track_id": track_id,
        "created_at": created_at,
        "observation_summary": normalized_summary,
        "history_records": normalized_history_records,
    }
    return handoff_payload, {
        "status": "ok",
        "error": None,
        "error_code": None,
    }


async def invoke_llm_json_response(
    *,
    model: str,
    system_prompt: str,
    user_payload: dict[str, Any],
    timeout_seconds: float,
) -> dict[str, Any]:
    parsed, _ = await llm_execution.invoke_json_chat_completion(
        model=model,
        system_prompt=system_prompt,
        user_content=json.dumps(user_payload),
        timeout_seconds=timeout_seconds,
        max_output_tokens=llm_call.resolve_max_output_tokens(
            "REASONING_AGENT_MAX_OUTPUT_TOKENS",
            DEFAULT_REASONING_AGENT_MAX_OUTPUT_TOKENS,
        ),
        provider_budget_role=provider_call_budget.ROLE_REASONING_TEXT,
        telemetry_role="reasoning_agent",
        telemetry_stage="reasoning_agent_llm_request",
        create_client_fn=lambda: llm_call.create_openai_client(DEFAULT_OPENAI_BASE_URL),
    )
    return parsed


def call_reasoning_agent_with_retry(
    user_payload: dict[str, Any],
    *,
    invoke_fn: Callable[..., Awaitable[dict[str, Any]]] | None = None,
    model: str | None = None,
    timeout_seconds: float | None = None,
    retry_limit: int | None = None,
    retry_backoff_seconds: float | None = None,
    classify_error_fn: Callable[[Exception], str] | None = None,
    system_prompt: str | None = None,
) -> tuple[dict[str, Any] | None, dict[str, Any]]:
    invoke = invoke_fn or invoke_llm_json_response
    selected_model = model or llm_call.resolve_model("REASONING_AGENT_MODEL", DEFAULT_REASONING_AGENT_MODEL)
    selected_timeout = llm_call.resolve_timeout_seconds(DEFAULT_LLM_TIMEOUT_SECONDS) if timeout_seconds is None else float(timeout_seconds)
    selected_retry_limit = llm_call.resolve_retry_limit(DEFAULT_LLM_RETRY_LIMIT) if retry_limit is None else int(retry_limit)
    selected_backoff = llm_call.resolve_retry_backoff_seconds(DEFAULT_LLM_RETRY_BACKOFF_SECONDS) if retry_backoff_seconds is None else float(retry_backoff_seconds)
    classify_error = classify_error_fn or llm_call.classify_llm_error
    selected_prompt = system_prompt or DEFAULT_REASONING_SYSTEM_PROMPT

    payload, meta = llm_execution.run_llm_retry_loop(
        invoke=lambda: invoke(
            model=selected_model,
            system_prompt=selected_prompt,
            user_payload=user_payload,
            timeout_seconds=selected_timeout,
        ),
        model=selected_model,
        timeout_seconds=selected_timeout,
        retry_limit=selected_retry_limit,
        retry_backoff_seconds=selected_backoff,
        classify_error_fn=classify_error,
        telemetry_role="reasoning_agent",
        telemetry_stage="reasoning_agent_llm_attempt",
    )
    compact_meta = {
        "status": meta.get("status"),
        "model": meta.get("model"),
        "latency_ms": meta.get("latency_ms"),
        "error": meta.get("error"),
        "error_code": meta.get("error_code"),
        "attempts": meta.get("attempts"),
        "retry_count": meta.get("retry_count"),
    }
    return payload, compact_meta
