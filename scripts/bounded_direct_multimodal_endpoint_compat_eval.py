from __future__ import annotations

import argparse
import json
import os
import statistics
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import httpx
from dotenv import load_dotenv


REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_EXPERIMENTS_DIR = REPO_ROOT / "docs" / "experiments"
DEFAULT_REVIEWS_DIR = REPO_ROOT / "docs" / "reviews"

MAX_TOTAL_ATTEMPTS = 20
STAGE_CAPS = {
    "stage_a": 4,
    "stage_b": 6,
    "stage_c": 8,
    "stage_d": 2,
}

RED_SQUARE_IMAGE_BASE64 = (
    "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAIAAACQd1PeAAAADUlEQVR42mP8z8BQDwAFgwJ/lJziGQAAAABJRU5ErkJggg=="
)
RED_SQUARE_DATA_URL = f"data:image/png;base64,{RED_SQUARE_IMAGE_BASE64}"

VISUAL_PROMPT = "Look at the image and answer with one word: what is the dominant color of the square?"
JSON_PROMPT = (
    "Return a JSON object with exactly one key named dominant_color and a short string value. "
    "Return JSON only."
)

STRICT_SCHEMA = {
    "type": "object",
    "additionalProperties": False,
    "properties": {
        "dominant_color": {
            "type": "string",
            "minLength": 1,
        }
    },
    "required": ["dominant_color"],
}

GATEWAY_REFERENCE_STATS: dict[str, dict[str, Any]] = {
    "gpt-4.1-nano": {
        "endpoints": ["chat", "responses", "stored_responses"],
        "input_price": 0.10,
        "output_price": 0.40,
        "p50_seconds": 1.1,
        "p90_seconds": 1.5,
        "success_rate_percent": 100.0,
    },
    "claude-haiku-5.5": {
        "endpoints": ["chat", "responses", "messages"],
        "input_price": 0.10,
        "output_price": 0.50,
        "p50_seconds": 1.5,
        "p90_seconds": 2.4,
        "success_rate_percent": 100.0,
    },
    "gemini-3.5-flash-lite": {
        "endpoints": ["chat", "responses"],
        "input_price": 0.30,
        "output_price": 2.50,
        "p50_seconds": 1.0,
        "p90_seconds": 2.3,
        "success_rate_percent": 100.0,
    },
    "qwen-3.8-27b": {
        "endpoints": ["chat"],
        "input_price": 0.0,
        "output_price": 0.0,
        "p50_seconds": 6.5,
        "p90_seconds": 18.4,
        "success_rate_percent": 99.9,
    },
    "gpt-oss-120b": {
        "endpoints": ["chat"],
        "input_price": 0.0,
        "output_price": 0.0,
        "p50_seconds": 2.2,
        "p90_seconds": 3.0,
        "success_rate_percent": 99.9,
    },
    "qwen4-35b-a3b": {
        "endpoints": ["chat"],
        "input_price": 0.0,
        "output_price": 0.0,
        "p50_seconds": None,
        "p90_seconds": None,
        "success_rate_percent": None,
    },
    "gemma-4-12B-it": {
        "endpoints": ["chat"],
        "input_price": 0.0,
        "output_price": 0.0,
        "p50_seconds": None,
        "p90_seconds": None,
        "success_rate_percent": None,
    },
    "gemma-4-26B-A4B-it": {
        "endpoints": ["chat"],
        "input_price": 0.0,
        "output_price": 0.0,
        "p50_seconds": None,
        "p90_seconds": None,
        "success_rate_percent": None,
    },
    "gemma-4-31B-it": {
        "endpoints": ["chat"],
        "input_price": 0.0,
        "output_price": 0.0,
        "p50_seconds": None,
        "p90_seconds": None,
        "success_rate_percent": None,
    },
    "gemma-4-31B-it-jetstream": {
        "endpoints": ["chat"],
        "input_price": 0.0,
        "output_price": 0.0,
        "p50_seconds": None,
        "p90_seconds": None,
        "success_rate_percent": None,
    },
}


@dataclass(frozen=True)
class ProbeSpec:
    stage: str
    name: str
    model: str
    endpoint: str
    probe_kind: str
    include_image: bool
    expect_json: bool
    strict_schema: bool


def _ts() -> str:
    return datetime.now().strftime("%Y%m%d_%H%M%S")


def _write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")


def _append_jsonl(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(payload) + "\n")


def _sanitize_http_error_text(text: str | None) -> str | None:
    if not isinstance(text, str):
        return None
    sanitized = text.replace(os.getenv("OPENROUTER_API_KEY", ""), "[REDACTED_API_KEY]")
    return sanitized[:12000]


def _safe_int(value: Any) -> int | None:
    if isinstance(value, int):
        return value
    return None


def _estimate_cost(model: str, input_tokens: int | None, output_tokens: int | None) -> float | None:
    stats = GATEWAY_REFERENCE_STATS.get(model)
    if not isinstance(stats, dict):
        return None
    input_price = stats.get("input_price")
    output_price = stats.get("output_price")
    if not isinstance(input_tokens, int) or not isinstance(output_tokens, int):
        return None
    if not isinstance(input_price, (int, float)) or not isinstance(output_price, (int, float)):
        return None
    return ((input_tokens / 1_000_000.0) * float(input_price)) + ((output_tokens / 1_000_000.0) * float(output_price))


def _build_chat_payload(spec: ProbeSpec) -> dict[str, Any]:
    prompt = VISUAL_PROMPT if not spec.expect_json else JSON_PROMPT
    content: list[dict[str, Any]] = [{"type": "text", "text": prompt}]
    if spec.include_image:
        content.append({"type": "image_url", "image_url": {"url": RED_SQUARE_DATA_URL}})

    payload: dict[str, Any] = {
        "model": spec.model,
        "messages": [{"role": "user", "content": content}],
        "max_tokens": 256,
    }
    if spec.expect_json and not spec.strict_schema:
        payload["response_format"] = {"type": "json_object"}
    if spec.expect_json and spec.strict_schema:
        payload["response_format"] = {
            "type": "json_schema",
            "json_schema": {
                "name": "dominant_color_response",
                "strict": True,
                "schema": STRICT_SCHEMA,
            },
        }
    return payload


def _build_responses_payload(spec: ProbeSpec) -> dict[str, Any]:
    prompt = VISUAL_PROMPT if not spec.expect_json else JSON_PROMPT
    content: list[dict[str, Any]] = [{"type": "input_text", "text": prompt}]
    if spec.include_image:
        content.append({"type": "input_image", "image_url": RED_SQUARE_DATA_URL})

    payload: dict[str, Any] = {
        "model": spec.model,
        "input": [{"role": "user", "content": content}],
        "max_output_tokens": 256,
    }
    if spec.expect_json and not spec.strict_schema:
        payload["text"] = {"format": {"type": "json_object"}}
    if spec.expect_json and spec.strict_schema:
        payload["text"] = {
            "format": {
                "type": "json_schema",
                "name": "dominant_color_response",
                "strict": True,
                "schema": STRICT_SCHEMA,
            }
        }
    return payload


def _build_messages_payload(spec: ProbeSpec) -> dict[str, Any]:
    prompt = VISUAL_PROMPT if not spec.expect_json else JSON_PROMPT
    content: list[dict[str, Any]] = [{"type": "text", "text": prompt}]
    if spec.include_image:
        content.append(
            {
                "type": "image",
                "source": {
                    "type": "base64",
                    "media_type": "image/png",
                    "data": RED_SQUARE_IMAGE_BASE64,
                },
            }
        )

    payload: dict[str, Any] = {
        "model": spec.model,
        "max_tokens": 256,
        "messages": [{"role": "user", "content": content}],
    }
    return payload


def _extract_chat_response(raw: dict[str, Any]) -> tuple[str | None, str | None, bool, int | None, int | None, int | None]:
    choices = raw.get("choices")
    extracted: str | None = None
    finish_reason: str | None = None
    truncated = False
    if isinstance(choices, list) and choices and isinstance(choices[0], dict):
        first = choices[0]
        finish_reason_value = first.get("finish_reason")
        if isinstance(finish_reason_value, str):
            finish_reason = finish_reason_value
            truncated = finish_reason_value == "length"
        message = first.get("message")
        if isinstance(message, dict):
            content = message.get("content")
            if isinstance(content, str):
                extracted = content.strip() or None
            elif isinstance(content, list):
                parts: list[str] = []
                for item in content:
                    if isinstance(item, dict):
                        text = item.get("text")
                        if isinstance(text, str) and text.strip():
                            parts.append(text.strip())
                if parts:
                    extracted = "\n".join(parts)

    usage = raw.get("usage") if isinstance(raw.get("usage"), dict) else {}
    prompt_tokens = _safe_int(usage.get("prompt_tokens"))
    completion_tokens = _safe_int(usage.get("completion_tokens"))
    reasoning_tokens = _safe_int(usage.get("reasoning_tokens"))
    if reasoning_tokens is None and isinstance(usage.get("completion_tokens_details"), dict):
        reasoning_tokens = _safe_int(usage["completion_tokens_details"].get("reasoning_tokens"))

    return extracted, finish_reason, truncated, prompt_tokens, completion_tokens, reasoning_tokens


def _extract_responses_response(raw: dict[str, Any]) -> tuple[str | None, str | None, bool, int | None, int | None, int | None]:
    extracted: str | None = None
    finish_reason: str | None = None
    truncated = False

    output_text = raw.get("output_text")
    if isinstance(output_text, str) and output_text.strip():
        extracted = output_text.strip()

    if extracted is None:
        output = raw.get("output")
        if isinstance(output, list):
            parts: list[str] = []
            for block in output:
                if isinstance(block, dict):
                    content = block.get("content")
                    if isinstance(content, list):
                        for item in content:
                            if isinstance(item, dict):
                                if item.get("type") == "output_text" and isinstance(item.get("text"), str):
                                    text = item["text"].strip()
                                    if text:
                                        parts.append(text)
            if parts:
                extracted = "\n".join(parts)

    status = raw.get("status")
    if isinstance(status, str):
        finish_reason = status
        truncated = status in {"incomplete", "max_output_tokens"}

    usage = raw.get("usage") if isinstance(raw.get("usage"), dict) else {}
    prompt_tokens = _safe_int(usage.get("input_tokens")) or _safe_int(usage.get("prompt_tokens"))
    completion_tokens = _safe_int(usage.get("output_tokens")) or _safe_int(usage.get("completion_tokens"))
    reasoning_tokens = _safe_int(usage.get("reasoning_tokens"))

    return extracted, finish_reason, truncated, prompt_tokens, completion_tokens, reasoning_tokens


def _extract_messages_response(raw: dict[str, Any]) -> tuple[str | None, str | None, bool, int | None, int | None, int | None]:
    extracted: str | None = None
    finish_reason: str | None = None
    truncated = False

    content = raw.get("content")
    if isinstance(content, list):
        parts: list[str] = []
        for item in content:
            if isinstance(item, dict):
                if item.get("type") == "text" and isinstance(item.get("text"), str):
                    text = item["text"].strip()
                    if text:
                        parts.append(text)
        if parts:
            extracted = "\n".join(parts)

    stop_reason = raw.get("stop_reason")
    if isinstance(stop_reason, str):
        finish_reason = stop_reason
        truncated = stop_reason in {"max_tokens", "length"}

    usage = raw.get("usage") if isinstance(raw.get("usage"), dict) else {}
    prompt_tokens = _safe_int(usage.get("input_tokens"))
    completion_tokens = _safe_int(usage.get("output_tokens"))
    reasoning_tokens = _safe_int(usage.get("reasoning_tokens"))

    return extracted, finish_reason, truncated, prompt_tokens, completion_tokens, reasoning_tokens


def _extract_json_validation(extracted: str | None, strict_schema: bool) -> tuple[bool | None, bool | None, str | None]:
    if extracted is None:
        return None, None, None
    try:
        parsed = json.loads(extracted)
    except Exception as error:
        return False, None, f"json_parse_error:{type(error).__name__}"
    if not isinstance(parsed, dict):
        return False, None, "json_root_not_object"

    if strict_schema:
        if set(parsed.keys()) != {"dominant_color"}:
            return True, False, "schema_keys_mismatch"
        if not isinstance(parsed.get("dominant_color"), str) or not parsed["dominant_color"].strip():
            return True, False, "schema_dominant_color_invalid"
        return True, True, None

    return True, None, None


def _compute_contract_validation(spec: ProbeSpec, extracted: str | None) -> tuple[bool | None, bool | None, str | None]:
    if not spec.expect_json:
        return None, None, None
    return _extract_json_validation(extracted, spec.strict_schema)


def _visual_correctness(spec: ProbeSpec, extracted: str | None) -> bool | None:
    if spec.probe_kind not in {"image_understanding", "image_json_object", "image_strict_schema"}:
        return None
    if not isinstance(extracted, str) or not extracted.strip():
        return False
    text = extracted.lower()
    return "red" in text


def _classification(
    *,
    http_status: int | None,
    timeout: bool,
    truncation: bool,
    extracted: str | None,
    visual_correct: bool | None,
    json_valid: bool | None,
    schema_valid: bool | None,
    raw_error_text: str | None,
    strict_schema: bool,
) -> str:
    if timeout or truncation:
        return "provider_timeout_or_truncation"
    error_text = (raw_error_text or "").lower()
    if isinstance(http_status, int) and http_status >= 400:
        if http_status in {404, 405, 501}:
            return "endpoint_incompatibility"
        if "response_format" in error_text or "json_schema" in error_text:
            return "schema_enforcement_failure"
        if "unsupported image" in error_text or "image" in error_text and "invalid" in error_text:
            return "request_format_incompatibility"
        return "request_format_incompatibility"
    if extracted is None:
        return "response_extraction_failure"
    if strict_schema and json_valid is True and schema_valid is False:
        return "schema_enforcement_failure"
    if json_valid is False:
        return "json_generation_failure"
    if visual_correct is False:
        return "model_semantic_failure"
    return "success"


def _build_stage_plan() -> dict[str, list[ProbeSpec]]:
    stage_a = [
        ProbeSpec("stage_a", "a1_nano_responses_text", "gpt-4.1-nano", "responses", "text_basic", False, False, False),
        ProbeSpec("stage_a", "a2_nano_responses_image_understanding", "gpt-4.1-nano", "responses", "image_understanding", True, False, False),
        ProbeSpec("stage_a", "a3_nano_responses_image_json", "gpt-4.1-nano", "responses", "image_json_object", True, True, False),
        ProbeSpec("stage_a", "a4_nano_responses_image_strict_schema", "gpt-4.1-nano", "responses", "image_strict_schema", True, True, True),
    ]

    stage_b = [
        ProbeSpec("stage_b", "b1_haiku_messages_image_understanding", "claude-haiku-5.5", "messages", "image_understanding", True, False, False),
        ProbeSpec("stage_b", "b2_haiku_messages_image_json", "claude-haiku-5.5", "messages", "image_json_object", True, True, False),
        ProbeSpec("stage_b", "b3_haiku_messages_image_strict_schema", "claude-haiku-5.5", "messages", "image_strict_schema", True, True, True),
        ProbeSpec("stage_b", "b4_gemini_responses_image_understanding", "gemini-3.5-flash-lite", "responses", "image_understanding", True, False, False),
        ProbeSpec("stage_b", "b5_gemini_responses_image_json", "gemini-3.5-flash-lite", "responses", "image_json_object", True, True, False),
        ProbeSpec("stage_b", "b6_gemini_responses_image_strict_schema", "gemini-3.5-flash-lite", "responses", "image_strict_schema", True, True, True),
    ]

    return {"stage_a": stage_a, "stage_b": stage_b}


def _build_stage_c_first_pass() -> list[ProbeSpec]:
    models = [
        "qwen4-35b-a3b",
        "gemma-4-26B-A4B-it",
        "gemma-4-12B-it",
        "gemma-4-31B-it",
        "gemma-4-31B-it-jetstream",
    ]
    return [
        ProbeSpec("stage_c", f"c{i+1}_{model}_image_understanding", model, "chat", "image_understanding", True, False, False)
        for i, model in enumerate(models)
    ]


def _build_stage_c_second_pass(success_candidates: list[str]) -> list[ProbeSpec]:
    selected = success_candidates[:3]
    return [
        ProbeSpec("stage_c", f"c_json_{i+1}_{model}", model, "chat", "image_json_object", True, True, False)
        for i, model in enumerate(selected)
    ]


def _build_request(spec: ProbeSpec) -> tuple[str, dict[str, Any], dict[str, str], dict[str, Any]]:
    headers = {
        "Authorization": f"Bearer {os.getenv('OPENROUTER_API_KEY', '').strip()}",
        "Content-Type": "application/json",
    }
    endpoint_path = ""
    payload: dict[str, Any]
    representation: dict[str, Any]

    if spec.endpoint == "chat":
        endpoint_path = "/chat/completions"
        payload = _build_chat_payload(spec)
        representation = {
            "endpoint": "chat.completions",
            "response_format": payload.get("response_format"),
            "has_messages": True,
            "image_transport": "data_url" if spec.include_image else "none",
        }
    elif spec.endpoint == "responses":
        endpoint_path = "/responses"
        payload = _build_responses_payload(spec)
        representation = {
            "endpoint": "responses",
            "text_format": payload.get("text"),
            "has_input": True,
            "image_transport": "data_url" if spec.include_image else "none",
        }
    elif spec.endpoint == "messages":
        endpoint_path = "/messages"
        payload = _build_messages_payload(spec)
        headers["anthropic-version"] = "2023-06-01"
        representation = {
            "endpoint": "messages",
            "has_messages": True,
            "image_transport": "base64" if spec.include_image else "none",
            "strict_schema_requested": spec.strict_schema,
        }
    else:
        raise ValueError(f"unsupported endpoint: {spec.endpoint}")

    return endpoint_path, payload, headers, representation


def _execute_probe(spec: ProbeSpec, base_url: str, timeout_seconds: float) -> dict[str, Any]:
    endpoint_path, payload, headers, request_representation = _build_request(spec)
    url = f"{base_url.rstrip('/')}{endpoint_path}"

    started = time.perf_counter()
    timeout = False
    http_status: int | None = None
    response_json: dict[str, Any] | None = None
    raw_response_text: str | None = None
    extracted_response: str | None = None
    finish_reason: str | None = None
    truncation = False
    prompt_tokens: int | None = None
    completion_tokens: int | None = None
    reasoning_tokens: int | None = None
    provider_completion_status = False
    error_text: str | None = None

    try:
        with httpx.Client(timeout=timeout_seconds, verify=False) as client:
            response = client.post(url, headers=headers, json=payload)
        http_status = int(response.status_code)
        raw_response_text = _sanitize_http_error_text(response.text)
        if response.headers.get("content-type", "").lower().startswith("application/json"):
            try:
                parsed = response.json()
                if isinstance(parsed, dict):
                    response_json = parsed
            except Exception:
                response_json = None

        provider_completion_status = 200 <= http_status < 300
        if isinstance(response_json, dict):
            if spec.endpoint == "chat":
                (
                    extracted_response,
                    finish_reason,
                    truncation,
                    prompt_tokens,
                    completion_tokens,
                    reasoning_tokens,
                ) = _extract_chat_response(response_json)
            elif spec.endpoint == "responses":
                (
                    extracted_response,
                    finish_reason,
                    truncation,
                    prompt_tokens,
                    completion_tokens,
                    reasoning_tokens,
                ) = _extract_responses_response(response_json)
            else:
                (
                    extracted_response,
                    finish_reason,
                    truncation,
                    prompt_tokens,
                    completion_tokens,
                    reasoning_tokens,
                ) = _extract_messages_response(response_json)

            if isinstance(response_json.get("error"), dict):
                error_text = _sanitize_http_error_text(json.dumps(response_json["error"]))
        if not error_text and not provider_completion_status:
            error_text = raw_response_text
    except httpx.TimeoutException as error:
        timeout = True
        provider_completion_status = False
        error_text = f"timeout:{type(error).__name__}:{error}"
    except Exception as error:
        provider_completion_status = False
        error_text = f"runtime_error:{type(error).__name__}:{error}"

    provider_latency_seconds = round(time.perf_counter() - started, 6)
    visual_correct = _visual_correctness(spec, extracted_response)
    json_valid, schema_valid, json_validation_error = _compute_contract_validation(spec, extracted_response)

    failure_classification = _classification(
        http_status=http_status,
        timeout=timeout,
        truncation=truncation,
        extracted=extracted_response,
        visual_correct=visual_correct,
        json_valid=json_valid,
        schema_valid=schema_valid,
        raw_error_text=error_text,
        strict_schema=spec.strict_schema,
    )

    record = {
        "stage": spec.stage,
        "attempt_name": spec.name,
        "model": spec.model,
        "provider": "gateway",
        "endpoint": spec.endpoint,
        "probe_kind": spec.probe_kind,
        "request_representation": request_representation,
        "image_count": 1 if spec.include_image else 0,
        "image_representation": request_representation.get("image_transport"),
        "http_status": http_status,
        "provider_completion_status": provider_completion_status,
        "raw_response": response_json if isinstance(response_json, dict) else raw_response_text,
        "extracted_response": extracted_response,
        "visual_answer_correct": visual_correct,
        "json_parsing_valid": json_valid,
        "schema_valid": schema_valid,
        "json_validation_error": json_validation_error,
        "finish_reason": finish_reason,
        "truncation": truncation,
        "timeout": timeout,
        "input_tokens": prompt_tokens,
        "output_tokens": completion_tokens,
        "reasoning_tokens": reasoning_tokens,
        "provider_latency_seconds": provider_latency_seconds,
        "estimated_cost_usd": _estimate_cost(spec.model, prompt_tokens, completion_tokens),
        "failure_classification": failure_classification,
        "error_text": _sanitize_http_error_text(error_text),
        "strict_schema_requested": spec.strict_schema,
    }
    return record


def _run_stage(
    *,
    stage: str,
    specs: list[ProbeSpec],
    base_url: str,
    timeout_seconds: float,
    records: list[dict[str, Any]],
    attempts_by_stage: dict[str, int],
    attempts_total: int,
    attempts_path: Path,
) -> int:
    for spec in specs:
        if attempts_total >= MAX_TOTAL_ATTEMPTS:
            break
        if attempts_by_stage.get(stage, 0) >= STAGE_CAPS[stage]:
            break

        record = _execute_probe(spec, base_url=base_url, timeout_seconds=timeout_seconds)
        attempts_total += 1
        attempts_by_stage[stage] = attempts_by_stage.get(stage, 0) + 1
        record["attempt_index"] = attempts_total
        records.append(record)
        _append_jsonl(attempts_path, record)
    return attempts_total


def _summarize_model(records: list[dict[str, Any]], model: str) -> dict[str, Any]:
    rows = [item for item in records if item.get("model") == model]
    if not rows:
        return {
            "attempts": 0,
            "classification": "E",
        }

    visual_success = any(item.get("visual_answer_correct") is True for item in rows)
    json_success = any(item.get("json_parsing_valid") is True for item in rows if item.get("probe_kind") in {"image_json_object", "image_strict_schema"})
    strict_success = any(item.get("schema_valid") is True for item in rows if item.get("strict_schema_requested") is True)
    text_success = any(
        item.get("provider_completion_status") is True and isinstance(item.get("extracted_response"), str) and item.get("extracted_response")
        for item in rows
    )
    endpoint_errors = all(
        item.get("failure_classification") == "endpoint_incompatibility"
        for item in rows
    )

    classification = "E"
    if endpoint_errors and rows:
        classification = "D"
    elif visual_success and json_success and strict_success:
        classification = "A"
    elif visual_success and json_success:
        classification = "B"
    elif text_success and not visual_success:
        classification = "C"

    observed_latency = [item.get("provider_latency_seconds") for item in rows if isinstance(item.get("provider_latency_seconds"), (int, float))]
    observed_cost = [item.get("estimated_cost_usd") for item in rows if isinstance(item.get("estimated_cost_usd"), (int, float))]

    return {
        "attempts": len(rows),
        "visual_success": visual_success,
        "json_success": json_success,
        "strict_schema_success": strict_success,
        "text_success": text_success,
        "classification": classification,
        "observed_latency_p50_seconds": statistics.median(observed_latency) if observed_latency else None,
        "observed_cost_total_usd": sum(observed_cost) if observed_cost else 0.0,
        "failure_classes": dict({k: v for k, v in __import__("collections").Counter(str(item.get("failure_classification")) for item in rows).items()}),
    }


def _integration_complexity_score(model: str) -> int:
    if model == "claude-haiku-5.5":
        return 2
    return 1


def _rank_candidates(matrix: dict[str, dict[str, Any]]) -> list[dict[str, Any]]:
    candidates: list[tuple[tuple[Any, ...], dict[str, Any]]] = []
    for model, row in matrix.items():
        cls = row.get("classification")
        if cls in {"A", "B"}:
            stats = GATEWAY_REFERENCE_STATS.get(model, {})
            gateway_p50 = stats.get("p50_seconds")
            gateway_cost = 0.0
            if isinstance(stats.get("input_price"), (int, float)) and isinstance(stats.get("output_price"), (int, float)):
                gateway_cost = float(stats["input_price"]) + float(stats["output_price"])

            score = (
                0 if cls == "A" else 1,
                0 if row.get("visual_success") else 1,
                0 if row.get("json_success") else 1,
                row.get("observed_latency_p50_seconds") if isinstance(row.get("observed_latency_p50_seconds"), (int, float)) else 999.0,
                gateway_p50 if isinstance(gateway_p50, (int, float)) else 999.0,
                gateway_cost,
                _integration_complexity_score(model),
            )
            candidates.append((score, {
                "model": model,
                "classification": cls,
                "visual_success": row.get("visual_success"),
                "json_success": row.get("json_success"),
                "strict_schema_success": row.get("strict_schema_success"),
                "observed_latency_p50_seconds": row.get("observed_latency_p50_seconds"),
                "gateway_reference_p50_seconds": gateway_p50,
                "gateway_reference_input_price": stats.get("input_price"),
                "gateway_reference_output_price": stats.get("output_price"),
                "integration_complexity": "medium" if _integration_complexity_score(model) == 2 else "low",
            }))

    candidates.sort(key=lambda item: item[0])
    return [item[1] for item in candidates[:3]]


def run_evaluation(output_dir: Path, timeout_seconds: float) -> dict[str, Any]:
    load_dotenv(REPO_ROOT / ".env", override=False)
    api_key = os.getenv("OPENROUTER_API_KEY", "").strip()
    base_url = os.getenv("OPENAI_BASE_URL", "").strip() or "https://128.171.10.83:9443/v1"

    if not api_key:
        return {
            "status": "blocked",
            "reason": "missing_openrouter_api_key",
            "output_dir": str(output_dir),
        }

    output_dir.mkdir(parents=True, exist_ok=True)
    raw_dir = output_dir / "raw"
    raw_dir.mkdir(parents=True, exist_ok=True)
    attempts_path = raw_dir / "attempt_rows.jsonl"

    records: list[dict[str, Any]] = []
    attempts_by_stage = {"stage_a": 0, "stage_b": 0, "stage_c": 0, "stage_d": 0}
    attempts_total = 0

    stage_plan = _build_stage_plan()
    attempts_total = _run_stage(
        stage="stage_a",
        specs=stage_plan["stage_a"],
        base_url=base_url,
        timeout_seconds=timeout_seconds,
        records=records,
        attempts_by_stage=attempts_by_stage,
        attempts_total=attempts_total,
        attempts_path=attempts_path,
    )

    attempts_total = _run_stage(
        stage="stage_b",
        specs=stage_plan["stage_b"],
        base_url=base_url,
        timeout_seconds=timeout_seconds,
        records=records,
        attempts_by_stage=attempts_by_stage,
        attempts_total=attempts_total,
        attempts_path=attempts_path,
    )

    stage_c_first = _build_stage_c_first_pass()
    attempts_total = _run_stage(
        stage="stage_c",
        specs=stage_c_first,
        base_url=base_url,
        timeout_seconds=timeout_seconds,
        records=records,
        attempts_by_stage=attempts_by_stage,
        attempts_total=attempts_total,
        attempts_path=attempts_path,
    )

    stage_c_rows = [item for item in records if item.get("stage") == "stage_c" and item.get("probe_kind") == "image_understanding"]
    promising = [
        item.get("model")
        for item in stage_c_rows
        if item.get("provider_completion_status") is True and item.get("visual_answer_correct") is True
    ]
    if len(promising) < 3:
        fallback_models = [
            item.get("model")
            for item in stage_c_rows
            if item.get("provider_completion_status") is True and isinstance(item.get("extracted_response"), str)
        ]
        for model in fallback_models:
            if model not in promising:
                promising.append(model)
            if len(promising) >= 3:
                break

    stage_c_second = _build_stage_c_second_pass([model for model in promising if isinstance(model, str)])
    attempts_total = _run_stage(
        stage="stage_c",
        specs=stage_c_second,
        base_url=base_url,
        timeout_seconds=timeout_seconds,
        records=records,
        attempts_by_stage=attempts_by_stage,
        attempts_total=attempts_total,
        attempts_path=attempts_path,
    )

    diagnostics_specs: list[ProbeSpec] = []
    needs_diagnostic = [
        item
        for item in records
        if item.get("failure_classification") in {"response_extraction_failure", "request_format_incompatibility"}
    ]
    used_models: set[str] = set()
    for item in needs_diagnostic:
        model = item.get("model")
        endpoint = item.get("endpoint")
        if not isinstance(model, str) or not isinstance(endpoint, str):
            continue
        if model in used_models:
            continue
        diagnostics_specs.append(
            ProbeSpec(
                "stage_d",
                f"d_diag_{model}_{endpoint}_text_control",
                model,
                endpoint,
                "diagnostic_text_control",
                False,
                False,
                False,
            )
        )
        used_models.add(model)
        if len(diagnostics_specs) >= STAGE_CAPS["stage_d"]:
            break

    if diagnostics_specs:
        attempts_total = _run_stage(
            stage="stage_d",
            specs=diagnostics_specs,
            base_url=base_url,
            timeout_seconds=timeout_seconds,
            records=records,
            attempts_by_stage=attempts_by_stage,
            attempts_total=attempts_total,
            attempts_path=attempts_path,
        )

    models = [
        "gpt-4.1-nano",
        "claude-haiku-5.5",
        "gemini-3.5-flash-lite",
        "qwen4-35b-a3b",
        "gemma-4-26B-A4B-it",
        "gemma-4-12B-it",
        "gemma-4-31B-it",
        "gemma-4-31B-it-jetstream",
        "qwen-3.8-27b",
        "gpt-oss-120b",
    ]

    capability_matrix = {model: _summarize_model(records, model) for model in models}
    ranked = _rank_candidates(capability_matrix)

    total_estimated_cost = sum(
        float(item.get("estimated_cost_usd"))
        for item in records
        if isinstance(item.get("estimated_cost_usd"), (int, float))
    )

    report = {
        "status": "completed",
        "generated_at": time.time(),
        "generated_at_iso": datetime.now(timezone.utc).isoformat(),
        "output_dir": str(output_dir),
        "base_url": base_url,
        "attempt_caps": {
            "max_total": MAX_TOTAL_ATTEMPTS,
            "stage_caps": STAGE_CAPS,
        },
        "attempts_by_stage": attempts_by_stage,
        "attempts_total": attempts_total,
        "estimated_cost_usd_total": total_estimated_cost,
        "gateway_reference_stats": GATEWAY_REFERENCE_STATS,
        "capability_matrix": capability_matrix,
        "recommended_candidates": ranked,
        "artifact_paths": {
            "attempt_rows_jsonl": str(attempts_path),
            "attempt_rows_json": str(raw_dir / "attempt_rows.json"),
            "summary_json": str(raw_dir / "summary.json"),
        },
    }

    _write_json(raw_dir / "attempt_rows.json", records)
    _write_json(raw_dir / "summary.json", report)
    return report


def _build_review_markdown(report: dict[str, Any]) -> str:
    lines: list[str] = [
        "# Bounded Direct Multimodal Endpoint Compatibility Evaluation (2026-12-13)",
        "",
        f"- Status: `{report.get('status')}`",
        f"- Base URL: `{report.get('base_url')}`",
        f"- Attempts used: `{report.get('attempts_total')}` / `{(report.get('attempt_caps') or {}).get('max_total')}`",
        f"- Stage usage: `{report.get('attempts_by_stage')}`",
        f"- Estimated cost (USD): `{report.get('estimated_cost_usd_total')}`",
        "",
        "## Capability Matrix",
        "",
    ]

    matrix = report.get("capability_matrix") or {}
    for model, row in matrix.items():
        lines.append(
            f"- `{model}` -> class `{row.get('classification')}`; attempts `{row.get('attempts')}`; "
            f"visual `{row.get('visual_success')}`; json `{row.get('json_success')}`; strict `{row.get('strict_schema_success')}`; "
            f"latency p50 `{row.get('observed_latency_p50_seconds')}`; cost `{row.get('observed_cost_total_usd')}`"
        )

    lines.extend([
        "",
        "## Top Recommendations (max 3)",
        "",
    ])
    for item in report.get("recommended_candidates") or []:
        lines.append(
            f"- `{item.get('model')}` (class `{item.get('classification')}`): visual `{item.get('visual_success')}`, "
            f"json `{item.get('json_success')}`, strict `{item.get('strict_schema_success')}`, "
            f"observed p50 `{item.get('observed_latency_p50_seconds')}`, gateway p50 `{item.get('gateway_reference_p50_seconds')}`, "
            f"integration `{item.get('integration_complexity')}`"
        )

    lines.extend([
        "",
        "## Notes",
        "",
        "- Gateway reference success rates were treated as transport availability only, not structured decision correctness.",
        "- Classification separates endpoint incompatibility, request-format incompatibility, response-extraction failures, semantic failures, JSON failures, schema-enforcement failures, and timeout/truncation.",
        "- No production provider abstraction changes were made.",
        "- No production model replacement or hybrid architecture changes were made.",
        "",
    ])
    return "\n".join(lines)


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Bounded direct multimodal endpoint compatibility evaluator")
    parser.add_argument("--output-dir", type=str, default="", help="Optional explicit experiment output directory")
    parser.add_argument("--review-path", type=str, default="", help="Optional explicit review markdown path")
    parser.add_argument("--timeout-seconds", type=float, default=20.0, help="HTTP request timeout seconds")
    return parser.parse_args()


def main() -> int:
    args = _parse_args()

    output_dir = (
        Path(args.output_dir).expanduser().resolve()
        if isinstance(args.output_dir, str) and args.output_dir.strip()
        else (DEFAULT_EXPERIMENTS_DIR / f"bounded_direct_multimodal_endpoint_compat_eval_{_ts()}").resolve()
    )

    report = run_evaluation(output_dir=output_dir, timeout_seconds=float(args.timeout_seconds))

    review_path = (
        Path(args.review_path).expanduser().resolve()
        if isinstance(args.review_path, str) and args.review_path.strip()
        else (DEFAULT_REVIEWS_DIR / f"bounded_direct_multimodal_endpoint_compat_eval_report_{_ts()}.md").resolve()
    )
    review_path.parent.mkdir(parents=True, exist_ok=True)
    review_path.write_text(_build_review_markdown(report), encoding="utf-8")

    print(
        json.dumps(
            {
                "status": report.get("status"),
                "output_dir": str(output_dir),
                "summary_json": str(output_dir / "raw" / "summary.json"),
                "review_report": str(review_path),
                "attempts_total": report.get("attempts_total"),
            },
            indent=2,
        )
    )
    return 0 if report.get("status") == "completed" else 1


if __name__ == "__main__":
    raise SystemExit(main())
