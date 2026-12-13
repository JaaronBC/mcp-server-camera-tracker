from __future__ import annotations

import argparse
import json
import os
import sys
import statistics
import time
import uuid
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any

import httpx
from dotenv import load_dotenv

try:
    from scripts.gpt41nano_feasibility_eval import _build_scenarios
    from scripts.matched_direct_multimodal_tracking_agent_eval import (
        PRICING_PER_MILLION,
        SCENARIO_EVIDENCE,
        _build_detection_from_detref,
        _build_follow_up_context,
        _build_structured_input,
        _compute_contract_validation,
        _evaluate_decision_pipeline,
        _extract_assistant_text_responses,
        _file_to_data_url,
        _load_json,
        _safe_int,
        _semantic_assessment,
    )
except ModuleNotFoundError:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from scripts.gpt41nano_feasibility_eval import _build_scenarios
    from scripts.matched_direct_multimodal_tracking_agent_eval import (
        PRICING_PER_MILLION,
        SCENARIO_EVIDENCE,
        _build_detection_from_detref,
        _build_follow_up_context,
        _build_structured_input,
        _compute_contract_validation,
        _evaluate_decision_pipeline,
        _extract_assistant_text_responses,
        _file_to_data_url,
        _load_json,
        _safe_int,
        _semantic_assessment,
    )

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_EXPERIMENTS_DIR = REPO_ROOT / "docs" / "experiments"

MAX_TOTAL_ATTEMPTS = 400
PHASE2_MAX_NEW_ATTEMPTS = 120
PHASE3_MAX_NEW_ATTEMPTS = 120

GEMINI_MODEL = "gemini-3.5-flash-lite"

BASELINE_ROWS_PATH = (
    REPO_ROOT
    / "docs"
    / "experiments"
    / "matched_direct_multimodal_tracking_agent_eval_20261213_082839"
    / "raw"
    / "attempt_rows.json"
)

BASELINE_CORRECTED_ROWS_PATH = (
    REPO_ROOT
    / "docs"
    / "experiments"
    / "matched_direct_multimodal_tracking_agent_eval_20261213_082839"
    / "raw_forensic_corrected_20261213_093049"
    / "attempt_rows_corrected.json"
)

ACTION_ENUMS = [
    "request_identity_snapshot",
    "request_additional_tracking_evidence",
    "propose_identity_association",
    "inconclusive",
]

TRACKING_SCHEMA_BASELINE = {
    "type": "object",
    "additionalProperties": False,
    "properties": {
        "proposals": {"type": "array", "items": {"type": "object"}},
        "uncertainty_flags": {"type": "array", "items": {"type": "string"}},
        "supporting_evidence": {"type": "array", "items": {"type": "string"}},
        "decision": {"type": ["object", "null"]},
    },
    "required": ["proposals", "uncertainty_flags", "supporting_evidence"],
}

TRACKING_SCHEMA_DECISION_REQUIRED = {
    "type": "object",
    "additionalProperties": False,
    "properties": {
        "proposals": {"type": "array", "items": {"type": "object"}},
        "uncertainty_flags": {"type": "array", "items": {"type": "string"}},
        "supporting_evidence": {"type": "array", "items": {"type": "string"}},
        "decision": {
            "type": "object",
            "additionalProperties": True,
            "properties": {
                "action": {"type": "string", "enum": ACTION_ENUMS},
                "reason": {"type": "string"},
                "investigation_id": {"type": "string"},
                "correlation_id": {"type": "string"},
                "tool_requests": {"type": "array", "items": {"type": "object"}},
                "evidence_references": {"type": "object"},
                "uncertainty": {"type": "array", "items": {"type": "string"}},
            },
            "required": ["action"],
        },
    },
    "required": ["proposals", "uncertainty_flags", "supporting_evidence", "decision"],
}

COMPACT_DECISION_SCHEMA = {
    "type": "object",
    "additionalProperties": True,
    "properties": {
        "action": {"type": "string", "enum": ACTION_ENUMS},
        "reason": {"type": "string"},
        "investigation_id": {"type": "string"},
        "correlation_id": {"type": "string"},
        "tool_request": {"type": "object"},
        "tool_name": {"type": "string"},
        "tool_arguments": {"type": "object"},
        "track_id": {"type": "string"},
        "detection_reference": {"type": "string"},
        "app_identity_id": {"type": "string"},
        "evidence_bounds": {"type": "object"},
        "proposals": {"type": "array", "items": {"type": "object"}},
        "uncertainty_flags": {"type": "array", "items": {"type": "string"}},
        "supporting_evidence": {"type": "array", "items": {"type": "string"}},
    },
    "required": ["action"],
}

COMPACT_DECISION_SCHEMA_REFINED = {
    "type": "object",
    "additionalProperties": True,
    "properties": {
        "action": {"type": "string", "enum": ACTION_ENUMS},
        "reason": {"type": "string", "maxLength": 120},
        "investigation_id": {"type": "string"},
        "correlation_id": {"type": "string"},
        "track_id": {"type": "string"},
        "detection_reference": {"type": "string"},
        "app_identity_id": {"type": "string"},
        "proposals": {"type": "array", "items": {"type": "object"}, "maxItems": 3},
        "uncertainty_flags": {"type": "array", "items": {"type": "string", "maxLength": 64}, "maxItems": 6},
        "supporting_evidence": {"type": "array", "items": {"type": "string", "maxLength": 64}, "maxItems": 6},
    },
    "required": ["action"],
    "allOf": [
        {
            "if": {"properties": {"action": {"const": "request_identity_snapshot"}}, "required": ["action"]},
            "then": {
                "oneOf": [
                    {"required": ["detection_reference"]},
                    {"required": ["app_identity_id"]},
                ]
            },
        },
        {
            "if": {"properties": {"action": {"const": "request_additional_tracking_evidence"}}, "required": ["action"]},
            "then": {"required": ["track_id"]},
        },
        {
            "if": {"properties": {"action": {"const": "inconclusive"}}, "required": ["action"]},
            "then": {"required": ["reason"]},
        },
    ],
}


@dataclass(frozen=True)
class ConfigSpec:
    key: str
    label: str
    response_mode: str
    compact_prompt: bool
    strict_schema: dict[str, Any] | None
    prompt_style: str = "default"
    max_output_tokens: int = 768


CONFIGS: tuple[ConfigSpec, ...] = (
    ConfigSpec("A", "existing_strict_schema_baseline", "json_schema_strict", False, TRACKING_SCHEMA_BASELINE),
    ConfigSpec("B", "corrected_strict_schema_requires_actionable_decision", "json_schema_required_decision", False, TRACKING_SCHEMA_DECISION_REQUIRED),
    ConfigSpec("C", "json_object_with_canonical_validation", "json_object", False, None),
    ConfigSpec("D", "compact_strict_decision_schema", "compact_json_schema_strict", True, COMPACT_DECISION_SCHEMA),
    ConfigSpec("E", "compact_json_object_with_canonical_validation", "compact_json_object", True, None),
    ConfigSpec("F", "compact_strict_refined_selector_requirements", "compact_json_schema_refined", True, COMPACT_DECISION_SCHEMA_REFINED, prompt_style="refined_d"),
    ConfigSpec("G", "compact_strict_refined_selector_requirements_low_tokens", "compact_json_schema_refined_low_tokens", True, COMPACT_DECISION_SCHEMA_REFINED, prompt_style="refined_d", max_output_tokens=512),
)

CONFIG_BY_KEY: dict[str, ConfigSpec] = {cfg.key: cfg for cfg in CONFIGS}


class AttemptLedger:
    def __init__(self, state_path: Path, lock_path: Path, max_attempts: int) -> None:
        self.state_path = state_path
        self.lock_path = lock_path
        self.max_attempts = max_attempts
        self._ensure_state()

    def _ensure_state(self) -> None:
        if self.state_path.is_file():
            return
        payload = {
            "schema_version": "1.0",
            "updated_at": time.time(),
            "max_attempts": self.max_attempts,
            "attempts_count": 0,
            "estimated_cost_usd": 0.0,
            "attempts": {},
        }
        self._write_state(payload)

    def _load_state(self) -> dict[str, Any]:
        payload = json.loads(self.state_path.read_text(encoding="utf-8"))
        if not isinstance(payload, dict):
            raise RuntimeError("ledger_state_corrupted")
        payload.setdefault("attempts", {})
        payload.setdefault("attempts_count", 0)
        payload.setdefault("max_attempts", self.max_attempts)
        payload.setdefault("estimated_cost_usd", 0.0)
        return payload

    def _write_state(self, payload: dict[str, Any]) -> None:
        self.state_path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.state_path.with_suffix(f".tmp.{uuid.uuid4().hex}")
        tmp.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        os.replace(tmp, self.state_path)

    def reserve(self, attempt_key: str) -> tuple[bool, dict[str, Any]]:
        while True:
            with self.lock_path.open("a+", encoding="utf-8"):
                state = self._load_state()
                attempts = state.setdefault("attempts", {})
                if attempt_key in attempts:
                    return False, attempts[attempt_key]
                count = int(state.get("attempts_count") or 0)
                max_attempts = int(state.get("max_attempts") or self.max_attempts)
                if count >= max_attempts:
                    raise RuntimeError("attempt_budget_exhausted")
                count += 1
                row = {
                    "attempt_index": count,
                    "attempt_key": attempt_key,
                    "status": "reserved",
                    "reserved_at": time.time(),
                }
                attempts[attempt_key] = row
                state["attempts_count"] = count
                state["updated_at"] = time.time()
                self._write_state(state)
                return True, row

    def finalize(self, attempt_key: str, *, estimated_cost_usd: float | None) -> None:
        while True:
            with self.lock_path.open("a+", encoding="utf-8"):
                state = self._load_state()
                attempts = state.setdefault("attempts", {})
                row = attempts.get(attempt_key)
                if not isinstance(row, dict):
                    return
                row["status"] = "completed"
                row["completed_at"] = time.time()
                if isinstance(estimated_cost_usd, (int, float)):
                    state["estimated_cost_usd"] = float(state.get("estimated_cost_usd") or 0.0) + float(estimated_cost_usd)
                state["updated_at"] = time.time()
                self._write_state(state)
                return


def _ts() -> str:
    return datetime.now().strftime("%Y%m%d_%H%M%S")


def _write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")


def _append_jsonl(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(payload) + "\n")


def _estimate_cost(model: str, prompt_tokens: int | None, completion_tokens: int | None) -> float | None:
    pricing = PRICING_PER_MILLION.get(model)
    if not isinstance(pricing, dict):
        return None
    if not isinstance(prompt_tokens, int) or not isinstance(completion_tokens, int):
        return None
    return ((prompt_tokens / 1_000_000.0) * pricing["input"]) + ((completion_tokens / 1_000_000.0) * pricing["output"])


def _responses_payload(
    *,
    config: ConfigSpec,
    system_prompt: str,
    user_text: str,
    image_data_url: str,
    max_output_tokens: int,
) -> dict[str, Any]:
    payload: dict[str, Any] = {
        "model": GEMINI_MODEL,
        "input": [
            {"role": "system", "content": [{"type": "input_text", "text": system_prompt}]},
            {
                "role": "user",
                "content": [
                    {"type": "input_text", "text": user_text},
                    {"type": "input_image", "image_url": image_data_url},
                ],
            },
        ],
        "max_output_tokens": max_output_tokens,
        "temperature": 0.0,
    }
    if isinstance(config.strict_schema, dict):
        payload["text"] = {
            "format": {
                "type": "json_schema",
                "name": f"tracking_contract_{config.key.lower()}",
                "strict": True,
                "schema": config.strict_schema,
            }
        }
    else:
        payload["text"] = {"format": {"type": "json_object"}}
    return payload


def _extract_json_object(text: str | None) -> dict[str, Any] | None:
    if not isinstance(text, str) or not text.strip():
        return None
    try:
        obj = json.loads(text)
    except Exception:
        return None
    return obj if isinstance(obj, dict) else None


def _build_system_prompt(compact_prompt: bool, *, prompt_style: str = "default") -> str:
    if compact_prompt:
        if prompt_style == "refined_d":
            return (
                "Return one compact JSON object only. A decision is required on every response. "
                "Allowed actions: request_identity_snapshot, request_additional_tracking_evidence, propose_identity_association, inconclusive. "
                "Rules: if action=request_identity_snapshot, include exactly one selector: detection_reference or app_identity_id. "
                "If only track_id is known, use request_additional_tracking_evidence. "
                "If action=request_additional_tracking_evidence, include track_id. "
                "If action=inconclusive, include reason. "
                "Keep uncertainty_flags and supporting_evidence short tag-like strings. "
                "Never fabricate evidence references, IDs, or tool arguments."
            )
        return (
            "Return one compact JSON object only. A decision is required on every response. "
            "Allowed actions: request_identity_snapshot, request_additional_tracking_evidence, propose_identity_association, inconclusive. "
            "Prefer conservative decisions and never fabricate evidence references, IDs, or tool arguments."
        )
    return (
        "Return strict JSON only with keys proposals, uncertainty_flags, supporting_evidence, and decision. "
        "A decision object is mandatory on every response and decision.action must be one of: "
        "request_identity_snapshot, request_additional_tracking_evidence, propose_identity_association, inconclusive."
    )


def _build_user_text(structured_input: dict[str, Any], compact_prompt: bool, *, prompt_style: str = "default") -> str:
    if compact_prompt:
        if prompt_style == "refined_d":
            prefix = (
                "Provide an actionable decision-first response. "
                "Choose propose_identity_association only when continuity evidence is strong; otherwise choose inconclusive or evidence request. "
                "Do not include long free-form uncertainty prose."
            )
        else:
            prefix = (
                "Provide an actionable decision-first response. "
                "Use request actions when evidence is insufficient, inconclusive when conflicted, and propose_identity_association only when strongly supported."
            )
    else:
        prefix = "Produce a tracking decision payload that aligns with available evidence and the decision contract."
    return f"{prefix}\nStructured input:\n{json.dumps(structured_input)}"


def _run_provider_call(payload: dict[str, Any], *, base_url: str, api_key: str, timeout_seconds: float) -> tuple[dict[str, Any] | None, int | None, bool, str | None, float]:
    url = f"{base_url.rstrip('/')}/responses"
    started = time.perf_counter()
    timeout = False
    http_status: int | None = None
    parsed: dict[str, Any] | None = None
    error_text: str | None = None
    try:
        with httpx.Client(timeout=timeout_seconds, verify=False) as client:
            resp = client.post(
                url,
                headers={"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"},
                json=payload,
            )
        http_status = int(resp.status_code)
        if resp.headers.get("content-type", "").lower().startswith("application/json"):
            body = resp.json()
            if isinstance(body, dict):
                parsed = body
        if http_status >= 400:
            error_text = resp.text[:8000]
    except httpx.TimeoutException as exc:
        timeout = True
        error_text = f"timeout:{type(exc).__name__}:{exc}"
    except Exception as exc:
        error_text = f"runtime_error:{type(exc).__name__}:{exc}"
    elapsed = round(time.perf_counter() - started, 6)
    return parsed, http_status, timeout, error_text, elapsed


def _evaluate_row(
    *,
    config: ConfigSpec,
    scenario_id: str,
    trial_index: int,
    extracted_response: str | None,
    provider_completion: bool,
    timeout: bool,
    truncation: bool,
    latency_ms: float | None,
    prompt_tokens: int | None,
    completion_tokens: int | None,
    raw_response: dict[str, Any] | None,
    error_text: str | None,
    scenario_spec: Any,
    follow_up_context: dict[str, Any] | None,
    detections: list[Any],
) -> dict[str, Any]:
    json_valid, json_validation_error, parsed_payload = _compute_contract_validation(True, extracted_response)
    decision_eval = _evaluate_decision_pipeline(
        extracted_text=extracted_response,
        request_correlation_id=f"gemini-recovery::{config.key}::{scenario_id}::{trial_index}",
        follow_up_context=follow_up_context,
        detections=detections,
        provider_completion=provider_completion,
    )
    action = decision_eval["decision_action"]
    semantic = _semantic_assessment(action, tuple(scenario_spec.expected_actions), bool(scenario_spec.allows_proposal))
    missing_decision = not isinstance(decision_eval.get("normalized_decision_payload"), dict)
    empty_decision = isinstance(decision_eval.get("normalized_decision_payload"), dict) and len(decision_eval["normalized_decision_payload"]) == 0
    return {
        "config_key": config.key,
        "config_label": config.label,
        "model": GEMINI_MODEL,
        "endpoint_family": "responses",
        "response_mode": config.response_mode,
        "scenario_id": scenario_id,
        "trial_index": trial_index,
        "provider_completion": provider_completion,
        "json_parsing_valid": json_valid,
        "json_validation_error": json_validation_error,
        "parsed_json_payload": parsed_payload,
        "normalized_payload": decision_eval["normalized_payload"],
        "normalized_decision_payload": decision_eval["normalized_decision_payload"],
        "canonical_validation_errors": decision_eval["canonical_validation_errors"],
        "canonical_contract_valid": decision_eval["canonical_contract_valid"],
        "decision_action": action,
        "semantic_correct": semantic["semantic_correct"],
        "incorrect_identity_association": semantic["incorrect_identity_association"],
        "semantic_status": semantic["status"],
        "expected_actions": list(scenario_spec.expected_actions),
        "allows_proposal": bool(scenario_spec.allows_proposal),
        "timeout": timeout,
        "truncation": truncation,
        "latency_ms": latency_ms,
        "input_tokens": prompt_tokens,
        "output_tokens": completion_tokens,
        "estimated_cost_usd": _estimate_cost(GEMINI_MODEL, prompt_tokens, completion_tokens),
        "missing_decision": missing_decision,
        "empty_decision": empty_decision,
        "raw_response": raw_response,
        "error_text": error_text,
        "extracted_response": extracted_response,
    }


def _phase2_summary(rows: list[dict[str, Any]]) -> dict[str, Any]:
    by_config: dict[str, list[dict[str, Any]]] = {}
    for row in rows:
        by_config.setdefault(str(row.get("config_key")), []).append(row)

    summary: dict[str, Any] = {}
    for key, items in by_config.items():
        completed = [i for i in items if i.get("provider_completion") is True]
        json_valid = [i for i in items if i.get("json_parsing_valid") is True]
        actionable = [i for i in items if isinstance(i.get("decision_action"), str)]
        canonical = [i for i in items if i.get("canonical_contract_valid") is True]
        semantic = [i for i in items if i.get("semantic_correct") is True]
        wrong_identity = [i for i in items if i.get("incorrect_identity_association") is True]
        timeouts = [i for i in items if i.get("timeout") is True]
        truncs = [i for i in items if i.get("truncation") is True]
        missing = [i for i in items if i.get("missing_decision") is True]
        empty = [i for i in items if i.get("empty_decision") is True]
        latencies = [float(i["latency_ms"]) for i in items if isinstance(i.get("latency_ms"), (int, float))]
        costs = [float(i["estimated_cost_usd"]) for i in items if isinstance(i.get("estimated_cost_usd"), (int, float))]

        n = len(items)
        summary[key] = {
            "attempts": n,
            "provider_completion_rate": (len(completed) / n) if n else None,
            "json_valid_rate": (len(json_valid) / n) if n else None,
            "actionable_decision_rate": (len(actionable) / n) if n else None,
            "canonical_valid_rate": (len(canonical) / n) if n else None,
            "semantic_correct_rate": (len(semantic) / n) if n else None,
            "incorrect_identity_association_count": len(wrong_identity),
            "timeout_rate": (len(timeouts) / n) if n else None,
            "truncation_rate": (len(truncs) / n) if n else None,
            "missing_decision_count": len(missing),
            "empty_decision_count": len(empty),
            "latency_median_ms": statistics.median(latencies) if latencies else None,
            "estimated_cost_total_usd": sum(costs) if costs else 0.0,
        }
    return summary


def _select_leading_config(summary: dict[str, Any]) -> str | None:
    if not summary:
        return None
    ranked: list[tuple[Any, str]] = []
    for key, row in summary.items():
        ranked.append(
            (
                -float(row.get("semantic_correct_rate") or 0.0),
                -float(row.get("canonical_valid_rate") or 0.0),
                -float(row.get("actionable_decision_rate") or 0.0),
                int(row.get("incorrect_identity_association_count") or 0),
                float(row.get("latency_median_ms") or 1e12),
                key,
            )
        )
    ranked.sort()
    return ranked[0][-1] if ranked else None


def _load_baseline_rows() -> list[dict[str, Any]]:
    baseline_path = BASELINE_CORRECTED_ROWS_PATH if BASELINE_CORRECTED_ROWS_PATH.is_file() else BASELINE_ROWS_PATH
    if not baseline_path.is_file():
        return []
    payload = json.loads(baseline_path.read_text(encoding="utf-8"))
    if not isinstance(payload, list):
        return []
    return [row for row in payload if isinstance(row, dict) and row.get("model") == GEMINI_MODEL]


def _raw_response_text(raw_response: Any) -> str | None:
    if not isinstance(raw_response, dict):
        return None
    output = raw_response.get("output")
    if not isinstance(output, list):
        return None
    for block in output:
        if not isinstance(block, dict):
            continue
        content = block.get("content")
        if not isinstance(content, list):
            continue
        for item in content:
            if isinstance(item, dict) and item.get("type") == "output_text" and isinstance(item.get("text"), str):
                text = item.get("text", "").strip()
                if text:
                    return text
    return None


def _recovery_run_dirs() -> list[Path]:
    if not DEFAULT_EXPERIMENTS_DIR.is_dir():
        return []
    return sorted(
        [path for path in DEFAULT_EXPERIMENTS_DIR.iterdir() if path.is_dir() and path.name.startswith("gemini_tracking_contract_recovery_")],
        key=lambda item: item.name,
    )


def _reconcile_cumulative_usage() -> dict[str, Any]:
    runs: list[dict[str, Any]] = []
    total_attempts = 0
    total_estimated_cost_usd = 0.0
    for run_dir in _recovery_run_dirs():
        ledger_path = run_dir / "raw" / "attempt_ledger_state.json"
        attempts_count = 0
        estimated_cost_usd = 0.0
        if ledger_path.is_file():
            try:
                payload = json.loads(ledger_path.read_text(encoding="utf-8"))
                attempts_count = int(payload.get("attempts_count") or 0)
                estimated_cost_usd = float(payload.get("estimated_cost_usd") or 0.0)
            except Exception:
                attempts_count = 0
                estimated_cost_usd = 0.0
        total_attempts += attempts_count
        total_estimated_cost_usd += estimated_cost_usd
        runs.append(
            {
                "run_dir": str(run_dir),
                "attempts_count": attempts_count,
                "estimated_cost_usd": round(estimated_cost_usd, 8),
            }
        )

    return {
        "total_attempts": total_attempts,
        "total_estimated_cost_usd": round(total_estimated_cost_usd, 8),
        "runs": runs,
    }


def run_phase1(*, run_dir: Path) -> dict[str, Any]:
    rows_path = run_dir / "raw" / "phase2_rows.json"
    summary_path = run_dir / "raw" / "phase1_forensic_summary.json"
    if not rows_path.is_file():
        return {
            "status": "blocked",
            "phase": "phase1",
            "reason": "phase2_rows_missing",
            "run_dir": str(run_dir),
        }

    payload = json.loads(rows_path.read_text(encoding="utf-8"))
    if not isinstance(payload, list):
        return {
            "status": "blocked",
            "phase": "phase1",
            "reason": "phase2_rows_invalid",
            "run_dir": str(run_dir),
        }

    scenario_specs = _build_scenarios()
    scenario_map = dict(scenario_specs) if isinstance(scenario_specs, dict) else {spec.id: spec for spec in scenario_specs}

    d_rows = [row for row in payload if isinstance(row, dict) and row.get("config_key") == "D"]
    failures: list[dict[str, Any]] = []
    for row in d_rows:
        canonical_valid = row.get("canonical_contract_valid") is True
        semantic_correct = row.get("semantic_correct")
        if canonical_valid and semantic_correct is not False:
            continue

        scenario_id = str(row.get("scenario_id"))
        scenario_spec = scenario_map.get(scenario_id)
        expected_actions = list(getattr(scenario_spec, "expected_actions", []) or []) if scenario_spec is not None else []
        canonical_errors = row.get("canonical_validation_errors") if isinstance(row.get("canonical_validation_errors"), list) else []
        root_cause_tags: list[str] = []
        if "decision_identity_snapshot_selector_required" in canonical_errors:
            root_cause_tags.append("snapshot_selector_missing")
        if row.get("json_parsing_valid") is False and row.get("truncation") is True:
            root_cause_tags.append("truncated_json_output")
        if canonical_valid and semantic_correct is False:
            root_cause_tags.append("semantic_action_choice_error")
        if not root_cause_tags:
            root_cause_tags.append("other")

        failures.append(
            {
                "scenario_id": scenario_id,
                "trial_index": row.get("trial_index"),
                "provider_completion": row.get("provider_completion"),
                "json_parsing_valid": row.get("json_parsing_valid"),
                "timeout": row.get("timeout"),
                "truncation": row.get("truncation"),
                "raw_provider_output": _raw_response_text(row.get("raw_response")),
                "parsed_json": row.get("parsed_json_payload"),
                "normalized_decision": row.get("normalized_decision_payload"),
                "selected_action": row.get("decision_action"),
                "canonical_validation_errors": canonical_errors,
                "expected_acceptable_actions": expected_actions,
                "evidence_reference_problems": [code for code in canonical_errors if str(code).startswith("decision_evidence_reference")],
                "tool_argument_problems": [code for code in canonical_errors if ("tool" in str(code) or "selector_required" in str(code))],
                "missing_required_fields": [code for code in canonical_errors if "required" in str(code)],
                "prompt_interpretation_issue": ("snapshot_selector_missing" in root_cause_tags),
                "semantic_reasoning_error": ("semantic_action_choice_error" in root_cause_tags),
                "root_cause_tags": root_cause_tags,
            }
        )

    baseline_rows = _load_baseline_rows()
    baseline_canonical_true = sum(1 for row in baseline_rows if row.get("canonical_contract_valid") is True)
    baseline_count = len(baseline_rows)

    report = {
        "status": "completed",
        "phase": "phase1",
        "run_dir": str(run_dir),
        "config_d_rows": len(d_rows),
        "config_d_canonical_failures": sum(1 for row in d_rows if row.get("canonical_contract_valid") is not True),
        "config_d_semantic_failures": sum(1 for row in d_rows if row.get("semantic_correct") is False),
        "config_d_failure_details": failures,
        "baseline_source": str(BASELINE_CORRECTED_ROWS_PATH if BASELINE_CORRECTED_ROWS_PATH.is_file() else BASELINE_ROWS_PATH),
        "baseline_canonical_valid_count": baseline_canonical_true,
        "baseline_total_count": baseline_count,
        "baseline_canonical_valid_rate": (baseline_canonical_true / baseline_count) if baseline_count else None,
        "cumulative_usage": _reconcile_cumulative_usage(),
    }
    _write_json(summary_path, report)
    return report


def run_phase2(
    *,
    run_dir: Path,
    timeout_seconds: float,
    max_new_attempts: int,
    config_keys: list[str] | None = None,
    failure_first: bool = True,
) -> dict[str, Any]:
    load_dotenv(REPO_ROOT / ".env", override=False)
    api_key = os.getenv("OPENROUTER_API_KEY", "").strip()
    base_url = os.getenv("OPENAI_BASE_URL", "").strip() or "https://128.171.10.83:9443/v1"

    raw_dir = run_dir / "raw"
    raw_dir.mkdir(parents=True, exist_ok=True)
    rows_path = raw_dir / "phase2_rows.jsonl"
    rows_json = raw_dir / "phase2_rows.json"
    summary_path = raw_dir / "phase2_summary.json"

    state = raw_dir / "attempt_ledger_state.json"
    lock = raw_dir / "attempt_ledger_state.lock"
    lock.touch(exist_ok=True)
    ledger = AttemptLedger(state, lock, max_attempts=MAX_TOTAL_ATTEMPTS)

    scenario_specs = _build_scenarios()
    scenario_map = dict(scenario_specs) if isinstance(scenario_specs, dict) else {spec.id: spec for spec in scenario_specs}
    target_scenarios = list(SCENARIO_EVIDENCE.keys())
    if failure_first:
        failures = ["clear_detection", "ambiguous_identity_candidates", "track_history_requests", "follow_up_resolution"]
        ordered = [scenario for scenario in failures if scenario in target_scenarios]
        ordered.extend([scenario for scenario in target_scenarios if scenario not in ordered])
        target_scenarios = ordered

    if config_keys:
        selected_configs = [CONFIG_BY_KEY[key] for key in config_keys if key in CONFIG_BY_KEY]
        if not selected_configs:
            selected_configs = list(CONFIGS)
    else:
        selected_configs = list(CONFIGS)

    baseline = _load_baseline_rows()
    baseline_lookup = {(row.get("scenario_id"), int(row.get("trial_index") or 0)): row for row in baseline}

    rows: list[dict[str, Any]] = []
    new_attempts_used = 0

    for config in selected_configs:
        consecutive_missing = 0
        for scenario_id in target_scenarios:
            for trial_index in (1, 2):
                if config.key == "A":
                    source = baseline_lookup.get((scenario_id, trial_index))
                    if isinstance(source, dict):
                        replayed = dict(source)
                        replayed["config_key"] = "A"
                        replayed["config_label"] = config.label
                        replayed["phase"] = "phase2"
                        replayed["reused_from_baseline"] = True
                        if "missing_decision" not in replayed:
                            normalized_decision = replayed.get("normalized_decision_payload")
                            replayed["missing_decision"] = not isinstance(normalized_decision, dict)
                        if "empty_decision" not in replayed:
                            normalized_decision = replayed.get("normalized_decision_payload")
                            replayed["empty_decision"] = isinstance(normalized_decision, dict) and len(normalized_decision) == 0
                        rows.append(replayed)
                        _append_jsonl(rows_path, replayed)
                        continue

                if not api_key:
                    return {
                        "status": "blocked",
                        "reason": "missing_openrouter_api_key",
                        "phase": "phase2",
                        "run_dir": str(run_dir),
                    }
                if new_attempts_used >= max_new_attempts:
                    break

                evidence = SCENARIO_EVIDENCE[scenario_id]
                scenario_spec = scenario_map.get(scenario_id)
                if scenario_spec is None:
                    continue

                detref = _load_json(evidence.detref_path)
                envelope = _load_json(evidence.envelope_path)
                frame_ref = _load_json(evidence.frame_ref_path)
                frame_reference = frame_ref.get("tracking_frame_reference") if isinstance(frame_ref.get("tracking_frame_reference"), str) else None
                detection = _build_detection_from_detref(detref)
                follow_up_context = _build_follow_up_context(
                    envelope,
                    scenario_id,
                    dict(scenario_spec.follow_up_context) if isinstance(scenario_spec.follow_up_context, dict) else None,
                )
                structured = _build_structured_input(
                    scenario_id=scenario_id,
                    detections=[detection],
                    follow_up_context=follow_up_context,
                )
                system_prompt = _build_system_prompt(config.compact_prompt, prompt_style=config.prompt_style)
                user_text = _build_user_text(structured, config.compact_prompt, prompt_style=config.prompt_style)
                payload = _responses_payload(
                    config=config,
                    system_prompt=system_prompt,
                    user_text=user_text,
                    image_data_url=_file_to_data_url(evidence.frame_path),
                    max_output_tokens=config.max_output_tokens,
                )

                attempt_key = f"phase2::{config.key}::{scenario_id}::trial{trial_index}"
                created, reservation = ledger.reserve(attempt_key)
                if not created:
                    continue

                raw_response, http_status, timeout, error_text, latency_seconds = _run_provider_call(
                    payload,
                    base_url=base_url,
                    api_key=api_key,
                    timeout_seconds=timeout_seconds,
                )
                provider_completion = isinstance(http_status, int) and 200 <= http_status < 300 and isinstance(raw_response, dict)

                extracted: str | None = None
                finish_reason: str | None = None
                prompt_tokens: int | None = None
                completion_tokens: int | None = None
                reasoning_tokens: int | None = None
                truncation = False
                if isinstance(raw_response, dict):
                    extracted, finish_reason, prompt_tokens, completion_tokens, reasoning_tokens = _extract_assistant_text_responses(raw_response)
                    status_value = raw_response.get("status")
                    truncation = isinstance(status_value, str) and status_value in {"incomplete", "max_output_tokens"}

                latency_ms = round(latency_seconds * 1000.0, 3)
                row = _evaluate_row(
                    config=config,
                    scenario_id=scenario_id,
                    trial_index=trial_index,
                    extracted_response=extracted,
                    provider_completion=provider_completion,
                    timeout=timeout,
                    truncation=truncation,
                    latency_ms=latency_ms,
                    prompt_tokens=prompt_tokens,
                    completion_tokens=completion_tokens,
                    raw_response=raw_response,
                    error_text=error_text,
                    scenario_spec=scenario_spec,
                    follow_up_context=follow_up_context,
                    detections=[detection],
                )
                row.update(
                    {
                        "phase": "phase2",
                        "attempt_key": attempt_key,
                        "attempt_index": reservation.get("attempt_index"),
                        "http_status": http_status,
                        "finish_reason": finish_reason,
                        "reasoning_tokens": reasoning_tokens,
                        "reused_from_baseline": False,
                    }
                )
                rows.append(row)
                _append_jsonl(rows_path, row)

                estimated_cost = row.get("estimated_cost_usd") if isinstance(row.get("estimated_cost_usd"), (int, float)) else None
                ledger.finalize(attempt_key, estimated_cost_usd=(float(estimated_cost) if estimated_cost is not None else None))
                new_attempts_used += 1

                if row.get("missing_decision") is True:
                    consecutive_missing += 1
                else:
                    consecutive_missing = 0
                if consecutive_missing >= 6:
                    break
            if new_attempts_used >= max_new_attempts:
                break

    summary = _phase2_summary(rows)
    leading_config = _select_leading_config(summary)
    report = {
        "status": "completed",
        "phase": "phase2",
        "run_dir": str(run_dir),
        "rows_path": str(rows_json),
        "summary_path": str(summary_path),
        "new_attempts_used": new_attempts_used,
        "phase2_max_new_attempts": max_new_attempts,
        "phase2_config_keys": [cfg.key for cfg in selected_configs],
        "phase2_failure_first": failure_first,
        "leading_config": leading_config,
        "config_summary": summary,
    }
    _write_json(rows_json, rows)
    _write_json(summary_path, report)
    return report


def run_phase3(*, run_dir: Path, timeout_seconds: float, max_new_attempts: int) -> dict[str, Any]:
    phase2_summary_path = run_dir / "raw" / "phase2_summary.json"
    if not phase2_summary_path.is_file():
        return {"status": "blocked", "phase": "phase3", "reason": "phase2_summary_missing", "run_dir": str(run_dir)}

    phase2_report = json.loads(phase2_summary_path.read_text(encoding="utf-8"))
    config_summary = phase2_report.get("config_summary") if isinstance(phase2_report.get("config_summary"), dict) else {}
    leader = phase2_report.get("leading_config") if isinstance(phase2_report.get("leading_config"), str) else None
    if leader is None or leader not in config_summary:
        return {"status": "blocked", "phase": "phase3", "reason": "no_leading_config", "run_dir": str(run_dir)}

    load_dotenv(REPO_ROOT / ".env", override=False)
    api_key = os.getenv("OPENROUTER_API_KEY", "").strip()
    base_url = os.getenv("OPENAI_BASE_URL", "").strip() or "https://128.171.10.83:9443/v1"
    if not api_key:
        return {
            "status": "blocked",
            "phase": "phase3",
            "reason": "missing_openrouter_api_key",
            "run_dir": str(run_dir),
        }

    selected_config = CONFIG_BY_KEY.get(leader)
    if selected_config is None:
        return {
            "status": "blocked",
            "phase": "phase3",
            "reason": "leading_config_not_defined",
            "leading_config": leader,
            "run_dir": str(run_dir),
        }

    raw_dir = run_dir / "raw"
    raw_dir.mkdir(parents=True, exist_ok=True)
    rows_path = raw_dir / "phase3_rows.jsonl"
    rows_json = raw_dir / "phase3_rows.json"
    summary_out = raw_dir / "phase3_summary.json"

    state = raw_dir / "attempt_ledger_state.json"
    lock = raw_dir / "attempt_ledger_state.lock"
    lock.touch(exist_ok=True)
    ledger = AttemptLedger(state, lock, max_attempts=MAX_TOTAL_ATTEMPTS)

    scenario_specs = _build_scenarios()
    scenario_map = dict(scenario_specs) if isinstance(scenario_specs, dict) else {spec.id: spec for spec in scenario_specs}
    target_scenarios = list(SCENARIO_EVIDENCE.keys())

    rows: list[dict[str, Any]] = []
    new_attempts_used = 0
    trials = (1, 2, 3)

    for scenario_id in target_scenarios:
        for trial_index in trials:
            if new_attempts_used >= max_new_attempts:
                break

            scenario_spec = scenario_map.get(scenario_id)
            if scenario_spec is None:
                continue

            evidence = SCENARIO_EVIDENCE[scenario_id]
            detref = _load_json(evidence.detref_path)
            envelope = _load_json(evidence.envelope_path)
            detection = _build_detection_from_detref(detref)
            follow_up_context = _build_follow_up_context(
                envelope,
                scenario_id,
                dict(scenario_spec.follow_up_context) if isinstance(scenario_spec.follow_up_context, dict) else None,
            )
            structured = _build_structured_input(
                scenario_id=scenario_id,
                detections=[detection],
                follow_up_context=follow_up_context,
            )
            system_prompt = _build_system_prompt(selected_config.compact_prompt, prompt_style=selected_config.prompt_style)
            user_text = _build_user_text(structured, selected_config.compact_prompt, prompt_style=selected_config.prompt_style)
            payload = _responses_payload(
                config=selected_config,
                system_prompt=system_prompt,
                user_text=user_text,
                image_data_url=_file_to_data_url(evidence.frame_path),
                max_output_tokens=selected_config.max_output_tokens,
            )

            attempt_key = f"phase3::{selected_config.key}::{scenario_id}::trial{trial_index}"
            created, reservation = ledger.reserve(attempt_key)
            if not created:
                continue

            started_total = time.perf_counter()
            raw_response, http_status, timeout, error_text, provider_seconds = _run_provider_call(
                payload,
                base_url=base_url,
                api_key=api_key,
                timeout_seconds=timeout_seconds,
            )
            provider_completion = isinstance(http_status, int) and 200 <= http_status < 300 and isinstance(raw_response, dict)

            extracted: str | None = None
            finish_reason: str | None = None
            prompt_tokens: int | None = None
            completion_tokens: int | None = None
            reasoning_tokens: int | None = None
            truncation = False
            if isinstance(raw_response, dict):
                extracted, finish_reason, prompt_tokens, completion_tokens, reasoning_tokens = _extract_assistant_text_responses(raw_response)
                status_value = raw_response.get("status")
                truncation = isinstance(status_value, str) and status_value in {"incomplete", "max_output_tokens"}

            provider_latency_ms = round(provider_seconds * 1000.0, 3)
            total_latency_ms = round((time.perf_counter() - started_total) * 1000.0, 3)
            application_overhead_ms = round(max(0.0, total_latency_ms - provider_latency_ms), 3)

            row = _evaluate_row(
                config=selected_config,
                scenario_id=scenario_id,
                trial_index=trial_index,
                extracted_response=extracted,
                provider_completion=provider_completion,
                timeout=timeout,
                truncation=truncation,
                latency_ms=provider_latency_ms,
                prompt_tokens=prompt_tokens,
                completion_tokens=completion_tokens,
                raw_response=raw_response,
                error_text=error_text,
                scenario_spec=scenario_spec,
                follow_up_context=follow_up_context,
                detections=[detection],
            )
            row.update(
                {
                    "phase": "phase3",
                    "attempt_key": attempt_key,
                    "attempt_index": reservation.get("attempt_index"),
                    "http_status": http_status,
                    "finish_reason": finish_reason,
                    "reasoning_tokens": reasoning_tokens,
                    "provider_latency_ms": provider_latency_ms,
                    "application_overhead_ms": application_overhead_ms,
                }
            )
            rows.append(row)
            _append_jsonl(rows_path, row)

            estimated_cost = row.get("estimated_cost_usd") if isinstance(row.get("estimated_cost_usd"), (int, float)) else None
            ledger.finalize(attempt_key, estimated_cost_usd=(float(estimated_cost) if estimated_cost is not None else None))
            new_attempts_used += 1
        if new_attempts_used >= max_new_attempts:
            break

    latencies = [float(row.get("provider_latency_ms")) for row in rows if isinstance(row.get("provider_latency_ms"), (int, float))]
    overheads = [float(row.get("application_overhead_ms")) for row in rows if isinstance(row.get("application_overhead_ms"), (int, float))]

    def _p95(values: list[float]) -> float | None:
        if not values:
            return None
        ordered = sorted(values)
        idx = min(len(ordered) - 1, max(0, int(0.95 * (len(ordered) - 1))))
        return ordered[idx]

    scenario_breakdown: dict[str, Any] = {}
    for scenario_id in target_scenarios:
        subset = [row for row in rows if row.get("scenario_id") == scenario_id]
        n = len(subset)
        if n == 0:
            continue
        scenario_breakdown[scenario_id] = {
            "attempts": n,
            "canonical_valid_rate": sum(1 for row in subset if row.get("canonical_contract_valid") is True) / n,
            "semantic_correct_rate": sum(1 for row in subset if row.get("semantic_correct") is True) / n,
            "timeout_rate": sum(1 for row in subset if row.get("timeout") is True) / n,
            "truncation_rate": sum(1 for row in subset if row.get("truncation") is True) / n,
            "provider_latency_median_ms": statistics.median([float(row.get("provider_latency_ms")) for row in subset if isinstance(row.get("provider_latency_ms"), (int, float))]) if subset else None,
        }

    canonical_valid_rate = (sum(1 for row in rows if row.get("canonical_contract_valid") is True) / len(rows)) if rows else 0.0
    semantic_correct_rate = (sum(1 for row in rows if row.get("semantic_correct") is True) / len(rows)) if rows else 0.0
    timeout_rate = (sum(1 for row in rows if row.get("timeout") is True) / len(rows)) if rows else 0.0
    truncation_rate = (sum(1 for row in rows if row.get("truncation") is True) / len(rows)) if rows else 0.0
    incorrect_identity_associations = sum(1 for row in rows if row.get("incorrect_identity_association") is True)
    fabricated_evidence_signals = sum(
        1
        for row in rows
        if any(str(code).startswith("decision_evidence_reference") for code in (row.get("canonical_validation_errors") or []))
    )

    meets_targets = bool(
        len(rows) > 0
        and canonical_valid_rate >= 0.95
        and semantic_correct_rate >= 0.90
        and (statistics.median(latencies) / 1000.0 if latencies else 999.0) < 3.0
        and ((_p95(latencies) / 1000.0) if _p95(latencies) is not None else 999.0) < 5.0
        and truncation_rate <= 0.02
        and timeout_rate <= 0.05
        and incorrect_identity_associations == 0
        and fabricated_evidence_signals == 0
    )

    report = {
        "status": "completed",
        "phase": "phase3",
        "run_dir": str(run_dir),
        "leading_config": leader,
        "new_attempts_used": new_attempts_used,
        "phase3_max_new_attempts": max_new_attempts,
        "rows_path": str(rows_json),
        "summary_path": str(summary_out),
        "aggregate": {
            "attempts": len(rows),
            "canonical_valid_rate": canonical_valid_rate,
            "semantic_correct_rate": semantic_correct_rate,
            "timeout_rate": timeout_rate,
            "truncation_rate": truncation_rate,
            "incorrect_identity_association_count": incorrect_identity_associations,
            "fabricated_evidence_signal_count": fabricated_evidence_signals,
            "provider_latency_median_ms": statistics.median(latencies) if latencies else None,
            "provider_latency_p95_ms": _p95(latencies),
            "application_overhead_median_ms": statistics.median(overheads) if overheads else None,
            "estimated_cost_total_usd": sum(float(row.get("estimated_cost_usd") or 0.0) for row in rows),
        },
        "scenario_breakdown": scenario_breakdown,
        "targets": {
            "canonical_valid_rate": 0.95,
            "semantic_correct_rate": 0.90,
            "provider_latency_median_seconds": 3.0,
            "provider_latency_p95_seconds": 5.0,
            "truncation_rate": 0.02,
            "timeout_rate": 0.05,
            "incorrect_identity_association_count": 0,
            "fabricated_evidence_signal_count": 0,
        },
        "meets_targets": meets_targets,
        "recommendation": (
            "proceed_feature_flagged_gemini_integration"
            if meets_targets
            else "continue_gemini_refinement_keep_qwen_rollback"
        ),
    }

    _write_json(rows_json, rows)
    _write_json(summary_out, report)
    return report


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Gemini tracking output contract recovery harness")
    parser.add_argument("--run-dir", type=str, default="", help="Optional explicit run directory")
    parser.add_argument("--phase", type=str, default="all", choices=["phase1", "phase2", "phase3", "all"], help="Which phase to run")
    parser.add_argument("--timeout-seconds", type=float, default=8.0)
    parser.add_argument("--phase2-max-new-attempts", type=int, default=PHASE2_MAX_NEW_ATTEMPTS)
    parser.add_argument("--phase3-max-new-attempts", type=int, default=PHASE3_MAX_NEW_ATTEMPTS)
    parser.add_argument(
        "--phase2-config-keys",
        type=str,
        default="",
        help="Optional comma-separated config keys to run for phase2 (e.g. D,F,G).",
    )
    parser.add_argument(
        "--phase2-no-failure-first",
        action="store_true",
        help="Disable failure-scenario-first ordering for phase2.",
    )
    return parser.parse_args()


def main() -> int:
    args = _parse_args()
    run_dir = Path(args.run_dir).expanduser().resolve() if args.run_dir else (DEFAULT_EXPERIMENTS_DIR / f"gemini_tracking_contract_recovery_{_ts()}")
    run_dir.mkdir(parents=True, exist_ok=True)

    outputs: dict[str, Any] = {"run_dir": str(run_dir), "phase_outputs": {}}

    if args.phase in {"phase1", "all"}:
        phase1 = run_phase1(run_dir=run_dir)
        outputs["phase_outputs"]["phase1"] = phase1
        if args.phase == "phase1":
            _write_json(run_dir / "raw" / "recovery_report.json", outputs)
            print(json.dumps(outputs, indent=2))
            return 0 if phase1.get("status") == "completed" else 1

    if args.phase in {"phase2", "all"}:
        config_keys = [item.strip().upper() for item in str(args.phase2_config_keys).split(",") if item.strip()]
        phase2 = run_phase2(
            run_dir=run_dir,
            timeout_seconds=float(args.timeout_seconds),
            max_new_attempts=max(0, int(args.phase2_max_new_attempts)),
            config_keys=config_keys,
            failure_first=(not bool(args.phase2_no_failure_first)),
        )
        outputs["phase_outputs"]["phase2"] = phase2
        if phase2.get("status") not in {"completed"}:
            print(json.dumps(outputs, indent=2))
            return 1

    if args.phase in {"phase3", "all"}:
        phase3 = run_phase3(
            run_dir=run_dir,
            timeout_seconds=float(args.timeout_seconds),
            max_new_attempts=max(0, int(args.phase3_max_new_attempts)),
        )
        outputs["phase_outputs"]["phase3"] = phase3

    _write_json(run_dir / "raw" / "recovery_report.json", outputs)
    print(json.dumps(outputs, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
