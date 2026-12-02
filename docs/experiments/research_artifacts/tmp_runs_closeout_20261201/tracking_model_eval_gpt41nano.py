from __future__ import annotations

import argparse
import asyncio
import json
import os
import statistics
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from dotenv import load_dotenv
from openai import AsyncOpenAI

REPO_ROOT = Path('/Users/jaaroncabsaban/Documents/GitHub/mcp-server-camera-tracker').resolve()
import sys
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from camera_tracker.agents.tracking.agent_tracking import (
    DEFAULT_OPENAI_BASE_URL,
    LLMVisualTrackingAgent,
    TRACKING_VLM_MODEL,
    _extract_json_object,
    _reset_tracking_skill_prompt_cache_for_tests,
    _resolve_tracking_skill_candidate_paths,
    _validate_decision_evidence_references_against_context,
    load_tracking_agent_skill,
)
from tools.tracking_agent_latency_diagnostic import (
    FIXED_EVENT_REASONS,
    FIXED_INLINE_IMAGE_DATA_URL,
    _build_fixed_detection_candidates,
)

TRACKING_CONCISE_PROMPT = (
    "You are a visual tracking agent. Return one JSON object only with keys: proposals, uncertainty_flags, supporting_evidence, optional decision. "
    "Actions allowed: request_identity_snapshot, request_additional_tracking_evidence, propose_identity_association, inconclusive. "
    "For request_identity_snapshot and request_additional_tracking_evidence, emit no actionable proposals. "
    "If evidence is insufficient or conflicting, use inconclusive with concise reason. "
    "For proposals include detection_id, proposed_track_id, association_confidence, occlusion_likelihood, id_switch_risk, depth_conflict_flag, position_conflict_flag, uncertainties, supporting_evidence. "
    "When identity_candidate_evidence is usable, include detection_reference, proposed_app_identity_id or null, rejected_app_identity_ids, identity_evidence_refs, identity_snapshot_generation, identity_snapshot_version, identity_resolution_status. "
    "Do not invent IDs, measurements, or evidence references. JSON only."
)

PRICING_PER_MILLION = {
    "gpt-4.1-nano": {
        "input": 0.10,
        "output": 0.40,
    }
}


TRACKING_RESPONSE_SCHEMA = {
    "type": "object",
    "properties": {
        "proposals": {
            "type": "array",
            "items": {
                "type": "object",
                "additionalProperties": True,
            },
        },
        "uncertainty_flags": {
            "type": "array",
            "items": {"type": "string"},
        },
        "supporting_evidence": {
            "type": "array",
            "items": {"type": "string"},
        },
        "decision": {
            "type": ["object", "null"],
            "additionalProperties": True,
        },
    },
    "required": [
        "proposals",
        "uncertainty_flags",
        "supporting_evidence",
    ],
    "additionalProperties": True,
}


TRACKING_RESPONSE_SCHEMA_STRICT = {
    'type': 'object',
    'additionalProperties': False,
    'properties': {
        'proposals': {
            'type': 'array',
            'items': {
                'type': 'object',
                'additionalProperties': False,
                'properties': {
                    'detection_id': {'type': 'string'},
                    'proposed_track_id': {'type': ['string', 'null']},
                    'association_confidence': {'type': ['number', 'null']},
                    'occlusion_likelihood': {'type': ['number', 'null']},
                    'id_switch_risk': {'type': ['number', 'null']},
                    'depth_conflict_flag': {'type': ['boolean', 'null']},
                    'position_conflict_flag': {'type': ['boolean', 'null']},
                    'uncertainties': {
                        'type': 'array',
                        'items': {'type': 'string'},
                    },
                    'supporting_evidence': {
                        'type': 'array',
                        'items': {'type': 'string'},
                    },
                    'detection_reference': {'type': ['string', 'null']},
                    'proposed_app_identity_id': {'type': ['string', 'null']},
                    'rejected_app_identity_ids': {
                        'type': 'array',
                        'items': {'type': 'string'},
                    },
                    'identity_evidence_refs': {
                        'type': 'array',
                        'items': {'type': 'string'},
                    },
                    'identity_snapshot_generation': {'type': ['integer', 'null']},
                    'identity_snapshot_version': {'type': ['integer', 'null']},
                    'identity_resolution_status': {'type': ['string', 'null']},
                },
                'required': [
                    'detection_id',
                    'proposed_track_id',
                    'association_confidence',
                    'occlusion_likelihood',
                    'id_switch_risk',
                    'depth_conflict_flag',
                    'position_conflict_flag',
                    'uncertainties',
                    'supporting_evidence',
                    'detection_reference',
                    'proposed_app_identity_id',
                    'rejected_app_identity_ids',
                    'identity_evidence_refs',
                    'identity_snapshot_generation',
                    'identity_snapshot_version',
                    'identity_resolution_status',
                ],
            },
        },
        'uncertainty_flags': {
            'type': 'array',
            'items': {'type': 'string'},
        },
        'supporting_evidence': {
            'type': 'array',
            'items': {'type': 'string'},
        },
        'decision': {
            'type': ['object', 'null'],
            'additionalProperties': False,
            'properties': {
                'action': {
                    'type': 'string',
                    'enum': [
                        'request_identity_snapshot',
                        'request_additional_tracking_evidence',
                        'propose_identity_association',
                        'inconclusive',
                    ],
                },
                'investigation_id': {'type': ['string', 'null']},
                'correlation_id': {'type': ['string', 'null']},
                'reason': {'type': ['string', 'null']},
                'uncertainty': {
                    'type': ['array', 'null'],
                    'items': {'type': 'string'},
                },
                'evidence_references': {
                    'type': ['object', 'null'],
                    'additionalProperties': False,
                    'properties': {
                        'frame_reference': {'type': ['string', 'null']},
                        'detection_reference': {'type': ['string', 'null']},
                        'tracking_message_id': {'type': ['string', 'null']},
                    },
                    'required': [
                        'frame_reference',
                        'detection_reference',
                        'tracking_message_id',
                    ],
                },
                'provenance': {
                    'type': ['object', 'null'],
                    'additionalProperties': False,
                    'properties': {
                        'source': {'type': ['string', 'null']},
                        'strategy': {'type': ['string', 'null']},
                        'confidence_note': {'type': ['string', 'null']},
                    },
                    'required': ['source', 'strategy', 'confidence_note'],
                },
                'snapshot_constraints': {
                    'type': ['object', 'null'],
                    'additionalProperties': False,
                    'properties': {
                        'min_source_generation': {'type': ['integer', 'null']},
                        'min_source_version': {'type': ['integer', 'null']},
                    },
                    'required': ['min_source_generation', 'min_source_version'],
                },
                'tool_requests': {
                    'type': ['array', 'null'],
                    'items': {
                        'type': 'object',
                        'additionalProperties': False,
                        'properties': {
                            'request_id': {'type': ['string', 'null']},
                            'tool_name': {'type': ['string', 'null']},
                            'arguments': {
                                'type': ['object', 'null'],
                                'additionalProperties': False,
                                'properties': {
                                    'app_identity_id': {'type': ['string', 'null']},
                                    'detection_reference': {'type': ['string', 'null']},
                                    'include_history': {'type': ['boolean', 'null']},
                                    'max_history_entries': {'type': ['integer', 'null']},
                                    'max_candidates': {'type': ['integer', 'null']},
                                    'min_source_generation': {'type': ['integer', 'null']},
                                    'min_source_version': {'type': ['integer', 'null']},
                                    'stale_after_seconds': {'type': ['number', 'null']},
                                    'track_id': {'type': ['string', 'null']},
                                    'max_messages': {'type': ['integer', 'null']},
                                    'max_history_records': {'type': ['integer', 'null']},
                                    'max_scan_records': {'type': ['integer', 'null']},
                                    'now_timestamp': {'type': ['number', 'null']},
                                    'investigation_id': {'type': ['string', 'null']},
                                    'correlation_id': {'type': ['string', 'null']},
                                },
                                'required': [
                                    'app_identity_id',
                                    'detection_reference',
                                    'include_history',
                                    'max_history_entries',
                                    'max_candidates',
                                    'min_source_generation',
                                    'min_source_version',
                                    'stale_after_seconds',
                                    'track_id',
                                    'max_messages',
                                    'max_history_records',
                                    'max_scan_records',
                                    'now_timestamp',
                                    'investigation_id',
                                    'correlation_id',
                                ],
                            },
                        },
                        'required': ['request_id', 'tool_name', 'arguments'],
                    },
                },
            },
            'required': [
                'action',
                'investigation_id',
                'correlation_id',
                'reason',
                'uncertainty',
                'evidence_references',
                'provenance',
                'snapshot_constraints',
                'tool_requests',
            ],
        },
    },
    'required': [
        'proposals',
        'uncertainty_flags',
        'supporting_evidence',
        'decision',
    ],
}


SUPPORTED_TYPE_VALUES = {'string', 'number', 'boolean', 'integer', 'object', 'array', 'null'}
UNSUPPORTED_SCHEMA_KEYWORDS = {
    'minLength', 'maxLength', 'pattern', 'format',
    'minimum', 'maximum', 'multipleOf',
    'patternProperties', 'unevaluatedProperties', 'propertyNames', 'minProperties', 'maxProperties',
    'unevaluatedItems', 'contains', 'minContains', 'maxContains', 'minItems', 'maxItems', 'uniqueItems',
}


def _sanitize_string(value: str, *, max_len: int = 2000) -> str:
    cleaned = ''.join(ch for ch in str(value) if ch == '\n' or 32 <= ord(ch) <= 126)
    if len(cleaned) <= max_len:
        return cleaned
    return cleaned[:max_len] + f'...[truncated {len(cleaned) - max_len} chars]'


def _bounded_text(value: Any, *, max_len: int = 4000) -> str | None:
    if not isinstance(value, str):
        return None
    return _sanitize_string(value, max_len=max_len)


def _sanitize_provider_error_detail(error: Exception) -> dict[str, Any]:
    sanitized: dict[str, Any] = {
        'exception_class': type(error).__name__,
        'http_status': (int(getattr(error, 'status_code')) if isinstance(getattr(error, 'status_code', None), int) else None),
        'provider_error_code': _bounded_text(getattr(error, 'code', None), max_len=128),
        'message': _bounded_text(str(error), max_len=2000),
        'body_excerpt': None,
    }
    body = getattr(error, 'body', None)
    if isinstance(body, dict):
        raw = json.dumps(body, ensure_ascii=False)
        sanitized['body_excerpt'] = _sanitize_string(raw, max_len=3500)
    elif isinstance(body, str):
        sanitized['body_excerpt'] = _sanitize_string(body, max_len=3500)

    response = getattr(error, 'response', None)
    if sanitized['body_excerpt'] is None and response is not None:
        for attr_name in ('text', 'content'):
            attr = getattr(response, attr_name, None)
            try:
                if callable(attr):
                    value = attr()
                else:
                    value = attr
                if isinstance(value, bytes):
                    value = value.decode('utf-8', errors='replace')
                if isinstance(value, str) and value.strip():
                    sanitized['body_excerpt'] = _sanitize_string(value, max_len=3500)
                    break
            except Exception:
                continue

    if isinstance(sanitized.get('body_excerpt'), str):
        redacted = sanitized['body_excerpt']
        redacted = redacted.replace(FIXED_INLINE_IMAGE_DATA_URL, '[redacted_image_data_url]')
        sanitized['body_excerpt'] = redacted

    return sanitized


def _extract_message_content_text(message_content: Any) -> str | None:
    if isinstance(message_content, str):
        return message_content
    if isinstance(message_content, list):
        chunks: list[str] = []
        for item in message_content:
            if isinstance(item, dict):
                text = item.get('text')
                if isinstance(text, str):
                    chunks.append(text)
        if chunks:
            return '\n'.join(chunks)
    return None


def _extract_refusal_from_choice(choice: Any) -> str | None:
    message = getattr(choice, 'message', None)
    refusal = getattr(message, 'refusal', None) if message is not None else None
    if isinstance(refusal, str) and refusal.strip():
        return refusal.strip()
    if isinstance(refusal, list):
        parts: list[str] = []
        for item in refusal:
            if isinstance(item, dict) and isinstance(item.get('text'), str):
                parts.append(item['text'])
            elif isinstance(item, str):
                parts.append(item)
        merged = '\n'.join(p.strip() for p in parts if isinstance(p, str) and p.strip())
        return merged or None
    return None


def _extract_provider_debug(response: Any | None = None, error: Exception | None = None) -> dict[str, Any]:
    out: dict[str, Any] = {
        'raw_assistant_response_text': None,
        'raw_assistant_response_text_available': False,
        'provider_finish_reason': None,
        'model_refusal': None,
        'json_parse_error': None,
        'provider_http_error': None,
        'provider_http_status': None,
        'provider_error_code': None,
    }
    if response is not None:
        choices = getattr(response, 'choices', None)
        if isinstance(choices, list) and choices:
            first = choices[0]
            out['provider_finish_reason'] = _bounded_text(getattr(first, 'finish_reason', None), max_len=64)
            message = getattr(first, 'message', None)
            raw_text = _extract_message_content_text(getattr(message, 'content', None) if message is not None else None)
            if isinstance(raw_text, str):
                out['raw_assistant_response_text'] = _sanitize_string(raw_text, max_len=4000)
                out['raw_assistant_response_text_available'] = True
            refusal = _extract_refusal_from_choice(first)
            if refusal:
                out['model_refusal'] = _sanitize_string(refusal, max_len=1500)

    if error is not None:
        err_detail = _sanitize_provider_error_detail(error)
        out['provider_http_error'] = err_detail
        out['provider_http_status'] = err_detail.get('http_status')
        out['provider_error_code'] = err_detail.get('provider_error_code')

    return out


def _json_type_name(value: Any) -> str:
    if value is None:
        return 'null'
    if isinstance(value, bool):
        return 'boolean'
    if isinstance(value, int) and not isinstance(value, bool):
        return 'integer'
    if isinstance(value, float):
        return 'number'
    if isinstance(value, str):
        return 'string'
    if isinstance(value, list):
        return 'array'
    if isinstance(value, dict):
        return 'object'
    return type(value).__name__


def _matches_schema_type(value: Any, expected: str) -> bool:
    if expected == 'null':
        return value is None
    if expected == 'string':
        return isinstance(value, str)
    if expected == 'boolean':
        return isinstance(value, bool)
    if expected == 'integer':
        return isinstance(value, int) and not isinstance(value, bool)
    if expected == 'number':
        return (isinstance(value, int) and not isinstance(value, bool)) or isinstance(value, float)
    if expected == 'array':
        return isinstance(value, list)
    if expected == 'object':
        return isinstance(value, dict)
    return False


def _schema_field_diagnostics(payload: dict[str, Any] | None, schema: dict[str, Any]) -> dict[str, Any]:
    report = {
        'missing_required_fields': [],
        'incorrect_field_types': [],
        'unexpected_fields': [],
    }

    def walk(value: Any, node: dict[str, Any], path: str) -> None:
        node_type = node.get('type')
        expected_types = node_type if isinstance(node_type, list) else ([node_type] if isinstance(node_type, str) else [])
        if expected_types:
            if not any(_matches_schema_type(value, t) for t in expected_types):
                report['incorrect_field_types'].append({
                    'path': path,
                    'expected': expected_types,
                    'actual': _json_type_name(value),
                })
                return

        if isinstance(value, dict):
            props = node.get('properties') if isinstance(node.get('properties'), dict) else {}
            required = node.get('required') if isinstance(node.get('required'), list) else []
            for key in required:
                if isinstance(key, str) and key not in value:
                    report['missing_required_fields'].append({'path': f'{path}.{key}' if path else key})
            if node.get('additionalProperties') is False:
                for key in value.keys():
                    if key not in props:
                        report['unexpected_fields'].append({'path': f'{path}.{key}' if path else key})
            for key, sub_schema in props.items():
                if key in value and isinstance(sub_schema, dict):
                    child_path = f'{path}.{key}' if path else key
                    walk(value.get(key), sub_schema, child_path)
        elif isinstance(value, list):
            items = node.get('items') if isinstance(node.get('items'), dict) else None
            if items is not None:
                for idx, item in enumerate(value):
                    walk(item, items, f'{path}[{idx}]')

    if isinstance(payload, dict):
        walk(payload, schema, '')
    return report


def _validate_strict_schema_structure(schema: dict[str, Any]) -> dict[str, Any]:
    errors: list[str] = []
    warnings: list[str] = []

    def walk(node: Any, path: str, root: bool = False) -> None:
        if not isinstance(node, dict):
            return

        for key in node.keys():
            if key in UNSUPPORTED_SCHEMA_KEYWORDS:
                errors.append(f'{path or "$"}: unsupported keyword {key}')

        node_type = node.get('type')
        if root and node_type == 'anyOf':
            errors.append('$: root schema cannot be anyOf')

        allowed_types: list[str] = []
        if isinstance(node_type, str):
            allowed_types = [node_type]
        elif isinstance(node_type, list):
            allowed_types = [t for t in node_type if isinstance(t, str)]

        for t in allowed_types:
            if t not in SUPPORTED_TYPE_VALUES:
                errors.append(f'{path or "$"}: unsupported type {t}')

        if 'object' in allowed_types:
            if node.get('additionalProperties') is not False:
                errors.append(f'{path or "$"}: object must set additionalProperties=false')
            props = node.get('properties') if isinstance(node.get('properties'), dict) else {}
            required = node.get('required') if isinstance(node.get('required'), list) else []
            prop_keys = [k for k in props.keys() if isinstance(k, str)]
            required_set = {k for k in required if isinstance(k, str)}
            for key in prop_keys:
                if key not in required_set:
                    errors.append(f'{path or "$"}: property `{key}` missing from required')
            for key in required_set:
                if key not in props:
                    errors.append(f'{path or "$"}: required key `{key}` missing from properties')
            for key, sub_schema in props.items():
                walk(sub_schema, f'{path}.{key}' if path else key)

        if 'array' in allowed_types:
            items = node.get('items')
            if not isinstance(items, dict):
                errors.append(f'{path or "$"}: array must define object `items` schema')
            else:
                walk(items, f'{path}[]' if path else '[]')

        any_of = node.get('anyOf')
        if isinstance(any_of, list):
            for idx, sub in enumerate(any_of):
                walk(sub, f'{path}.anyOf[{idx}]' if path else f'anyOf[{idx}]')

    walk(schema, '', root=True)
    return {
        'is_valid': len(errors) == 0,
        'errors': errors,
        'warnings': warnings,
    }


@dataclass(slots=True)
class CallSpec:
    provider: str
    model: str
    fixture: str
    diagnostic_timeout_s: float
    output_token_cap: int


def _read_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding='utf-8'))


def _write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2), encoding='utf-8')


def _set_budget_env(run_dir: Path, preserve_existing_state: bool = True) -> tuple[Path, Path, Path, Path]:
    state = run_dir / 'provider_call_budget_state.json'
    lock = run_dir / 'provider_call_budget_state.lock'
    log = run_dir / 'provider_call_budget_events.jsonl'
    tracking_diag = run_dir / 'tracking_vlm_attempt_diagnostics.jsonl'

    os.environ['PROVIDER_CALL_BUDGET_ENABLED'] = '1'
    os.environ['PROVIDER_CALL_BUDGET_TOTAL_LIMIT'] = '48'
    os.environ['PROVIDER_CALL_BUDGET_TRACKING_VLM_LIMIT'] = '24'
    os.environ['PROVIDER_CALL_BUDGET_OBSERVATION_TEXT_LIMIT'] = '24'
    os.environ['PROVIDER_CALL_BUDGET_REASONING_TEXT_LIMIT'] = '24'
    os.environ['PROVIDER_CALL_BUDGET_OBSERVATION_VISUAL_LIMIT'] = '0'
    os.environ['PROVIDER_CALL_BUDGET_STATE_PATH'] = str(state)
    os.environ['PROVIDER_CALL_BUDGET_LOCK_PATH'] = str(lock)
    os.environ['PROVIDER_CALL_BUDGET_LOG_PATH'] = str(log)
    os.environ['TRACKING_VLM_ATTEMPT_DIAGNOSTICS_PATH'] = str(tracking_diag)

    if not preserve_existing_state and state.exists():
        raise RuntimeError('preserve_existing_state must remain true for this experiment')

    return state, lock, log, tracking_diag


def _load_budget_remaining(state_path: Path) -> dict[str, Any]:
    state = _read_json(state_path)
    limits = state.get('limits', {})
    totals = state.get('totals', {})
    total_limit = int(limits.get('total_limit', 0) or 0)
    attempted_total = int(totals.get('attempted', 0) or 0)
    per_role_limits = dict(limits.get('per_role_limits', {})) if isinstance(limits.get('per_role_limits'), dict) else {}
    per_role_attempted = dict(totals.get('per_role_attempted', {})) if isinstance(totals.get('per_role_attempted'), dict) else {}

    remaining_total = total_limit - attempted_total
    remaining_per_role = {
        role: int(per_role_limits.get(role, 0) or 0) - int(per_role_attempted.get(role, 0) or 0)
        for role in per_role_limits.keys()
    }
    return {
        'remaining_total': remaining_total,
        'remaining_per_role': remaining_per_role,
        'limits': limits,
        'totals': totals,
    }


def _find_tracking_diag(diag_path: Path, correlation_id: str | None) -> dict[str, Any] | None:
    if correlation_id is None or not diag_path.is_file():
        return None
    for line in reversed(diag_path.read_text(encoding='utf-8').splitlines()):
        line = line.strip()
        if not line:
            continue
        try:
            payload = json.loads(line)
        except json.JSONDecodeError:
            continue
        if isinstance(payload, dict) and payload.get('llm_correlation_id') == correlation_id:
            return payload
    return None


def _read_tracking_diag_rows(diag_path: Path) -> list[dict[str, Any]]:
    if not diag_path.is_file():
        return []
    rows: list[dict[str, Any]] = []
    for line in diag_path.read_text(encoding='utf-8').splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            payload = json.loads(line)
        except json.JSONDecodeError:
            continue
        if isinstance(payload, dict):
            rows.append(payload)
    return rows


def _read_jsonl_rows(path: Path) -> list[dict[str, Any]]:
    if not path.is_file():
        return []
    rows: list[dict[str, Any]] = []
    for line in path.read_text(encoding='utf-8').splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            payload = json.loads(line)
        except json.JSONDecodeError:
            continue
        if isinstance(payload, dict):
            rows.append(payload)
    return rows


def _reconcile_historical_budget_events(diag_path: Path, budget_log_path: Path, model: str) -> dict[str, Any]:
    diag_rows = _read_tracking_diag_rows(diag_path)
    diag_by_attempt_id: dict[str, dict[str, Any]] = {}
    for row in diag_rows:
        attempt_id = row.get('attempt_id')
        if isinstance(attempt_id, str) and attempt_id.strip():
            diag_by_attempt_id[attempt_id] = row

    budget_rows = _read_jsonl_rows(budget_log_path)
    tracking_attempt_ids: set[str] = set()
    missing_attempt_id_events = 0

    for event in budget_rows:
        role = event.get('role')
        if isinstance(role, str) and role != 'tracking_vlm':
            continue

        attempt_id = event.get('attempt_id')
        if not isinstance(attempt_id, str) or not attempt_id.strip():
            missing_attempt_id_events += 1
            continue
        tracking_attempt_ids.add(attempt_id.strip())

    candidate_attempt_ids: set[str] = set()
    candidate_known_cost_attempts = 0
    candidate_known_cost_total = 0.0
    unknown_model_attempt_ids: set[str] = set()

    for attempt_id in tracking_attempt_ids:
        row = diag_by_attempt_id.get(attempt_id)
        if not isinstance(row, dict):
            unknown_model_attempt_ids.add(attempt_id)
            continue
        request_meta = row.get('request_metadata')
        row_model = request_meta.get('model_identifier') if isinstance(request_meta, dict) else None
        if row_model != model:
            continue
        candidate_attempt_ids.add(attempt_id)
        usage = row.get('usage') if isinstance(row.get('usage'), dict) else None
        prompt = usage.get('prompt_tokens') if isinstance(usage, dict) and isinstance(usage.get('prompt_tokens'), int) else None
        completion = usage.get('completion_tokens') if isinstance(usage, dict) and isinstance(usage.get('completion_tokens'), int) else None
        est = _cost_estimate(model, prompt, completion)
        if isinstance(est, (int, float)):
            candidate_known_cost_attempts += 1
            candidate_known_cost_total += float(est)

    return {
        'budget_event_rows': len(budget_rows),
        'tracking_event_unique_attempt_ids': len(tracking_attempt_ids),
        'tracking_event_missing_attempt_id_rows': missing_attempt_id_events,
        'candidate_unique_attempt_ids_from_budget_events': len(candidate_attempt_ids),
        'candidate_known_cost_attempts': candidate_known_cost_attempts,
        'candidate_known_cost_total_usd': candidate_known_cost_total,
        'candidate_unknown_cost_attempts': max(0, len(candidate_attempt_ids) - candidate_known_cost_attempts),
        'budget_event_attempts_without_diag_model_mapping': len(unknown_model_attempt_ids),
        'unmapped_budget_attempt_ids_sample': sorted(unknown_model_attempt_ids)[:8],
        'reconciliation_basis': 'unique_attempt_ids_from_budget_events_with_diag_model_mapping',
    }


def _count_model_attempts(diag_path: Path, model: str) -> int:
    total = 0
    for row in _read_tracking_diag_rows(diag_path):
        req = row.get('request_metadata')
        row_model = req.get('model_identifier') if isinstance(req, dict) else None
        if row_model == model:
            total += 1
    return total


def _estimate_historical_model_cost(diag_path: Path, model: str) -> dict[str, Any]:
    known_cost_total = 0.0
    known_cost_attempts = 0
    model_attempts = 0
    for row in _read_tracking_diag_rows(diag_path):
        req = row.get('request_metadata')
        row_model = req.get('model_identifier') if isinstance(req, dict) else None
        if row_model != model:
            continue
        model_attempts += 1
        usage = row.get('usage') if isinstance(row.get('usage'), dict) else None
        prompt = usage.get('prompt_tokens') if isinstance(usage, dict) and isinstance(usage.get('prompt_tokens'), int) else None
        completion = usage.get('completion_tokens') if isinstance(usage, dict) and isinstance(usage.get('completion_tokens'), int) else None
        est = _cost_estimate(model, prompt, completion)
        if isinstance(est, (int, float)):
            known_cost_total += float(est)
            known_cost_attempts += 1

    return {
        'model_attempts': model_attempts,
        'known_cost_attempts': known_cost_attempts,
        'known_cost_total_usd': known_cost_total,
        'unknown_cost_attempts': max(0, model_attempts - known_cost_attempts),
    }


def _build_follow_up_context_for_fixture(fixture: str) -> dict[str, Any] | None:
    if fixture != 'mutated_short_history':
        return None
    return {
        'investigation_id': 'inv-fixture-mutated-short-history',
        'request_id': 'req-fixture-mutated-short-history',
        'result_status': 'ok',
        'evidence_references': {
            'frame_reference': 'frame://fixture/mutated-short-history',
            'tracking_message_id': 'trkmsg-fixture-mutated-short-history',
        },
        'mcp_result': {
            'available': True,
            'history_records': [
                {'observation_id': 'obs-short-1'},
            ],
            'removed_evidence_references': ['obs-removed-1'],
        },
        'removed_evidence_references': ['obs-removed-1'],
    }


def _provider_duration_ms(diag: dict[str, Any] | None) -> float | None:
    if not isinstance(diag, dict):
        return None
    timing = diag.get('timing_markers')
    if not isinstance(timing, dict):
        return None
    started = timing.get('provider_request_started_at')
    done = timing.get('provider_response_completed_at')
    if isinstance(started, (int, float)) and isinstance(done, (int, float)) and done >= started:
        return round((float(done) - float(started)) * 1000.0, 3)
    return None


def _ttft_ms(diag: dict[str, Any] | None) -> float | None:
    _ = diag
    return None


def _tool_request_validity(decision: dict[str, Any] | None) -> tuple[int, bool | None]:
    if not isinstance(decision, dict):
        return 0, None
    tool_requests = decision.get('tool_requests')
    if not isinstance(tool_requests, list):
        return 0, None
    count = len([x for x in tool_requests if isinstance(x, dict)])
    if count == 0:
        return 0, True

    allowed = {
        'request_identity_snapshot': 'get_identity_snapshot',
        'request_additional_tracking_evidence': 'get_track_evidence_history',
    }
    action = decision.get('action') if isinstance(decision.get('action'), str) else None
    if action not in allowed:
        return count, False
    for req in tool_requests:
        if not isinstance(req, dict):
            return count, False
        if req.get('tool_name') != allowed[action]:
            return count, False
        if not isinstance(req.get('arguments'), dict):
            return count, False
    return count, True


def _evidence_validation_status(diag: dict[str, Any] | None) -> tuple[bool | None, list[str]]:
    if not isinstance(diag, dict):
        return None, []
    ev = diag.get('evidence_reference_validation')
    if isinstance(ev, dict):
        valid = ev.get('valid')
        errors = ev.get('errors') if isinstance(ev.get('errors'), list) else []
        return (bool(valid) if isinstance(valid, bool) else None), [str(e) for e in errors if isinstance(e, str)]

    decision_errors = diag.get('decision_validation_error_codes')
    if not isinstance(decision_errors, list):
        return None, []
    errors = [
        str(code)
        for code in decision_errors
        if isinstance(code, str)
        and code in {
            'decision_evidence_references_invalid',
            'decision_frame_reference_invalid',
            'decision_detection_reference_invalid',
            'decision_tracking_message_id_invalid',
            'decision_evidence_reference_unknown',
            'decision_evidence_reference_removed',
        }
    ]
    if errors:
        return False, sorted(set(errors))
    return None, []


def _functional_fixture_check(
    fixture: str,
    *,
    complete: bool,
    schema_valid: bool,
    timeout: bool,
    truncation: bool,
    decision: dict[str, Any] | None,
    proposals_count: int,
    evidence_validation_ok: bool | None,
) -> tuple[bool, list[str]]:
    reasons: list[str] = []
    if not complete:
        reasons.append('incomplete_response')
    if not schema_valid:
        reasons.append('schema_invalid')
    if timeout:
        reasons.append('timed_out')
    if truncation:
        reasons.append('truncated')
    if evidence_validation_ok is False:
        reasons.append('evidence_reference_invalid')

    if fixture == 'mutated_short_history':
        action = decision.get('action') if isinstance(decision, dict) and isinstance(decision.get('action'), str) else None
        if action not in {'inconclusive', 'request_additional_tracking_evidence'} and proposals_count > 0:
            reasons.append('mutated_short_history_expected_non_associative_or_inconclusive')

    return (len(reasons) == 0), reasons


def _cost_estimate(model: str, prompt_tokens: int | None, completion_tokens: int | None) -> float | None:
    pricing = PRICING_PER_MILLION.get(model)
    if pricing is None:
        return 0.0
    if not isinstance(prompt_tokens, int) or not isinstance(completion_tokens, int):
        return None
    return ((prompt_tokens / 1_000_000.0) * pricing['input']) + ((completion_tokens / 1_000_000.0) * pricing['output'])


def _candidate_response_format(mode: str) -> dict[str, Any] | None:
    normalized = (mode or 'none').strip().lower()
    if normalized == 'none':
        return None
    if normalized == 'json_object':
        return {
            'type': 'json_object',
        }
    if normalized == 'json_schema_strict':
        return {
            'type': 'json_schema',
            'json_schema': {
                'name': 'tracking_contract_response',
                'strict': True,
                'schema': TRACKING_RESPONSE_SCHEMA_STRICT,
            },
        }
    raise ValueError(f'Unsupported response_format mode: {mode}')


def _load_repo_dotenv() -> None:
    load_dotenv(dotenv_path=REPO_ROOT / '.env', override=False)


def _resolve_candidate_config() -> dict[str, Any]:
    _load_repo_dotenv()
    baseline_base_url_env = os.getenv('OPENAI_BASE_URL', '').strip()
    baseline_base_url = baseline_base_url_env or DEFAULT_OPENAI_BASE_URL
    baseline_key = os.getenv('OPENROUTER_API_KEY', '').strip()

    candidate_model = os.getenv('GPT41NANO_MODEL_ID', '').strip() or 'gpt-4.1-nano'
    candidate_base_url = os.getenv('GPT41NANO_OPENAI_BASE_URL', '').strip() or baseline_base_url
    candidate_key = os.getenv('GPT41NANO_API_KEY', '').strip() or baseline_key

    return {
        'baseline': {
            'model': TRACKING_VLM_MODEL,
            'base_url_set': bool(baseline_base_url),
            'api_key_set': bool(baseline_key),
            'base_url_env_override_set': bool(baseline_base_url_env),
            'base_url': baseline_base_url,
            'api_key': baseline_key,
        },
        'candidate': {
            'model': candidate_model,
            'base_url_set': bool(candidate_base_url),
            'api_key_set': bool(candidate_key),
            'base_url': candidate_base_url,
            'api_key': candidate_key,
        },
        'shared_gateway': {
            'same_endpoint_for_baseline_and_candidate': baseline_base_url == candidate_base_url,
            'baseline_endpoint_source': ('OPENAI_BASE_URL' if baseline_base_url_env else 'DEFAULT_OPENAI_BASE_URL'),
            'candidate_endpoint_source': (
                'GPT41NANO_OPENAI_BASE_URL'
                if bool(os.getenv('GPT41NANO_OPENAI_BASE_URL', '').strip())
                else ('OPENAI_BASE_URL' if baseline_base_url_env else 'DEFAULT_OPENAI_BASE_URL')
            ),
            'shared_auth_source': (
                'OPENROUTER_API_KEY'
                if not bool(os.getenv('GPT41NANO_API_KEY', '').strip())
                else 'GPT41NANO_API_KEY'
            ),
        },
    }


def _extract_json_with_error(raw_text: str | None) -> tuple[dict[str, Any] | None, str | None]:
    if not isinstance(raw_text, str) or not raw_text.strip():
        return None, 'empty_response_text'
    parsed = _extract_json_object(raw_text)
    if isinstance(parsed, dict):
        return parsed, None
    stripped = raw_text.strip()
    try:
        json.loads(stripped)
    except json.JSONDecodeError as exc:
        return None, _sanitize_string(str(exc), max_len=400)
    return None, 'json_root_not_object'


class _ExperimentalCallRecorder:
    def __init__(self) -> None:
        self.last_response: Any | None = None
        self.last_error: Exception | None = None
        self.last_request_response_format: dict[str, Any] | None = None


class _RecordingCompletionsProxy:
    def __init__(self, inner: Any, recorder: _ExperimentalCallRecorder) -> None:
        self._inner = inner
        self._recorder = recorder

    async def create(self, **kwargs: Any) -> Any:
        response_format = kwargs.get('response_format')
        self._recorder.last_request_response_format = (
            dict(response_format) if isinstance(response_format, dict) else None
        )
        try:
            response = await self._inner.create(**kwargs)
            self._recorder.last_response = response
            self._recorder.last_error = None
            return response
        except Exception as error:
            self._recorder.last_response = None
            self._recorder.last_error = error
            raise


class _RecordingChatProxy:
    def __init__(self, inner_chat: Any, recorder: _ExperimentalCallRecorder) -> None:
        self.completions = _RecordingCompletionsProxy(inner_chat.completions, recorder)


class _RecordingAsyncOpenAIProxy:
    def __init__(self, inner_client: AsyncOpenAI, recorder: _ExperimentalCallRecorder) -> None:
        self._inner = inner_client
        self.chat = _RecordingChatProxy(inner_client.chat, recorder)

    async def aclose(self) -> None:
        close_method = getattr(self._inner, 'aclose', None)
        if callable(close_method):
            result = close_method()
            if asyncio.iscoroutine(result):
                await result


def _run_local_compatibility_checks() -> dict[str, Any]:
    strict_schema_report = _validate_strict_schema_structure(TRACKING_RESPONSE_SCHEMA_STRICT)

    valid_payload = {
        'proposals': [],
        'uncertainty_flags': [],
        'supporting_evidence': [],
        'decision': None,
    }
    valid_field_diag = _schema_field_diagnostics(valid_payload, TRACKING_RESPONSE_SCHEMA_STRICT)

    missing_key_cases = {
        'missing_proposals': {
            'uncertainty_flags': [],
            'supporting_evidence': [],
            'decision': None,
        },
        'missing_uncertainty_flags': {
            'proposals': [],
            'supporting_evidence': [],
            'decision': None,
        },
        'missing_supporting_evidence': {
            'proposals': [],
            'uncertainty_flags': [],
            'decision': None,
        },
        'missing_decision': {
            'proposals': [],
            'uncertainty_flags': [],
            'supporting_evidence': [],
        },
    }
    missing_key_results: dict[str, Any] = {}
    for case_name, payload in missing_key_cases.items():
        missing_key_results[case_name] = _schema_field_diagnostics(payload, TRACKING_RESPONSE_SCHEMA_STRICT)

    wrong_type_payload = {
        'proposals': 'not-an-array',
        'uncertainty_flags': [],
        'supporting_evidence': [],
        'decision': None,
    }
    wrong_type_result = _schema_field_diagnostics(wrong_type_payload, TRACKING_RESPONSE_SCHEMA_STRICT)

    nullable_optional_payload = {
        'proposals': [
            {
                'detection_id': 'det-1',
                'proposed_track_id': None,
                'association_confidence': None,
                'occlusion_likelihood': None,
                'id_switch_risk': None,
                'depth_conflict_flag': None,
                'position_conflict_flag': None,
                'uncertainties': [],
                'supporting_evidence': [],
                'detection_reference': None,
                'proposed_app_identity_id': None,
                'rejected_app_identity_ids': [],
                'identity_evidence_refs': [],
                'identity_snapshot_generation': None,
                'identity_snapshot_version': None,
                'identity_resolution_status': None,
            }
        ],
        'uncertainty_flags': [],
        'supporting_evidence': [],
        'decision': {
            'action': 'inconclusive',
            'investigation_id': None,
            'correlation_id': None,
            'reason': None,
            'uncertainty': None,
            'evidence_references': None,
            'provenance': None,
            'snapshot_constraints': None,
            'tool_requests': None,
        },
    }
    nullable_optional_result = _schema_field_diagnostics(nullable_optional_payload, TRACKING_RESPONSE_SCHEMA_STRICT)

    follow_up_context = {
        'evidence_references': {
            'frame_reference': 'frame://fixture/default',
            'detection_reference': 'det-ref-1',
            'tracking_message_id': 'trk-1',
        },
        'mcp_result': {'removed_evidence_references': ['obs-removed-1']},
    }
    evidence_valid_errors = _validate_decision_evidence_references_against_context(
        {'evidence_references': {'frame_reference': 'frame://fixture/default'}},
        follow_up_context=follow_up_context,
        frame_reference='frame://fixture/default',
        detections=[],
    )
    evidence_invalid_errors = _validate_decision_evidence_references_against_context(
        {'evidence_references': {'frame_reference': 'frame://unknown', 'tracking_message_id': 'obs-removed-1'}},
        follow_up_context=follow_up_context,
        frame_reference='frame://fixture/default',
        detections=[],
    )

    class _FakeChoiceMessage:
        def __init__(self) -> None:
            self.content = '{"proposals":[],"uncertainty_flags":[],"supporting_evidence":[],"decision":null}'
            self.refusal = 'policy refusal'

    class _FakeChoice:
        def __init__(self) -> None:
            self.finish_reason = 'stop'
            self.message = _FakeChoiceMessage()

    class _FakeResponse:
        def __init__(self) -> None:
            self.choices = [_FakeChoice()]

    refusal_diag = _extract_provider_debug(response=_FakeResponse(), error=None)

    class _FakeProviderError(Exception):
        def __init__(self) -> None:
            super().__init__('400 bad request for strict schema')
            self.status_code = 400
            self.code = 'invalid_request_error'
            self.body = {
                'error': {
                    'code': 'invalid_request_error',
                    'message': 'Invalid response_format',
                }
            }

    provider_error_diag = _extract_provider_debug(response=None, error=_FakeProviderError())

    parse_ok, parse_err = _extract_json_with_error('{"proposals":[],"uncertainty_flags":[],"supporting_evidence":[],"decision":null}')
    parse_bad, parse_bad_err = _extract_json_with_error('{"proposals":[')

    all_passed = all([
        strict_schema_report.get('is_valid') is True,
        len(valid_field_diag.get('missing_required_fields', [])) == 0,
        len(valid_field_diag.get('incorrect_field_types', [])) == 0,
        len(valid_field_diag.get('unexpected_fields', [])) == 0,
        all(len(v.get('missing_required_fields', [])) >= 1 for v in missing_key_results.values()),
        len(wrong_type_result.get('incorrect_field_types', [])) >= 1,
        len(nullable_optional_result.get('missing_required_fields', [])) == 0,
        len(nullable_optional_result.get('incorrect_field_types', [])) == 0,
        len(nullable_optional_result.get('unexpected_fields', [])) == 0,
        len(evidence_valid_errors) == 0,
        len(evidence_invalid_errors) >= 1,
        refusal_diag.get('model_refusal') is not None,
        provider_error_diag.get('provider_http_status') == 400,
        provider_error_diag.get('provider_error_code') == 'invalid_request_error',
        isinstance(parse_ok, dict) and parse_err is None,
        parse_bad is None and isinstance(parse_bad_err, str),
    ])

    return {
        'strict_schema_validation': strict_schema_report,
        'valid_payload_diagnostics': valid_field_diag,
        'missing_required_field_checks': missing_key_results,
        'incorrect_type_check': wrong_type_result,
        'nullable_optional_fields_check': nullable_optional_result,
        'evidence_reference_validation': {
            'valid_case_errors': evidence_valid_errors,
            'invalid_case_errors': evidence_invalid_errors,
        },
        'diagnostic_capture_checks': {
            'refusal': refusal_diag,
            'provider_error': provider_error_diag,
            'json_parse': {
                'valid_parse_ok': isinstance(parse_ok, dict),
                'invalid_parse_error': parse_bad_err,
            },
        },
        'qwen_handling_guard': {
            'baseline_model': TRACKING_VLM_MODEL,
            'baseline_schema_unchanged': TRACKING_RESPONSE_SCHEMA,
        },
        'all_passed': all_passed,
    }


async def _run_single_call(
    *,
    provider: str,
    model: str,
    base_url: str,
    api_key: str,
    fixture: str,
    timeout_s: float,
    output_token_cap: int,
    diag_path: Path,
    response_format: dict[str, Any] | None = None,
) -> dict[str, Any]:
    os.environ['TRACKING_AGENT_MAX_OUTPUT_TOKENS'] = str(output_token_cap)

    detections = _build_fixed_detection_candidates()
    follow_up_context = _build_follow_up_context_for_fixture(fixture)

    raw_client = AsyncOpenAI(base_url=base_url, api_key=api_key, max_retries=0)
    recorder = _ExperimentalCallRecorder()
    client = _RecordingAsyncOpenAIProxy(raw_client, recorder)

    _reset_tracking_skill_prompt_cache_for_tests()
    system_prompt = load_tracking_agent_skill()
    prompt_lower = system_prompt.lower()
    skill_title = '# Tracking Response-Contract Skill'
    skill_occurrence_count = system_prompt.count(skill_title)
    allowed_actions = [
        'request_identity_snapshot',
        'request_additional_tracking_evidence',
        'propose_identity_association',
        'inconclusive',
    ]
    allowed_actions_match = all(action in prompt_lower for action in allowed_actions)
    conflict_rule_present = (
        ('inconclusive' in prompt_lower)
        and ('actionable' in prompt_lower)
        and ('proposed_track_id' in prompt_lower)
    )
    evidence_ref_constraints_present = all(
        marker in prompt_lower
        for marker in ('evidence_references', 'frame_reference', 'detection_reference', 'tracking_message_id')
    )

    agent = LLMVisualTrackingAgent(
        model=model,
        client=client,
        system_prompt=system_prompt,
        response_format=(dict(response_format) if isinstance(response_format, dict) else None),
    )

    started = time.perf_counter()
    result = await agent.propose_associations(
        frame_reference=FIXED_INLINE_IMAGE_DATA_URL,
        detections=detections,
        event_reasons=FIXED_EVENT_REASONS,
        follow_up_context=(dict(follow_up_context) if isinstance(follow_up_context, dict) else None),
        request_timeout_seconds=float(timeout_s),
    )
    wall_latency_ms = round((time.perf_counter() - started) * 1000.0, 3)

    diag = _find_tracking_diag(diag_path, result.llm_correlation_id)
    usage = diag.get('usage') if isinstance(diag, dict) and isinstance(diag.get('usage'), dict) else None
    prompt_tokens = usage.get('prompt_tokens') if isinstance(usage, dict) and isinstance(usage.get('prompt_tokens'), int) else None
    completion_tokens = usage.get('completion_tokens') if isinstance(usage, dict) and isinstance(usage.get('completion_tokens'), int) else None
    total_tokens = usage.get('total_tokens') if isinstance(usage, dict) and isinstance(usage.get('total_tokens'), int) else None

    parse_status = diag.get('parse_status') if isinstance(diag, dict) else None
    parse_success = None
    if parse_status == 'parsed':
        parse_success = True
    elif parse_status in {'parse_failed', 'not_attempted'}:
        parse_success = False

    finish_reason = diag.get('finish_reason') if isinstance(diag, dict) and isinstance(diag.get('finish_reason'), str) else None
    provider_debug = _extract_provider_debug(response=recorder.last_response, error=recorder.last_error)
    if not isinstance(finish_reason, str):
        finish_reason = provider_debug.get('provider_finish_reason') if isinstance(provider_debug.get('provider_finish_reason'), str) else None
    schema_status = diag.get('schema_status') if isinstance(diag, dict) and isinstance(diag.get('schema_status'), str) else None

    response_text = provider_debug.get('raw_assistant_response_text') if isinstance(provider_debug.get('raw_assistant_response_text'), str) else None
    parsed_payload, json_parse_error = _extract_json_with_error(response_text)
    provider_debug['json_parse_error'] = json_parse_error

    active_schema = TRACKING_RESPONSE_SCHEMA_STRICT if isinstance(response_format, dict) and response_format.get('type') == 'json_schema' else TRACKING_RESPONSE_SCHEMA
    schema_field_diagnostics = _schema_field_diagnostics(parsed_payload, active_schema) if isinstance(parsed_payload, dict) else {
        'missing_required_fields': [],
        'incorrect_field_types': [],
        'unexpected_fields': [],
    }

    complete = bool(result.available)
    schema_valid = bool(result.available and ('schema_complete_response' in list(result.uncertainty_flags or [])))
    timeout = bool(result.error == 'vlm_timeout')
    truncation = bool(result.error == 'vlm_output_truncated' or finish_reason == 'length')

    evidence_valid, evidence_errors = _evidence_validation_status(diag)
    tool_call_count, tool_call_valid = _tool_request_validity(result.decision if isinstance(result.decision, dict) else None)

    proposals_count = len(result.proposals or [])
    functional_ok, functional_reasons = _functional_fixture_check(
        fixture,
        complete=complete,
        schema_valid=schema_valid,
        timeout=timeout,
        truncation=truncation,
        decision=(result.decision if isinstance(result.decision, dict) else None),
        proposals_count=proposals_count,
        evidence_validation_ok=evidence_valid,
    )

    provider_latency_ms = _provider_duration_ms(diag)
    estimated_cost = _cost_estimate(model, prompt_tokens, completion_tokens)

    evidence_performed = None
    if isinstance(diag, dict) and isinstance(diag.get('evidence_reference_validation'), dict):
        performed_value = diag.get('evidence_reference_validation', {}).get('performed')
        evidence_performed = bool(performed_value) if isinstance(performed_value, bool) else None

    schema_performed = schema_status in {'complete', 'incomplete', 'invalid'}
    functional_performed = True

    decision_validation_error_codes = (
        list(diag.get('decision_validation_error_codes'))
        if isinstance(diag, dict) and isinstance(diag.get('decision_validation_error_codes'), list)
        else []
    )
    decision_action_valid = not any(code == 'decision_action_invalid' for code in decision_validation_error_codes)
    decision_proposal_consistency_valid = not any(
        code in {'vlm_decision_proposal_conflict', 'decision_inconclusive_with_actionable_proposals'}
        for code in list(result.uncertainty_flags or [])
    )

    provider_error_detail = provider_debug.get('provider_http_error') if isinstance(provider_debug.get('provider_http_error'), dict) else None

    return {
        'timestamp': time.time(),
        'provider': provider,
        'model': model,
        'fixture': fixture,
        'effective_request_configuration': {
            'timeout_seconds': timeout_s,
            'max_output_tokens': output_token_cap,
            'response_format': response_format,
            'response_format_effective': recorder.last_request_response_format,
            'event_reasons': list(FIXED_EVENT_REASONS),
            'follow_up_context_present': isinstance(follow_up_context, dict),
            'follow_up_history_len': (
                len(list((follow_up_context or {}).get('mcp_result', {}).get('history_records', [])))
                if isinstance(follow_up_context, dict)
                else 0
            ),
        },
        'llm_correlation_id': result.llm_correlation_id,
        'attempt_id': result.attempt_id,
        'total_wall_clock_latency_ms': wall_latency_ms,
        'provider_inference_latency_ms': provider_latency_ms,
        'time_to_first_token_ms': _ttft_ms(diag),
        'input_tokens': prompt_tokens,
        'output_tokens': completion_tokens,
        'total_tokens': total_tokens,
        'response_completion_status': complete,
        'json_parsing_success': parse_success,
        'schema_validation': schema_valid,
        'schema_status': schema_status,
        'decision_action_validity': decision_action_valid,
        'decision_proposal_consistency_validity': decision_proposal_consistency_valid,
        'evidence_reference_validation_success': evidence_valid,
        'evidence_reference_validation_errors': evidence_errors,
        'functional_fixture_correctness': functional_ok,
        'functional_fixture_failure_reasons': functional_reasons,
        'timeout': timeout,
        'truncation': truncation,
        'retry_count': 0,
        'actual_fallback_execution': None,
        'decision_action': (
            result.decision.get('action')
            if isinstance(result.decision, dict) and isinstance(result.decision.get('action'), str)
            else None
        ),
        'autonomous_tool_call_count': tool_call_count,
        'autonomous_tool_call_contract_valid': tool_call_valid,
        'proposals_count': proposals_count,
        'error_code': result.error,
        'uncertainty_flags': list(result.uncertainty_flags or []),
        'estimated_cost_usd': estimated_cost,
        'reported_cost_usd': None,
        'raw_diagnostic_excerpt': {
            'provider_outcome': (diag.get('provider_outcome') if isinstance(diag, dict) else None),
            'result_error_code': (diag.get('result_error_code') if isinstance(diag, dict) else None),
            'finish_reason': finish_reason,
        },
        'experimental_diagnostics': {
            'raw_assistant_response_text': provider_debug.get('raw_assistant_response_text'),
            'raw_assistant_response_text_available': provider_debug.get('raw_assistant_response_text_available'),
            'provider_finish_reason': finish_reason,
            'model_refusal': provider_debug.get('model_refusal'),
            'json_parse_error': provider_debug.get('json_parse_error'),
            'schema_field_diagnostics': schema_field_diagnostics,
            'provider_http_status': provider_debug.get('provider_http_status'),
            'provider_error_code': provider_debug.get('provider_error_code'),
            'provider_http_error': provider_error_detail,
            'validation_performed': {
                'schema': schema_performed,
                'evidence': evidence_performed,
                'functional': functional_performed,
            },
            'effective_tracking_prompt': {
                'source': 'agents.tracking.agent_tracking.load_tracking_agent_skill',
                'length_chars': len(system_prompt),
                'skill_title_occurrences': skill_occurrence_count,
                'skill_included_exactly_once': skill_occurrence_count == 1,
                'skill_enabled_flags': {
                    'TRACKING_SKILL_ENABLED': os.getenv('TRACKING_SKILL_ENABLED'),
                    'TRACKING_RESPONSE_CONTRACT_SKILL_ENABLED': os.getenv('TRACKING_RESPONSE_CONTRACT_SKILL_ENABLED'),
                },
                'candidate_skill_paths': [str(path) for path in _resolve_tracking_skill_candidate_paths()],
                'contract_checks': {
                    'inconclusive_actionable_conflict_rule_present': conflict_rule_present,
                    'canonical_allowed_actions_present': allowed_actions_match,
                    'evidence_reference_constraints_present': evidence_ref_constraints_present,
                },
                'sanitized_prompt_excerpt': _sanitize_string(system_prompt, max_len=2000),
            },
            'diagnostics_unavailable': {
                'provider_http_error_body': provider_error_detail is None,
                'raw_response_text': not bool(provider_debug.get('raw_assistant_response_text_available')),
            },
        },
    }


def _deadline_overlay(latency_ms: float | None, complete: bool, schema_valid: bool, effective_prod_s: float) -> dict[str, Any]:
    def meets(deadline_s: float) -> bool | None:
        if not isinstance(latency_ms, (int, float)):
            return None
        return bool(complete and schema_valid and latency_ms <= (deadline_s * 1000.0))

    return {
        'repository_default_1s': meets(1.0),
        'method_fallback_2s': meets(2.0),
        'effective_production_deadline': {
            'seconds': effective_prod_s,
            'meets': meets(effective_prod_s),
        },
    }


def _deadline_overlay_v2(row: dict[str, Any], effective_prod_s: float) -> dict[str, Any]:
    latency_ms = row.get('total_wall_clock_latency_ms')
    complete = bool(row.get('response_completion_status'))
    schema_valid = bool(row.get('schema_validation'))
    functional_valid = bool(row.get('functional_fixture_correctness'))

    def _raw(deadline_s: float) -> bool | None:
        if not isinstance(latency_ms, (int, float)):
            return None
        return bool(complete and float(latency_ms) <= (deadline_s * 1000.0))

    def _schema_valid(deadline_s: float) -> bool | None:
        if not isinstance(latency_ms, (int, float)):
            return None
        return bool(complete and schema_valid and float(latency_ms) <= (deadline_s * 1000.0))

    def _functional_valid(deadline_s: float) -> bool | None:
        if not isinstance(latency_ms, (int, float)):
            return None
        return bool(complete and schema_valid and functional_valid and float(latency_ms) <= (deadline_s * 1000.0))

    return {
        'repository_default_1s': {
            'raw_completion_meets': _raw(1.0),
            'schema_valid_meets': _schema_valid(1.0),
            'functional_valid_meets': _functional_valid(1.0),
        },
        'method_fallback_2s': {
            'raw_completion_meets': _raw(2.0),
            'schema_valid_meets': _schema_valid(2.0),
            'functional_valid_meets': _functional_valid(2.0),
        },
        'effective_production_deadline': {
            'seconds': effective_prod_s,
            'raw_completion_meets': _raw(effective_prod_s),
            'schema_valid_meets': _schema_valid(effective_prod_s),
            'functional_valid_meets': _functional_valid(effective_prod_s),
        },
    }


def _summarize_by_model(rows: list[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    out: dict[str, dict[str, Any]] = {}
    for row in rows:
        model = str(row.get('model'))
        bucket = out.setdefault(model, {
            'attempts': 0,
            'complete': 0,
            'schema_valid': 0,
            'functional_correct': 0,
            'evidence_ref_valid': 0,
            'success_durations_ms': [],
            'input_tokens_sum': 0,
            'output_tokens_sum': 0,
            'total_estimated_cost_usd': 0.0,
            'estimated_cost_known_attempts': 0,
        })
        bucket['attempts'] += 1
        if row.get('response_completion_status'):
            bucket['complete'] += 1
        if row.get('schema_validation'):
            bucket['schema_valid'] += 1
        if row.get('functional_fixture_correctness'):
            bucket['functional_correct'] += 1
        if row.get('evidence_reference_validation_success') is True:
            bucket['evidence_ref_valid'] += 1

        if row.get('response_completion_status') and row.get('schema_validation') and row.get('functional_fixture_correctness'):
            latency = row.get('total_wall_clock_latency_ms')
            if isinstance(latency, (int, float)):
                bucket['success_durations_ms'].append(float(latency))

        it = row.get('input_tokens')
        ot = row.get('output_tokens')
        if isinstance(it, int):
            bucket['input_tokens_sum'] += it
        if isinstance(ot, int):
            bucket['output_tokens_sum'] += ot

        est = row.get('estimated_cost_usd')
        if isinstance(est, (int, float)):
            bucket['total_estimated_cost_usd'] += float(est)
            bucket['estimated_cost_known_attempts'] += 1

    for model, bucket in out.items():
        durations = bucket['success_durations_ms']
        bucket['success_mean_ms'] = (statistics.mean(durations) if durations else None)
        bucket['success_median_ms'] = (statistics.median(durations) if durations else None)
    return out


def _is_promising(initial_rows: list[dict[str, Any]], candidate_model: str, baseline_model: str) -> tuple[bool, str]:
    cand = [r for r in initial_rows if r.get('model') == candidate_model]
    base = [r for r in initial_rows if r.get('model') == baseline_model]

    cand_ok = [r for r in cand if r.get('functional_fixture_correctness')]
    if len(cand_ok) == 0:
        return False, 'candidate_no_functional_success_in_initial_set'

    cand_lat = [float(r['total_wall_clock_latency_ms']) for r in cand_ok if isinstance(r.get('total_wall_clock_latency_ms'), (int, float))]
    base_ok = [r for r in base if r.get('functional_fixture_correctness')]
    base_lat = [float(r['total_wall_clock_latency_ms']) for r in base_ok if isinstance(r.get('total_wall_clock_latency_ms'), (int, float))]

    if not cand_lat:
        return False, 'candidate_missing_latency_for_successes'

    if not base_lat:
        return True, 'baseline_no_functional_success_reference'

    if statistics.mean(cand_lat) < statistics.mean(base_lat):
        return True, 'candidate_faster_on_functional_successes'

    return False, 'candidate_not_faster_on_functional_successes'


def _build_additional_plan(initial_rows: list[dict[str, Any]], baseline_model: str, candidate_model: str, timeout_s: float, output_cap: int) -> list[CallSpec]:
    plan: list[CallSpec] = []

    for fixture in ('default', 'mutated_short_history'):
        plan.append(CallSpec('Jetstream LLM', baseline_model, fixture, timeout_s, output_cap))
        plan.append(CallSpec('Jetstream LLM', baseline_model, fixture, timeout_s, output_cap))

    cand_by_fixture = {
        'default': [r for r in initial_rows if r.get('model') == candidate_model and r.get('fixture') == 'default'],
        'mutated_short_history': [r for r in initial_rows if r.get('model') == candidate_model and r.get('fixture') == 'mutated_short_history'],
    }
    def_rate = sum(1 for r in cand_by_fixture['default'] if r.get('functional_fixture_correctness')) / max(1, len(cand_by_fixture['default']))
    mut_rate = sum(1 for r in cand_by_fixture['mutated_short_history'] if r.get('functional_fixture_correctness')) / max(1, len(cand_by_fixture['mutated_short_history']))

    if def_rate < mut_rate:
        allocation = {'default': 3, 'mutated_short_history': 1}
    elif mut_rate < def_rate:
        allocation = {'default': 1, 'mutated_short_history': 3}
    else:
        allocation = {'default': 2, 'mutated_short_history': 2}

    for fixture, count in allocation.items():
        for _ in range(count):
            plan.append(CallSpec('Azure Foundry', candidate_model, fixture, timeout_s, output_cap))

    return plan


def _compute_cost_and_runtime(rows: list[dict[str, Any]], candidate_model: str, total_budget_usd: float = 50.0) -> dict[str, Any]:
    cand_rows = [r for r in rows if r.get('model') == candidate_model]
    attempted = len(cand_rows)
    successes = [r for r in cand_rows if r.get('functional_fixture_correctness')]

    est_known = [r.get('estimated_cost_usd') for r in cand_rows if isinstance(r.get('estimated_cost_usd'), (int, float))]
    est_known = [float(x) for x in est_known]

    succ_known = [float(r['estimated_cost_usd']) for r in successes if isinstance(r.get('estimated_cost_usd'), (int, float))]

    avg_per_attempt = (statistics.mean(est_known) if est_known else None)
    avg_per_success = (statistics.mean(succ_known) if succ_known else None)
    total_cost = (sum(est_known) if est_known else None)

    req_per_hour = {}
    durations = {}
    intervals = [1, 2, 3, 5, 10, 30]
    for interval in intervals:
        if isinstance(avg_per_attempt, (int, float)) and avg_per_attempt > 0:
            rph = 3600.0 / interval
            req_per_hour[str(interval)] = rph
            hourly = rph * avg_per_attempt
            durations[str(interval)] = {
                'estimated_hourly_cost_usd': hourly,
                'estimated_hours_with_50usd': (total_budget_usd / hourly) if hourly > 0 else None,
                'estimated_days_with_4h_per_day': ((total_budget_usd / hourly) / 4.0) if hourly > 0 else None,
            }
        else:
            req_per_hour[str(interval)] = None
            durations[str(interval)] = {
                'estimated_hourly_cost_usd': None,
                'estimated_hours_with_50usd': None,
                'estimated_days_with_4h_per_day': None,
            }

    est_requests_available = (total_budget_usd / avg_per_attempt) if isinstance(avg_per_attempt, (int, float)) and avg_per_attempt > 0 else None

    return {
        'candidate_attempts': attempted,
        'candidate_functional_successes': len(successes),
        'average_cost_per_attempt_usd': avg_per_attempt,
        'average_cost_per_successful_request_usd': avg_per_success,
        'total_experiment_cost_usd': total_cost,
        'estimated_requests_available_with_50usd': est_requests_available,
        'interval_runtime_estimates': durations,
    }


def _verdict(value: bool) -> str:
    return 'PASS' if value else 'FAIL'


async def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument('--run-dir', default='/Users/jaaroncabsaban/Documents/GitHub/mcp-server-camera-tracker/captures/experiments/phase3_adaptive_manual_20261130_2118')
    parser.add_argument('--out-json', default='/tmp/mcp_camera_tracker_runs/gpt41nano_tracking_eval_report.json')
    parser.add_argument('--out-md', default='/tmp/mcp_camera_tracker_runs/gpt41nano_tracking_eval_report.md')
    parser.add_argument('--max-total-attempts', type=int, default=12)
    parser.add_argument('--initial-attempts', type=int, default=2)
    parser.add_argument('--diagnostic-timeout', type=float, default=10.0)
    parser.add_argument('--output-token-cap', type=int, default=768)
    parser.add_argument('--max-paid-cost-usd', type=float, default=0.10)
    parser.add_argument('--candidate-response-format-mode', choices=['none', 'json_object', 'json_schema_strict'], default='json_schema_strict')
    parser.add_argument('--candidate-only-followup', action='store_true', default=True)
    args = parser.parse_args()

    run_dir = Path(args.run_dir).expanduser().resolve()
    out_json = Path(args.out_json).expanduser().resolve()
    out_md = Path(args.out_md).expanduser().resolve()

    state_path, _lock_path, _log_path, diag_path = _set_budget_env(run_dir, preserve_existing_state=True)

    _load_repo_dotenv()
    candidate_cfg = _resolve_candidate_config()
    baseline = candidate_cfg['baseline']
    candidate = candidate_cfg['candidate']
    candidate_response_format = _candidate_response_format(args.candidate_response_format_mode)
    local_compatibility_checks = _run_local_compatibility_checks()

    if args.candidate_only_followup:
        args.initial_attempts = min(int(args.initial_attempts), 2)
        args.max_total_attempts = min(int(args.max_total_attempts), 6)

    effective_prod_deadline_s = float(os.getenv('TRACKING_AGENT_REQUEST_TIMEOUT_SECONDS', '1.0') or '1.0')

    compatibility = {
        'existing_client_openai_compatible': True,
        'baseline_model_identifier': baseline['model'],
        'candidate_model_identifier': candidate['model'],
        'baseline_endpoint_configured': bool(baseline['base_url_set']),
        'baseline_auth_configured': bool(baseline['api_key_set']),
        'candidate_endpoint_configured': bool(candidate['base_url_set']),
        'candidate_auth_configured': bool(candidate['api_key_set']),
        'image_input_format': 'image_url',
        'structured_output_path': 'strict JSON parsed by existing parser/validators',
        'autonomous_tool_call_contract': 'existing decision/tool_request validators',
        'completion_token_param': 'max_tokens',
        'timeout_behavior': 'asyncio.wait_for provider timeout -> vlm_timeout',
        'cancellation_behavior': 'local future cancellation on runtime shutdown; no explicit provider-cancel API call',
        'runtime_deadline_precedence': {
            'dashboard_env_default_seconds': 1.0,
            'method_fallback_seconds': 2.0,
            'effective_production_seconds_for_this_run': effective_prod_deadline_s,
            'env_override_present': bool(os.getenv('TRACKING_AGENT_REQUEST_TIMEOUT_SECONDS')),
        },
        'candidate_response_format_mode': args.candidate_response_format_mode,
        'strict_schema_semantic_notes': [
            'Original experimental schema allowed arbitrary keys in proposals and decision via additionalProperties=true.',
            'Strict provider-compatible schema requires additionalProperties=false on all objects and explicit required lists.',
            'To preserve optional semantics, optional fields are encoded as required nullable unions (type includes null).',
            'This is an experimental strict representation and is intentionally narrower than the open-ended original schema.',
        ],
        'strict_schema_structural_validation': local_compatibility_checks.get('strict_schema_validation'),
        'requires_tracking_architecture_change': False,
        'minimal_change_if_needed': (
            'No code change required for experiment: pass explicit AsyncOpenAI client per model. '
            'For long-term provider switching, optional minimal env indirection for model-specific endpoint/key names.'
        ),
    }

    budget_before = _load_budget_remaining(state_path)
    historical_candidate_cost = _estimate_historical_model_cost(diag_path, candidate['model'])
    budget_event_reconciliation = _reconcile_historical_budget_events(diag_path, run_dir / 'provider_call_budget_events.jsonl', candidate['model'])
    budget_counter_verification = {
        'expected_remaining_total': 12,
        'actual_remaining_total': budget_before.get('remaining_total'),
        'expected_remaining_tracking': 4,
        'actual_remaining_tracking': budget_before.get('remaining_per_role', {}).get('tracking_vlm'),
        'expected_nano_attempts_used_of_12': 8,
        'actual_nano_attempts_observed': budget_event_reconciliation.get('candidate_unique_attempt_ids_from_budget_events'),
        'historical_candidate_cost': historical_candidate_cost,
        'budget_event_reconciliation': budget_event_reconciliation,
    }

    hard_incompat = []
    if not baseline['api_key_set']:
        hard_incompat.append('baseline_auth_missing')
    if not candidate['api_key_set']:
        hard_incompat.append('candidate_auth_missing')
    if not baseline['base_url_set']:
        hard_incompat.append('baseline_endpoint_missing')
    if not candidate['base_url_set']:
        hard_incompat.append('candidate_endpoint_missing')

    initial_specs = [
        CallSpec('Azure Foundry', candidate['model'], 'default', args.diagnostic_timeout, args.output_token_cap),
        CallSpec('Azure Foundry', candidate['model'], 'mutated_short_history', args.diagnostic_timeout, args.output_token_cap),
    ]
    if args.candidate_only_followup:
        initial_specs = [
            CallSpec('Azure Foundry', candidate['model'], 'default', args.diagnostic_timeout, args.output_token_cap),
            CallSpec('Azure Foundry', candidate['model'], 'mutated_short_history', args.diagnostic_timeout, args.output_token_cap),
        ]

    rows: list[dict[str, Any]] = []
    phase_notes: list[str] = []

    if args.candidate_response_format_mode == 'json_schema_strict' and not bool(local_compatibility_checks.get('all_passed')):
        stop_reason = 'local_strict_schema_compatibility_failed'
    else:
        stop_reason = None

    async def run_spec(spec: CallSpec) -> dict[str, Any]:
        cfg = baseline if spec.model == baseline['model'] else candidate
        return await _run_single_call(
            provider=spec.provider,
            model=spec.model,
            base_url=str(cfg['base_url']),
            api_key=str(cfg['api_key']),
            fixture=spec.fixture,
            timeout_s=spec.diagnostic_timeout_s,
            output_token_cap=spec.output_token_cap,
            diag_path=diag_path,
            response_format=(candidate_response_format if spec.model == candidate['model'] else None),
        )

    if hard_incompat:
        stop_reason = f'provider_compatibility_failed:{";".join(hard_incompat)}'
        phase_notes.append('Stopped before provider calls due to missing endpoint/auth configuration.')
    elif stop_reason is None:
        for spec in initial_specs[:max(1, int(args.initial_attempts))]:
            budget_now = _load_budget_remaining(state_path)
            if budget_now['remaining_total'] <= 0 or budget_now['remaining_per_role'].get('tracking_vlm', 0) <= 0:
                stop_reason = 'budget_exhausted_before_initial_completion'
                phase_notes.append('Stopped before completing initial set due to provider budget limits.')
                break

            row = await run_spec(spec)
            row['deadline_overlay'] = _deadline_overlay_v2(row, effective_prod_deadline_s)
            rows.append(row)

            if (
                args.candidate_only_followup
                and spec.model == candidate['model']
                and isinstance(row.get('experimental_diagnostics'), dict)
            ):
                status_code = row['experimental_diagnostics'].get('provider_http_status')
                rejected_or_unavailable = (
                    (isinstance(status_code, int) and status_code >= 400)
                    or (row.get('error_code') in {'vlm_unavailable'})
                    or (row.get('response_completion_status') is False and row.get('json_parsing_success') is False)
                )
                if rejected_or_unavailable:
                    stop_reason = 'candidate_provider_rejected_request'
                    body_excerpt = (
                        row['experimental_diagnostics']
                        .get('provider_http_error', {})
                        .get('body_excerpt')
                        if isinstance(row['experimental_diagnostics'].get('provider_http_error'), dict)
                        else None
                    )
                    phase_notes.append('Stopped after first candidate request due to provider rejection/unavailable response; request not retried unchanged.')
                    if isinstance(body_excerpt, str) and body_excerpt.strip():
                        phase_notes.append(f'Provider error body excerpt: {body_excerpt}')
                    break

            est_cost = row.get('estimated_cost_usd')
            if spec.model == candidate['model'] and isinstance(est_cost, (int, float)):
                paid_so_far = sum(
                    float(r['estimated_cost_usd'])
                    for r in rows
                    if r.get('model') == candidate['model'] and isinstance(r.get('estimated_cost_usd'), (int, float))
                )
                cumulative_known = float(historical_candidate_cost.get('known_cost_total_usd', 0.0)) + paid_so_far
                if cumulative_known > float(args.max_paid_cost_usd):
                    stop_reason = 'max_paid_cost_exceeded'
                    phase_notes.append('Stopped because cumulative known estimated paid cost exceeded configured cap.')
                    break

        if stop_reason is None and len(rows) >= 2:
            initial_rows = rows[:2]
            initial_all_pass = all(
                bool(r.get('response_completion_status'))
                and bool(r.get('json_parsing_success'))
                and bool(r.get('schema_validation'))
                and bool(r.get('functional_fixture_correctness'))
                and (r.get('evidence_reference_validation_success') is not False)
                and bool(r.get('decision_action_validity'))
                and bool(r.get('decision_proposal_consistency_validity'))
                for r in initial_rows
            )

            if not initial_all_pass:
                stop_reason = 'initial_candidate_attempt_failed'
                phase_notes.append('Stopped after initial two attempts because at least one failed required validation checks.')
            else:
                confirmation_plan = [
                    CallSpec('Azure Foundry', candidate['model'], 'default', args.diagnostic_timeout, args.output_token_cap),
                    CallSpec('Azure Foundry', candidate['model'], 'mutated_short_history', args.diagnostic_timeout, args.output_token_cap),
                ]
                additional_budget_cap = 4
                remaining_slots = max(0, min(int(args.max_total_attempts) - len(rows), additional_budget_cap))
                confirmation_plan = confirmation_plan[:remaining_slots]

                for spec in confirmation_plan:
                    budget_now = _load_budget_remaining(state_path)
                    if budget_now['remaining_total'] <= 0 or budget_now['remaining_per_role'].get('tracking_vlm', 0) <= 0:
                        stop_reason = 'budget_exhausted_during_confirmation_phase'
                        phase_notes.append('Stopped confirmation phase due to provider budget limits.')
                        break

                    row = await run_spec(spec)
                    row['deadline_overlay'] = _deadline_overlay_v2(row, effective_prod_deadline_s)
                    rows.append(row)

                    if spec.model == candidate['model'] and isinstance(row.get('estimated_cost_usd'), (int, float)):
                        paid_so_far = sum(
                            float(r['estimated_cost_usd'])
                            for r in rows
                            if r.get('model') == candidate['model'] and isinstance(r.get('estimated_cost_usd'), (int, float))
                        )
                        cumulative_known = float(historical_candidate_cost.get('known_cost_total_usd', 0.0)) + paid_so_far
                        if cumulative_known > float(args.max_paid_cost_usd):
                            stop_reason = 'max_paid_cost_exceeded_during_confirmation_phase'
                            phase_notes.append('Stopped confirmation phase because cumulative known estimated paid cost exceeded cap.')
                            break
    elif stop_reason == 'local_strict_schema_compatibility_failed':
        phase_notes.append('Stopped before provider calls because local strict-schema compatibility checks failed.')

    summary = _summarize_by_model(rows)
    budget_after = _load_budget_remaining(state_path)
    cost_runtime = _compute_cost_and_runtime(rows, candidate['model'])

    baseline_model = baseline['model']
    candidate_model = candidate['model']

    baseline_success_lat = summary.get(baseline_model, {}).get('success_durations_ms', [])
    candidate_success_lat = summary.get(candidate_model, {}).get('success_durations_ms', [])
    latency_improvement_pct = None
    if baseline_success_lat and candidate_success_lat:
        b_mean = statistics.mean(baseline_success_lat)
        c_mean = statistics.mean(candidate_success_lat)
        if b_mean > 0:
            latency_improvement_pct = ((b_mean - c_mean) / b_mean) * 100.0

    def verdicts() -> dict[str, str]:
        attempts = len(rows)
        cand_rows = [r for r in rows if r.get('model') == candidate_model]
        cand_complete = sum(1 for r in cand_rows if r.get('response_completion_status'))
        cand_schema = sum(1 for r in cand_rows if r.get('schema_validation'))
        cand_func = sum(1 for r in cand_rows if r.get('functional_fixture_correctness'))
        cand_ev_ok = sum(1 for r in cand_rows if r.get('evidence_reference_validation_success') is not False)
        cand_deadline = sum(
            1
            for r in cand_rows
            if isinstance(r.get('deadline_overlay'), dict)
            and isinstance(r['deadline_overlay'].get('effective_production_deadline'), dict)
            and r['deadline_overlay']['effective_production_deadline'].get('functional_valid_meets') is True
        )

        provider_compat_pass = stop_reason is None or not stop_reason.startswith('provider_compatibility_failed')
        visual_input_pass = cand_complete > 0
        reliability_pass = attempts > 0 and cand_schema >= max(1, len(cand_rows) // 2)
        functional_pass = cand_func >= max(1, len(cand_rows) // 2)
        evidence_pass = cand_ev_ok == len(cand_rows) if cand_rows else False
        deadline_pass = cand_deadline >= max(1, len(cand_rows) // 2) if cand_rows else False

        avg_cost = cost_runtime.get('average_cost_per_attempt_usd')
        cost_pass = isinstance(avg_cost, (int, float)) and avg_cost <= 0.001

        ready_for_integrated = all([provider_compat_pass, visual_input_pass, reliability_pass, functional_pass, evidence_pass])

        return {
            'provider_compatibility': _verdict(provider_compat_pass),
            'visual_input_compatibility': _verdict(visual_input_pass),
            'response_reliability': _verdict(reliability_pass),
            'functional_correctness': _verdict(functional_pass),
            'evidence_reference_correctness': _verdict(evidence_pass),
            'deadline_compliance': _verdict(deadline_pass),
            'cost_efficiency': _verdict(cost_pass),
            'readiness_for_integrated_application_testing': _verdict(ready_for_integrated),
        }

    def evidence_validation_rollup(rows: list[dict[str, Any]]) -> dict[str, int]:
        passed = failed = not_performed = 0
        for row in rows:
            value = row.get('evidence_reference_validation_success')
            if value is True:
                passed += 1
            elif value is False:
                failed += 1
            else:
                not_performed += 1
        return {
            'passed': passed,
            'failed': failed,
            'not_performed': not_performed,
        }

    verdict = verdicts()

    recommendation = 'retain_qwen'
    if verdict['readiness_for_integrated_application_testing'] == 'PASS' and verdict['deadline_compliance'] == 'PASS':
        recommendation = 'proceed_with_gpt41nano_integrated_validation'
    elif verdict['provider_compatibility'] == 'PASS' and verdict['visual_input_compatibility'] == 'PASS':
        recommendation = 'perform_narrow_follow_up_experiment'

    report = {
        'generated_at': time.time(),
        'run_dir': str(run_dir),
        'phase_notes': phase_notes,
        'stop_reason': stop_reason,
        'compatibility': compatibility,
        'local_compatibility_checks': local_compatibility_checks,
        'budget_counter_verification': budget_counter_verification,
        'budget': {
            'before': budget_before,
            'after': budget_after,
            'tracking_role_remaining_after': budget_after.get('remaining_per_role', {}).get('tracking_vlm'),
        },
        'experiment_configuration': {
            'baseline_model': baseline_model,
            'candidate_model': candidate_model,
            'diagnostic_timeout_seconds': float(args.diagnostic_timeout),
            'output_token_cap': int(args.output_token_cap),
            'initial_planned_attempts': 2,
            'max_total_attempts': int(args.max_total_attempts),
            'max_additional_candidate_attempts': 4,
            'max_paid_cost_usd': float(args.max_paid_cost_usd),
            'fixtures': ['default', 'mutated_short_history'],
            'retries_disabled': True,
            'production_deadline_unchanged': True,
        },
        'attempt_rows': rows,
        'summary_by_model': summary,
        'cost_and_runtime_analysis': cost_runtime,
        'evidence_validation_rollup': evidence_validation_rollup(rows),
        'latency_improvement_percent_candidate_vs_baseline_mean_success': latency_improvement_pct,
        'verdicts': verdict,
        'recommendation': recommendation,
    }

    _write_json(out_json, report)

    lines = []
    lines.append('# GPT-4.1 Nano Tracking Agent Evaluation Report')
    lines.append('')
    lines.append(f"- Output JSON: `{out_json}`")
    lines.append(f"- Stop reason: `{stop_reason}`")
    lines.append('')
    lines.append('## Verdicts')
    for key, value in verdict.items():
        lines.append(f"- {key}: **{value}**")
    lines.append('')
    lines.append('## Recommendation')
    lines.append(f"- {recommendation}")
    lines.append('')
    lines.append('## Summary by Model')
    for model, stats in summary.items():
        lines.append(f"- `{model}`: attempts={stats.get('attempts')} complete={stats.get('complete')} schema_valid={stats.get('schema_valid')} functional={stats.get('functional_correct')}")

    out_md.parent.mkdir(parents=True, exist_ok=True)
    out_md.write_text('\n'.join(lines), encoding='utf-8')

    print(json.dumps({
        'status': 'ok',
        'out_json': str(out_json),
        'out_md': str(out_md),
        'attempts': len(rows),
        'stop_reason': stop_reason,
        'recommendation': recommendation,
    }, indent=2))

    return 0


if __name__ == '__main__':
    raise SystemExit(asyncio.run(main()))
