from __future__ import annotations

import json
import os
import threading
import time
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import fcntl
from camera_tracker.core.config import resolve_captures_dir, resolve_project_root

ROLE_TRACKING_VLM = "tracking_vlm"
ROLE_OBSERVATION_TEXT = "observation_text"
ROLE_REASONING_TEXT = "reasoning_text"
ROLE_OBSERVATION_VISUAL = "observation_visual"

_ROLE_TO_ENV_LIMIT = {
    ROLE_TRACKING_VLM: "PROVIDER_CALL_BUDGET_TRACKING_VLM_LIMIT",
    ROLE_OBSERVATION_TEXT: "PROVIDER_CALL_BUDGET_OBSERVATION_TEXT_LIMIT",
    ROLE_REASONING_TEXT: "PROVIDER_CALL_BUDGET_REASONING_TEXT_LIMIT",
    ROLE_OBSERVATION_VISUAL: "PROVIDER_CALL_BUDGET_OBSERVATION_VISUAL_LIMIT",
}

_ROLE_TO_ENV_USD_LIMIT = {
    ROLE_TRACKING_VLM: "PROVIDER_CALL_BUDGET_TRACKING_VLM_USD_LIMIT",
    ROLE_OBSERVATION_TEXT: "PROVIDER_CALL_BUDGET_OBSERVATION_TEXT_USD_LIMIT",
    ROLE_REASONING_TEXT: "PROVIDER_CALL_BUDGET_REASONING_TEXT_USD_LIMIT",
    ROLE_OBSERVATION_VISUAL: "PROVIDER_CALL_BUDGET_OBSERVATION_VISUAL_USD_LIMIT",
}

_ROLE_TO_ENV_ESTIMATED_CALL_USD = {
    ROLE_TRACKING_VLM: "PROVIDER_CALL_BUDGET_TRACKING_VLM_ESTIMATED_CALL_USD",
    ROLE_OBSERVATION_TEXT: "PROVIDER_CALL_BUDGET_OBSERVATION_TEXT_ESTIMATED_CALL_USD",
    ROLE_REASONING_TEXT: "PROVIDER_CALL_BUDGET_REASONING_TEXT_ESTIMATED_CALL_USD",
    ROLE_OBSERVATION_VISUAL: "PROVIDER_CALL_BUDGET_OBSERVATION_VISUAL_ESTIMATED_CALL_USD",
}

_DEFAULT_STATE_FILE = "provider_call_budget_state.json"
_DEFAULT_LOCK_FILE = "provider_call_budget_state.lock"
_DEFAULT_LOG_FILE = "provider_call_budget_events.jsonl"

_PROJECT_ROOT = resolve_project_root(Path(__file__))
_CAPTURES_DIR = resolve_captures_dir(Path(__file__))

_THREAD_LOCK = threading.Lock()
_BUDGET_ERROR_INVALID_LIMITS = "invalid_limits_configuration"
_BUDGET_ERROR_STATE_UNREADABLE = "state_unreadable"
_BUDGET_ERROR_STATE_CORRUPTED = "state_corrupted"
_BUDGET_ERROR_RESERVATION_FAILED = "reservation_failed"


class ProviderCallBudgetExceeded(RuntimeError):
    def __init__(self, role: str, reason: str) -> None:
        super().__init__(f"provider_call_budget_exhausted:{role}:{reason}")
        self.role = role
        self.reason = reason


@dataclass(slots=True)
class ProviderCallReservation:
    enabled: bool
    allowed: bool
    role: str
    attempt_id: str
    reserved_at: float
    reason: str | None = None
    model: str | None = None
    reserved_cost_usd: float = 0.0


def _is_enabled() -> bool:
    value = os.getenv("PROVIDER_CALL_BUDGET_ENABLED", "")
    return value.strip().lower() in {"1", "true", "yes", "on"}


def _parse_non_negative_int(value: str | None) -> int | None:
    if value is None:
        return None
    text = value.strip()
    if not text:
        return None
    try:
        parsed = int(text)
    except ValueError:
        return None
    if parsed < 0:
        return None
    return parsed


def _require_non_negative_int(value: str | None, *, env_name: str) -> int:
    parsed = _parse_non_negative_int(value)
    if parsed is None:
        raise ValueError(f"{env_name} must be a non-negative integer")
    return parsed


def _parse_non_negative_float(value: str | None) -> float | None:
    if value is None:
        return None
    text = value.strip()
    if not text:
        return None
    try:
        parsed = float(text)
    except ValueError:
        return None
    if parsed < 0:
        return None
    return parsed


def _require_non_negative_float(value: str | None, *, env_name: str) -> float:
    parsed = _parse_non_negative_float(value)
    if parsed is None:
        raise ValueError(f"{env_name} must be a non-negative float")
    return parsed


def _parse_model_pricing_config(value: str | None, *, strict: bool) -> dict[str, dict[str, float]]:
    if value is None or not value.strip():
        return {}
    try:
        payload = json.loads(value)
    except json.JSONDecodeError:
        if strict:
            raise ValueError("PROVIDER_CALL_BUDGET_MODEL_PRICING_USD_JSON must be valid JSON")
        return {}

    if not isinstance(payload, dict):
        if strict:
            raise ValueError("PROVIDER_CALL_BUDGET_MODEL_PRICING_USD_JSON must be an object")
        return {}

    normalized: dict[str, dict[str, float]] = {}
    for model_name, pricing in payload.items():
        if not isinstance(model_name, str) or not model_name.strip() or not isinstance(pricing, dict):
            if strict:
                raise ValueError("PROVIDER_CALL_BUDGET_MODEL_PRICING_USD_JSON has invalid model entry")
            continue
        input_value = _parse_non_negative_float(str(pricing.get("input_per_1m"))) if pricing.get("input_per_1m") is not None else None
        output_value = _parse_non_negative_float(str(pricing.get("output_per_1m"))) if pricing.get("output_per_1m") is not None else None
        if input_value is None or output_value is None:
            if strict:
                raise ValueError("PROVIDER_CALL_BUDGET_MODEL_PRICING_USD_JSON requires input_per_1m/output_per_1m")
            continue
        normalized[model_name.strip().lower()] = {
            "input_per_1m": input_value,
            "output_per_1m": output_value,
        }
    return normalized


def _resolve_limits(*, strict: bool = False) -> dict[str, Any]:
    per_role: dict[str, int] = {}
    for role, env_name in _ROLE_TO_ENV_LIMIT.items():
        raw_value = os.getenv(env_name)
        if strict:
            per_role[role] = _require_non_negative_int(raw_value, env_name=env_name)
        else:
            parsed = _parse_non_negative_int(raw_value)
            per_role[role] = 0 if parsed is None else parsed

    raw_total_limit = os.getenv("PROVIDER_CALL_BUDGET_TOTAL_LIMIT")
    if strict:
        total_limit = _require_non_negative_int(
            raw_total_limit,
            env_name="PROVIDER_CALL_BUDGET_TOTAL_LIMIT",
        )
    else:
        parsed_total_limit = _parse_non_negative_int(raw_total_limit)
        total_limit = 0 if parsed_total_limit is None else parsed_total_limit

    raw_total_usd_limit = os.getenv("PROVIDER_CALL_BUDGET_TOTAL_USD_LIMIT")
    if strict and raw_total_usd_limit is not None and raw_total_usd_limit.strip():
        total_usd_limit = _require_non_negative_float(
            raw_total_usd_limit,
            env_name="PROVIDER_CALL_BUDGET_TOTAL_USD_LIMIT",
        )
    else:
        total_usd_limit = _parse_non_negative_float(raw_total_usd_limit)

    per_role_usd_limits: dict[str, float | None] = {}
    for role, env_name in _ROLE_TO_ENV_USD_LIMIT.items():
        raw_value = os.getenv(env_name)
        if strict and raw_value is not None and raw_value.strip():
            per_role_usd_limits[role] = _require_non_negative_float(raw_value, env_name=env_name)
        else:
            per_role_usd_limits[role] = _parse_non_negative_float(raw_value)

    raw_default_estimated_call_usd = os.getenv("PROVIDER_CALL_BUDGET_DEFAULT_ESTIMATED_CALL_USD")
    if strict and raw_default_estimated_call_usd is not None and raw_default_estimated_call_usd.strip():
        default_estimated_call_usd = _require_non_negative_float(
            raw_default_estimated_call_usd,
            env_name="PROVIDER_CALL_BUDGET_DEFAULT_ESTIMATED_CALL_USD",
        )
    else:
        parsed_default_estimated = _parse_non_negative_float(raw_default_estimated_call_usd)
        default_estimated_call_usd = 0.0 if parsed_default_estimated is None else parsed_default_estimated

    per_role_estimated_call_usd: dict[str, float] = {}
    for role, env_name in _ROLE_TO_ENV_ESTIMATED_CALL_USD.items():
        raw_value = os.getenv(env_name)
        if strict and raw_value is not None and raw_value.strip():
            per_role_estimated_call_usd[role] = _require_non_negative_float(raw_value, env_name=env_name)
        else:
            parsed_value = _parse_non_negative_float(raw_value)
            per_role_estimated_call_usd[role] = (
                default_estimated_call_usd if parsed_value is None else parsed_value
            )

    model_pricing = _parse_model_pricing_config(
        os.getenv("PROVIDER_CALL_BUDGET_MODEL_PRICING_USD_JSON"),
        strict=strict,
    )

    return {
        "total_limit": total_limit,
        "per_role_limits": per_role,
        "total_usd_limit": total_usd_limit,
        "per_role_usd_limits": per_role_usd_limits,
        "default_estimated_call_usd": default_estimated_call_usd,
        "per_role_estimated_call_usd": per_role_estimated_call_usd,
        "model_pricing_usd_per_1m": model_pricing,
    }


def _resolve_paths() -> tuple[Path, Path, Path]:
    state_path = os.getenv("PROVIDER_CALL_BUDGET_STATE_PATH")
    lock_path = os.getenv("PROVIDER_CALL_BUDGET_LOCK_PATH")
    log_path = os.getenv("PROVIDER_CALL_BUDGET_LOG_PATH")

    resolved_state = Path(state_path) if state_path else (_CAPTURES_DIR / _DEFAULT_STATE_FILE)
    resolved_lock = Path(lock_path) if lock_path else (_CAPTURES_DIR / _DEFAULT_LOCK_FILE)
    resolved_log = Path(log_path) if log_path else (_CAPTURES_DIR / _DEFAULT_LOG_FILE)
    return resolved_state, resolved_lock, resolved_log


def _load_state(path: Path, limits: dict[str, Any]) -> dict[str, Any]:
    if not path.is_file():
        return {
            "schema_version": "1.0",
            "updated_at": time.time(),
            "limits": limits,
            "totals": {
                "attempted": 0,
                "per_role_attempted": {role: 0 for role in _ROLE_TO_ENV_LIMIT},
                "spent_usd_total": 0.0,
                "reserved_usd_total": 0.0,
                "per_role_spent_usd": {role: 0.0 for role in _ROLE_TO_ENV_LIMIT},
                "per_role_reserved_usd": {role: 0.0 for role in _ROLE_TO_ENV_LIMIT},
            },
        }

    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except OSError as error:
        raise RuntimeError(_BUDGET_ERROR_STATE_UNREADABLE) from error
    except json.JSONDecodeError as error:
        raise RuntimeError(_BUDGET_ERROR_STATE_CORRUPTED) from error

    if not isinstance(payload, dict):
        raise RuntimeError(_BUDGET_ERROR_STATE_CORRUPTED)

    totals = payload.get("totals") if isinstance(payload.get("totals"), dict) else None
    if totals is None:
        raise RuntimeError(_BUDGET_ERROR_STATE_CORRUPTED)

    per_role_attempted = (
        totals.get("per_role_attempted")
        if isinstance(totals.get("per_role_attempted"), dict)
        else None
    )
    if per_role_attempted is None:
        raise RuntimeError(_BUDGET_ERROR_STATE_CORRUPTED)

    normalized_per_role: dict[str, int] = {}
    for role in _ROLE_TO_ENV_LIMIT:
        value = per_role_attempted.get(role)
        if not isinstance(value, int) or value < 0:
            raise RuntimeError(_BUDGET_ERROR_STATE_CORRUPTED)
        normalized_per_role[role] = value

    attempted = totals.get("attempted")
    if not isinstance(attempted, int) or attempted < 0:
        raise RuntimeError(_BUDGET_ERROR_STATE_CORRUPTED)

    per_role_sum = sum(normalized_per_role.values())
    if attempted < per_role_sum:
        raise RuntimeError(_BUDGET_ERROR_STATE_CORRUPTED)

    spent_usd_total_raw = totals.get("spent_usd_total", 0.0)
    if not isinstance(spent_usd_total_raw, (int, float)) or float(spent_usd_total_raw) < 0:
        raise RuntimeError(_BUDGET_ERROR_STATE_CORRUPTED)
    spent_usd_total = float(spent_usd_total_raw)

    reserved_usd_total_raw = totals.get("reserved_usd_total", 0.0)
    if not isinstance(reserved_usd_total_raw, (int, float)) or float(reserved_usd_total_raw) < 0:
        raise RuntimeError(_BUDGET_ERROR_STATE_CORRUPTED)
    reserved_usd_total = float(reserved_usd_total_raw)

    raw_per_role_spent = totals.get("per_role_spent_usd")
    normalized_per_role_spent: dict[str, float] = {}
    if isinstance(raw_per_role_spent, dict):
        for role in _ROLE_TO_ENV_LIMIT:
            value = raw_per_role_spent.get(role, 0.0)
            if not isinstance(value, (int, float)) or float(value) < 0:
                raise RuntimeError(_BUDGET_ERROR_STATE_CORRUPTED)
            normalized_per_role_spent[role] = float(value)
    else:
        normalized_per_role_spent = {role: 0.0 for role in _ROLE_TO_ENV_LIMIT}

    raw_per_role_reserved = totals.get("per_role_reserved_usd")
    normalized_per_role_reserved: dict[str, float] = {}
    if isinstance(raw_per_role_reserved, dict):
        for role in _ROLE_TO_ENV_LIMIT:
            value = raw_per_role_reserved.get(role, 0.0)
            if not isinstance(value, (int, float)) or float(value) < 0:
                raise RuntimeError(_BUDGET_ERROR_STATE_CORRUPTED)
            normalized_per_role_reserved[role] = float(value)
    else:
        normalized_per_role_reserved = {role: 0.0 for role in _ROLE_TO_ENV_LIMIT}

    if spent_usd_total + 1e-9 < sum(normalized_per_role_spent.values()):
        raise RuntimeError(_BUDGET_ERROR_STATE_CORRUPTED)
    if reserved_usd_total + 1e-9 < sum(normalized_per_role_reserved.values()):
        raise RuntimeError(_BUDGET_ERROR_STATE_CORRUPTED)

    return {
        "schema_version": "1.0",
        "updated_at": payload.get("updated_at", time.time()),
        "limits": limits,
        "totals": {
            "attempted": attempted,
            "per_role_attempted": normalized_per_role,
            "spent_usd_total": spent_usd_total,
            "reserved_usd_total": reserved_usd_total,
            "per_role_spent_usd": normalized_per_role_spent,
            "per_role_reserved_usd": normalized_per_role_reserved,
        },
    }


def _lookup_model_pricing(limits: dict[str, Any], model: str | None) -> dict[str, float] | None:
    if not isinstance(model, str) or not model.strip():
        return None
    model_pricing = limits.get("model_pricing_usd_per_1m")
    if not isinstance(model_pricing, dict):
        return None
    pricing = model_pricing.get(model.strip().lower())
    if not isinstance(pricing, dict):
        return None
    input_per_1m = pricing.get("input_per_1m")
    output_per_1m = pricing.get("output_per_1m")
    if not isinstance(input_per_1m, (int, float)) or not isinstance(output_per_1m, (int, float)):
        return None
    if float(input_per_1m) < 0 or float(output_per_1m) < 0:
        return None
    return {
        "input_per_1m": float(input_per_1m),
        "output_per_1m": float(output_per_1m),
    }


def _estimate_usage_cost_usd(
    *,
    usage: dict[str, Any] | None,
    model: str | None,
    limits: dict[str, Any],
) -> float | None:
    if not isinstance(usage, dict):
        return None
    pricing = _lookup_model_pricing(limits, model)
    if pricing is None:
        return None

    prompt_tokens = usage.get("prompt_tokens")
    completion_tokens = usage.get("completion_tokens")
    total_tokens = usage.get("total_tokens")

    if not isinstance(prompt_tokens, int):
        prompt_tokens = None
    if not isinstance(completion_tokens, int):
        completion_tokens = None
    if not isinstance(total_tokens, int):
        total_tokens = None

    if prompt_tokens is None and completion_tokens is None and total_tokens is None:
        return None

    if prompt_tokens is None and total_tokens is not None and completion_tokens is not None:
        prompt_tokens = max(total_tokens - completion_tokens, 0)
    if completion_tokens is None and total_tokens is not None and prompt_tokens is not None:
        completion_tokens = max(total_tokens - prompt_tokens, 0)
    if prompt_tokens is None and completion_tokens is None and total_tokens is not None:
        prompt_tokens = total_tokens
        completion_tokens = 0

    prompt = max(prompt_tokens or 0, 0)
    completion = max(completion_tokens or 0, 0)
    cost = (
        (prompt / 1_000_000.0) * pricing["input_per_1m"]
        + (completion / 1_000_000.0) * pricing["output_per_1m"]
    )
    return max(0.0, float(cost))


def _resolve_estimated_cost_usd(
    *,
    role: str,
    limits: dict[str, Any],
    estimated_cost_usd: float | None,
) -> float:
    if isinstance(estimated_cost_usd, (int, float)) and float(estimated_cost_usd) >= 0:
        return float(estimated_cost_usd)
    per_role = limits.get("per_role_estimated_call_usd")
    if isinstance(per_role, dict):
        value = per_role.get(role)
        if isinstance(value, (int, float)) and float(value) >= 0:
            return float(value)
    default_value = limits.get("default_estimated_call_usd")
    if isinstance(default_value, (int, float)) and float(default_value) >= 0:
        return float(default_value)
    return 0.0


def _write_state(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temp_path = path.with_suffix(f".tmp.{uuid.uuid4().hex}")
    temp_path.write_text(json.dumps(payload), encoding="utf-8")
    temp_path.replace(path)


def _append_log(path: Path, event: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as handle:
        handle.write(f"{json.dumps(event)}\n")


def _extract_usage_fields(usage: dict[str, Any] | None) -> dict[str, Any] | None:
    if not isinstance(usage, dict):
        return None
    output: dict[str, Any] = {}
    for field in (
        "prompt_tokens",
        "completion_tokens",
        "total_tokens",
        "reasoning_tokens",
    ):
        value = usage.get(field)
        if isinstance(value, int):
            output[field] = value

    completion_tokens_details = usage.get("completion_tokens_details")
    if isinstance(completion_tokens_details, dict):
        detail_output: dict[str, int] = {}
        for key, value in completion_tokens_details.items():
            if isinstance(key, str) and isinstance(value, int):
                detail_output[key] = value
        if detail_output:
            output["completion_tokens_details"] = detail_output
    if output:
        return output
    return None


def _log_event(
    *,
    event_type: str,
    role: str,
    attempt_id: str,
    outcome: str,
    reserved_at: float,
    latency_ms: float | None,
    usage: dict[str, Any] | None,
    finish_reason: str | None = None,
    reason: str | None = None,
    error_code: str | None = None,
    model: str | None = None,
    reserved_cost_usd: float | None = None,
    settled_cost_usd: float | None = None,
) -> None:
    _, _, log_path = _resolve_paths()
    event: dict[str, Any] = {
        "event_type": event_type,
        "timestamp": time.time(),
        "attempt_id": attempt_id,
        "role": role,
        "outcome": outcome,
        "reserved_at": reserved_at,
        "latency_ms": latency_ms,
        "usage": _extract_usage_fields(usage),
        "finish_reason": finish_reason,
        "reason": reason,
        "error_code": error_code,
        "model": model,
        "reserved_cost_usd": reserved_cost_usd,
        "settled_cost_usd": settled_cost_usd,
        "pid": os.getpid(),
    }
    _append_log(log_path, event)


def reserve_provider_call_attempt(
    role: str,
    *,
    model: str | None = None,
    estimated_cost_usd: float | None = None,
) -> ProviderCallReservation:
    if not _is_enabled():
        return ProviderCallReservation(
            enabled=False,
            allowed=True,
            role=role,
            attempt_id=f"attempt-{uuid.uuid4().hex}",
            reserved_at=time.time(),
            model=model,
            reserved_cost_usd=0.0,
        )

    if role not in _ROLE_TO_ENV_LIMIT:
        return ProviderCallReservation(
            enabled=True,
            allowed=False,
            role=role,
            attempt_id=f"attempt-{uuid.uuid4().hex}",
            reserved_at=time.time(),
            reason="unknown_role",
            model=model,
            reserved_cost_usd=0.0,
        )

    try:
        limits = _resolve_limits(strict=True)
    except Exception:
        reservation = ProviderCallReservation(
            enabled=True,
            allowed=False,
            role=role,
            attempt_id=f"attempt-{uuid.uuid4().hex}",
            reserved_at=time.time(),
            reason=_BUDGET_ERROR_INVALID_LIMITS,
            model=model,
            reserved_cost_usd=0.0,
        )
        try:
            _log_event(
                event_type="provider_call_blocked",
                role=reservation.role,
                attempt_id=reservation.attempt_id,
                outcome="blocked",
                reserved_at=reservation.reserved_at,
                latency_ms=0.0,
                usage=None,
                reason=reservation.reason,
                error_code="budget_exhausted",
                model=model,
            )
        except Exception:
            pass
        return reservation

    state_path, lock_path, _ = _resolve_paths()
    lock_path.parent.mkdir(parents=True, exist_ok=True)

    reserved_at = time.time()
    attempt_id = f"attempt-{uuid.uuid4().hex}"

    reserved_cost_usd = 0.0
    try:
        with _THREAD_LOCK:
            with lock_path.open("a+", encoding="utf-8") as lock_handle:
                fcntl.flock(lock_handle.fileno(), fcntl.LOCK_EX)
                try:
                    state = _load_state(state_path, limits)
                    state["limits"] = limits
                    state["updated_at"] = time.time()
                    _write_state(state_path, state)
                    totals = state["totals"]
                    per_role = totals["per_role_attempted"]
                    per_role_spent_usd = totals["per_role_spent_usd"]
                    per_role_reserved_usd = totals["per_role_reserved_usd"]

                    total_limit = limits["total_limit"]
                    role_limit = limits["per_role_limits"][role]
                    total_usd_limit = limits.get("total_usd_limit")
                    role_usd_limit = limits.get("per_role_usd_limits", {}).get(role)
                    reserved_cost_usd = _resolve_estimated_cost_usd(
                        role=role,
                        limits=limits,
                        estimated_cost_usd=estimated_cost_usd,
                    )

                    if totals["attempted"] >= total_limit:
                        reservation = ProviderCallReservation(
                            enabled=True,
                            allowed=False,
                            role=role,
                            attempt_id=attempt_id,
                            reserved_at=reserved_at,
                            reason="global_limit_exhausted",
                            model=model,
                            reserved_cost_usd=reserved_cost_usd,
                        )
                    elif per_role.get(role, 0) >= role_limit:
                        reservation = ProviderCallReservation(
                            enabled=True,
                            allowed=False,
                            role=role,
                            attempt_id=attempt_id,
                            reserved_at=reserved_at,
                            reason="role_limit_exhausted",
                            model=model,
                            reserved_cost_usd=reserved_cost_usd,
                        )
                    elif isinstance(total_usd_limit, (int, float)) and (
                        totals["spent_usd_total"] + totals["reserved_usd_total"] + reserved_cost_usd
                    ) > (float(total_usd_limit) + 1e-12):
                        reservation = ProviderCallReservation(
                            enabled=True,
                            allowed=False,
                            role=role,
                            attempt_id=attempt_id,
                            reserved_at=reserved_at,
                            reason="global_usd_limit_exhausted",
                            model=model,
                            reserved_cost_usd=reserved_cost_usd,
                        )
                    elif isinstance(role_usd_limit, (int, float)) and (
                        per_role_spent_usd.get(role, 0.0)
                        + per_role_reserved_usd.get(role, 0.0)
                        + reserved_cost_usd
                    ) > (float(role_usd_limit) + 1e-12):
                        reservation = ProviderCallReservation(
                            enabled=True,
                            allowed=False,
                            role=role,
                            attempt_id=attempt_id,
                            reserved_at=reserved_at,
                            reason="role_usd_limit_exhausted",
                            model=model,
                            reserved_cost_usd=reserved_cost_usd,
                        )
                    else:
                        totals["attempted"] += 1
                        per_role[role] = per_role.get(role, 0) + 1
                        totals["reserved_usd_total"] = max(
                            0.0,
                            float(totals.get("reserved_usd_total", 0.0)) + reserved_cost_usd,
                        )
                        per_role_reserved_usd[role] = max(
                            0.0,
                            float(per_role_reserved_usd.get(role, 0.0)) + reserved_cost_usd,
                        )
                        state["updated_at"] = time.time()
                        _write_state(state_path, state)
                        reservation = ProviderCallReservation(
                            enabled=True,
                            allowed=True,
                            role=role,
                            attempt_id=attempt_id,
                            reserved_at=reserved_at,
                            model=model,
                            reserved_cost_usd=reserved_cost_usd,
                        )
                finally:
                    try:
                        fcntl.flock(lock_handle.fileno(), fcntl.LOCK_UN)
                    except OSError:
                        pass
    except RuntimeError as error:
        reservation = ProviderCallReservation(
            enabled=True,
            allowed=False,
            role=role,
            attempt_id=attempt_id,
            reserved_at=reserved_at,
            reason=str(error) or _BUDGET_ERROR_RESERVATION_FAILED,
            model=model,
            reserved_cost_usd=reserved_cost_usd,
        )
    except Exception:
        reservation = ProviderCallReservation(
            enabled=True,
            allowed=False,
            role=role,
            attempt_id=attempt_id,
            reserved_at=reserved_at,
            reason=_BUDGET_ERROR_RESERVATION_FAILED,
            model=model,
            reserved_cost_usd=reserved_cost_usd,
        )

    if not reservation.allowed:
        try:
            _log_event(
                event_type="provider_call_blocked",
                role=reservation.role,
                attempt_id=reservation.attempt_id,
                outcome="blocked",
                reserved_at=reservation.reserved_at,
                latency_ms=0.0,
                usage=None,
                reason=reservation.reason,
                error_code="budget_exhausted",
                model=reservation.model,
                reserved_cost_usd=reservation.reserved_cost_usd,
            )
        except Exception:
            pass

    return reservation


def finalize_provider_call_attempt(
    reservation: ProviderCallReservation,
    *,
    outcome: str,
    latency_ms: float | None,
    usage: dict[str, Any] | None = None,
    finish_reason: str | None = None,
    error_code: str | None = None,
) -> None:
    if not reservation.enabled or not reservation.allowed:
        return

    settled_cost_usd = reservation.reserved_cost_usd
    try:
        limits = _resolve_limits(strict=False)
        usage_cost_usd = _estimate_usage_cost_usd(
            usage=usage,
            model=reservation.model,
            limits=limits,
        )
        if isinstance(usage_cost_usd, float):
            if outcome == "ok":
                settled_cost_usd = usage_cost_usd
            else:
                settled_cost_usd = max(reservation.reserved_cost_usd, usage_cost_usd)

        state_path, lock_path, _ = _resolve_paths()
        lock_path.parent.mkdir(parents=True, exist_ok=True)
        with _THREAD_LOCK:
            with lock_path.open("a+", encoding="utf-8") as lock_handle:
                fcntl.flock(lock_handle.fileno(), fcntl.LOCK_EX)
                try:
                    state = _load_state(state_path, limits)
                    totals = state.get("totals", {})
                    per_role_reserved_usd = totals.get("per_role_reserved_usd", {})
                    per_role_spent_usd = totals.get("per_role_spent_usd", {})

                    totals["reserved_usd_total"] = max(
                        0.0,
                        float(totals.get("reserved_usd_total", 0.0)) - reservation.reserved_cost_usd,
                    )
                    totals["spent_usd_total"] = max(
                        0.0,
                        float(totals.get("spent_usd_total", 0.0)) + settled_cost_usd,
                    )

                    if isinstance(per_role_reserved_usd, dict):
                        per_role_reserved_usd[reservation.role] = max(
                            0.0,
                            float(per_role_reserved_usd.get(reservation.role, 0.0))
                            - reservation.reserved_cost_usd,
                        )
                    if isinstance(per_role_spent_usd, dict):
                        per_role_spent_usd[reservation.role] = max(
                            0.0,
                            float(per_role_spent_usd.get(reservation.role, 0.0)) + settled_cost_usd,
                        )

                    state["updated_at"] = time.time()
                    _write_state(state_path, state)
                finally:
                    try:
                        fcntl.flock(lock_handle.fileno(), fcntl.LOCK_UN)
                    except OSError:
                        pass
    except Exception:
        settled_cost_usd = reservation.reserved_cost_usd

    _log_event(
        event_type="provider_call_attempt",
        role=reservation.role,
        attempt_id=reservation.attempt_id,
        outcome=outcome,
        reserved_at=reservation.reserved_at,
        latency_ms=latency_ms,
        usage=usage,
        finish_reason=finish_reason,
        error_code=error_code,
        model=reservation.model,
        reserved_cost_usd=reservation.reserved_cost_usd,
        settled_cost_usd=settled_cost_usd,
    )


def reserve_or_raise(
    role: str,
    *,
    model: str | None = None,
    estimated_cost_usd: float | None = None,
) -> ProviderCallReservation:
    reservation = reserve_provider_call_attempt(
        role,
        model=model,
        estimated_cost_usd=estimated_cost_usd,
    )
    if reservation.allowed:
        return reservation
    raise ProviderCallBudgetExceeded(role=role, reason=reservation.reason or "budget_exhausted")


def read_budget_totals() -> dict[str, Any]:
    limits = _resolve_limits(strict=_is_enabled())
    state_path, _, _ = _resolve_paths()
    state = _load_state(state_path, limits)
    totals = state.get("totals", {})
    limit_usd = limits.get("total_usd_limit")
    spent_usd_total = totals.get("spent_usd_total")
    reserved_usd_total = totals.get("reserved_usd_total")
    remaining_usd_total: float | None = None
    if isinstance(limit_usd, (int, float)):
        spent = float(spent_usd_total) if isinstance(spent_usd_total, (int, float)) else 0.0
        reserved = float(reserved_usd_total) if isinstance(reserved_usd_total, (int, float)) else 0.0
        remaining_usd_total = max(0.0, float(limit_usd) - spent - reserved)
    return {
        "enabled": _is_enabled(),
        "limits": state.get("limits", {}),
        "totals": totals,
        "remaining_usd_total": remaining_usd_total,
    }
