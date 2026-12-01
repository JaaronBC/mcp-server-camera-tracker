from __future__ import annotations

import asyncio
import base64
import json
import os
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Awaitable, Callable

from openai import AsyncOpenAI

from ..contracts import TrackingEvidenceEnvelope, VisualVerificationEnvelope
from ..coordinator import AgentCoordinator
from .. import latency_instrumentation
from .. import llm_call
from .. import provider_call_budget
from .tools.capabilities import (
    OBSERVATION_ACTION_INCONCLUSIVE,
    OBSERVATION_DECISION_ACTIONS,
    OBSERVATION_DECISION_REQUEST_ACTIONS,
    OBSERVATION_REQUEST_ACTION_TO_TOOL_NAME,
    OBSERVATION_TOOL_GET_TRACK_EVIDENCE_HISTORY,
    normalize_observation_decision,
)
from .evidence_consumption import (
    ObservationEvidenceConsumptionError,
    ObservationEvidenceRequest,
    consume_tracking_evidence_by_message_id,
)

DEFAULT_OPENAI_BASE_URL = "https://128.171.10.83:9443/v1"
DEFAULT_OBSERVATION_AGENT_MODEL = "gpt-oss-120b"
DEFAULT_LLM_TIMEOUT_SECONDS = 8.0
DEFAULT_LLM_RETRY_LIMIT = 1
DEFAULT_LLM_RETRY_BACKOFF_SECONDS = 0.1
DEFAULT_OBSERVATION_AGENT_MAX_OUTPUT_TOKENS = 448
DEFAULT_OBSERVATION_SYSTEM_PROMPT = (
    "You are the Observation/Behavior Agent. Use provided measurements and timestamped observations "
    "to interpret movement patterns without inventing measurements. "
    "Return strict JSON with keys: summary, measured_facts, interpretations, hypotheses, "
    "supporting_observation_ids, conflicting_evidence, uncertainties, needs_more_observations, and optional decision. "
    "If decision is provided, it must be an object with keys: action, reason, uncertainty, tool_requests. "
    "Allowed decision actions are: assess_now, predict_bounded, request_additional_tracking_evidence, inconclusive. "
    "For request_additional_tracking_evidence, tool_requests must contain exactly one request for get_track_evidence_history. "
    "For get_track_evidence_history, model-selectable arguments are only: max_messages (positive integer), "
    "max_history_records (positive integer), and max_scan_records (positive integer). "
    "Do not include unsupported arguments such as since_timestamp. "
    "track_id and correlation metadata are authoritative runtime context and are set by the system. "
    "Keep summary and interpretations concise, but preserve all material measured facts, hypotheses, "
    "conflicting evidence, uncertainties, and relevant supporting observation IDs. "
    "Return JSON only, with no Markdown or unnecessary explanation."
)
DEFAULT_OBSERVATION_VISUAL_MODEL = "qwen-3.8-27b"
DEFAULT_OBSERVATION_VISUAL_MAX_VERIFICATION_AGE_SECONDS = 5.0
OBSERVATION_VISUAL_MAX_VERIFICATION_AGE_ENV = "OBSERVATION_VISUAL_MAX_VERIFICATION_AGE_SECONDS"
DEFAULT_OBSERVATION_VISUAL_SYSTEM_PROMPT = (
    "You are the Observation Visual Verification Agent. Verify whether the provided image evidence supports, "
    "contradicts, or is inconclusive for the referenced tracking identity claim. "
    "Never invent evidence and return strict JSON only with keys: "
    "verification_status, visibility_status, identity_consistency, possible_id_switch, confidence, "
    "uncertainty, limitations, supporting_evidence_refs, contradicting_evidence_refs, recommended_follow_up, "
    "visual_content_inspected."
)
PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_OBSERVATION_RESPONSE_CONTRACT_SKILL_PATH = (
    PROJECT_ROOT / "agents" / "observation" / "skill" / "response_contract.md"
)
DEFAULT_OBSERVATION_VISUAL_SKILL_PATH = (
    PROJECT_ROOT / "skills" / "independent-track-verification" / "runtime.md"
)
_OBSERVATION_SKILL_FILE_CACHE: dict[str, tuple[str | None, str | None]] = {}
_OBSERVATION_PROMPT_CACHE: dict[tuple[str, ...], str] = {}
_OBSERVATION_SKILL_DIAGNOSTIC_CACHE: set[tuple[str, str, str | None, str | None]] = set()

_KNOWN_TEXT_ONLY_MODEL_PREFIXES: tuple[str, ...] = (
    "gpt-oss",
    "o1",
    "o3",
)

_KNOWN_MULTIMODAL_MODEL_PREFIXES: tuple[str, ...] = (
    "qwen",
    "gpt-4o",
    "gpt-4.1",
    "gemini",
    "claude-3",
)


def _env_flag_enabled(name: str) -> bool:
    raw_value = os.getenv(name)
    if not isinstance(raw_value, str):
        return False
    return raw_value.strip().lower() in {"1", "true", "yes", "on"}


def _identity_claim_verification_enabled() -> bool:
    return _env_flag_enabled("OBSERVATION_IDENTITY_CLAIM_VERIFICATION_ENABLED")


def _tracking_identity_evidence_enabled() -> bool:
    return _env_flag_enabled("TRACKING_IDENTITY_EVIDENCE_ENABLED")


def _resolve_observation_visual_max_verification_age_seconds() -> float:
    raw = os.getenv(OBSERVATION_VISUAL_MAX_VERIFICATION_AGE_ENV)
    if raw is None:
        return DEFAULT_OBSERVATION_VISUAL_MAX_VERIFICATION_AGE_SECONDS
    try:
        value = float(raw)
    except ValueError:
        return DEFAULT_OBSERVATION_VISUAL_MAX_VERIFICATION_AGE_SECONDS
    if value < 0:
        return DEFAULT_OBSERVATION_VISUAL_MAX_VERIFICATION_AGE_SECONDS
    return value


def _resolve_observation_visual_skill_path() -> Path:
    configured_path = os.getenv("OBSERVATION_VISUAL_SKILL_PATH")
    if isinstance(configured_path, str) and configured_path.strip():
        candidate = Path(configured_path.strip()).expanduser()
        if not candidate.is_absolute():
            return (PROJECT_ROOT / candidate).resolve()
        return candidate.resolve()
    return DEFAULT_OBSERVATION_VISUAL_SKILL_PATH


def _resolve_observation_text_skill_path() -> Path:
    configured_path = os.getenv("OBSERVATION_TEXT_SKILL_PATH")
    if isinstance(configured_path, str) and configured_path.strip():
        candidate = Path(configured_path.strip()).expanduser()
        if not candidate.is_absolute():
            return (PROJECT_ROOT / candidate).resolve()
        return candidate.resolve()
    return DEFAULT_OBSERVATION_RESPONSE_CONTRACT_SKILL_PATH


def _resolve_observation_visual_response_contract_skill_path() -> Path:
    configured_path = os.getenv("OBSERVATION_VISUAL_RESPONSE_CONTRACT_SKILL_PATH")
    if isinstance(configured_path, str) and configured_path.strip():
        candidate = Path(configured_path.strip()).expanduser()
        if not candidate.is_absolute():
            return (PROJECT_ROOT / candidate).resolve()
        return candidate.resolve()
    return DEFAULT_OBSERVATION_RESPONSE_CONTRACT_SKILL_PATH


def _load_observation_visual_skill_text(path: Path) -> str | None:
    try:
        if not path.is_file():
            return None
        loaded = path.read_text(encoding="utf-8")
    except (OSError, UnicodeDecodeError):
        return None

    if not isinstance(loaded, str):
        return None
    normalized = loaded.strip()
    if not normalized:
        return None
    return normalized


def _load_skill_text_with_reason(path: Path) -> tuple[str | None, str | None]:
    try:
        if not path.is_file():
            return None, "missing"
        loaded = path.read_text(encoding="utf-8")
    except UnicodeDecodeError:
        return None, "invalid_encoding"
    except OSError:
        return None, "read_error"

    if not isinstance(loaded, str):
        return None, "invalid_content"

    normalized = loaded.strip()
    if not normalized:
        return None, "empty"

    return normalized, None


def _load_skill_text_cached(path: Path) -> tuple[str | None, str | None]:
    cache_key = str(path)
    cached = _OBSERVATION_SKILL_FILE_CACHE.get(cache_key)
    if cached is not None:
        return cached

    loaded = _load_skill_text_with_reason(path)
    _OBSERVATION_SKILL_FILE_CACHE[cache_key] = loaded
    return loaded


def _emit_observation_skill_prompt_diagnostic(
    *,
    scope: str,
    status: str,
    path: Path | None,
    detail: str | None = None,
) -> None:
    path_str = str(path) if isinstance(path, Path) else None
    dedupe_key = (scope, status, detail, path_str)
    if dedupe_key in _OBSERVATION_SKILL_DIAGNOSTIC_CACHE:
        return
    _OBSERVATION_SKILL_DIAGNOSTIC_CACHE.add(dedupe_key)

    latency_instrumentation.emit_event(
        "prompt_skill_resolution",
        stage="observation_skill_prompt_resolution",
        duration_ms=0.0,
        role="observation_agent",
        status=status,
        scope=scope,
        skill_path=path_str,
        detail=detail,
    )


def _extract_markdown_section(skill_text: str, section_heading: str) -> str | None:
    lines = skill_text.splitlines()
    marker = f"## {section_heading}".strip()
    start_index = -1
    for index, line in enumerate(lines):
        if line.strip() == marker:
            start_index = index + 1
            break

    if start_index < 0:
        return None

    section_lines: list[str] = []
    for line in lines[start_index:]:
        if line.strip().startswith("## "):
            break
        section_lines.append(line)

    normalized = "\n".join(section_lines).strip()
    return normalized or None


def _append_prompt_extension(base_prompt: str, extension: str, *, intro: str) -> str:
    normalized_extension = extension.strip()
    if not normalized_extension:
        return base_prompt
    if normalized_extension in base_prompt:
        return base_prompt
    return f"{base_prompt}\n\n{intro}\n\n{normalized_extension}"


def _observation_text_skill_enabled() -> bool:
    return _env_flag_enabled("OBSERVATION_TEXT_SKILL_ENABLED") or _env_flag_enabled(
        "OBSERVATION_RESPONSE_CONTRACT_SKILL_ENABLED"
    )


def _observation_visual_response_contract_skill_enabled() -> bool:
    return _env_flag_enabled("OBSERVATION_VISUAL_RESPONSE_CONTRACT_SKILL_ENABLED")


def _reset_observation_skill_prompt_cache_for_tests() -> None:
    _OBSERVATION_SKILL_FILE_CACHE.clear()
    _OBSERVATION_PROMPT_CACHE.clear()
    _OBSERVATION_SKILL_DIAGNOSTIC_CACHE.clear()


def _resolve_observation_text_system_prompt(system_prompt: str | None = None) -> str:
    if isinstance(system_prompt, str) and system_prompt.strip():
        return system_prompt

    base_prompt = DEFAULT_OBSERVATION_SYSTEM_PROMPT
    if not _observation_text_skill_enabled():
        _emit_observation_skill_prompt_diagnostic(scope="text", status="disabled", path=None)
        return base_prompt

    skill_path = _resolve_observation_text_skill_path()
    cache_key = ("text", str(skill_path))
    cached = _OBSERVATION_PROMPT_CACHE.get(cache_key)
    if isinstance(cached, str):
        _emit_observation_skill_prompt_diagnostic(scope="text", status="cache_hit", path=skill_path)
        return cached

    loaded_text, reason = _load_skill_text_cached(skill_path)
    if not isinstance(loaded_text, str):
        _emit_observation_skill_prompt_diagnostic(
            scope="text",
            status="skill_unavailable",
            path=skill_path,
            detail=reason,
        )
        _OBSERVATION_PROMPT_CACHE[cache_key] = base_prompt
        return base_prompt

    skill_section = _extract_markdown_section(loaded_text, "Text Contract") or loaded_text
    assembled = _append_prompt_extension(
        base_prompt,
        skill_section,
        intro=(
            "Additional response-contract guidance is provided below. "
            "If there is any conflict, follow the JSON keys and action/tool constraints above."
        ),
    )
    _OBSERVATION_PROMPT_CACHE[cache_key] = assembled
    _emit_observation_skill_prompt_diagnostic(scope="text", status="skill_loaded", path=skill_path)
    return assembled


def _resolve_observation_visual_system_prompt(system_prompt: str | None = None) -> str:
    if isinstance(system_prompt, str) and system_prompt.strip():
        return system_prompt

    base_prompt = DEFAULT_OBSERVATION_VISUAL_SYSTEM_PROMPT
    visual_skill_enabled = _env_flag_enabled("OBSERVATION_VISUAL_SKILL_ENABLED")
    response_contract_enabled = _observation_visual_response_contract_skill_enabled()
    if not visual_skill_enabled and not response_contract_enabled:
        _emit_observation_skill_prompt_diagnostic(scope="visual", status="disabled", path=None)
        return base_prompt

    visual_skill_path = _resolve_observation_visual_skill_path()
    response_contract_path = _resolve_observation_visual_response_contract_skill_path()
    cache_key = (
        "visual",
        str(visual_skill_enabled),
        str(response_contract_enabled),
        str(visual_skill_path),
        str(response_contract_path),
    )
    cached = _OBSERVATION_PROMPT_CACHE.get(cache_key)
    if isinstance(cached, str):
        _emit_observation_skill_prompt_diagnostic(scope="visual", status="cache_hit", path=None)
        return cached

    prompt = base_prompt
    if visual_skill_enabled:
        visual_skill_text, reason = _load_skill_text_cached(visual_skill_path)
        if isinstance(visual_skill_text, str):
            prompt = _append_prompt_extension(
                prompt,
                visual_skill_text,
                intro=(
                    "Additional behavioral skill guidance is provided below. "
                    "If there is any conflict, follow the JSON key and response-format requirements above."
                ),
            )
            _emit_observation_skill_prompt_diagnostic(scope="visual", status="skill_loaded", path=visual_skill_path)
        else:
            _emit_observation_skill_prompt_diagnostic(
                scope="visual",
                status="skill_unavailable",
                path=visual_skill_path,
                detail=reason,
            )

    if response_contract_enabled:
        contract_text, reason = _load_skill_text_cached(response_contract_path)
        if isinstance(contract_text, str):
            visual_contract_section = _extract_markdown_section(contract_text, "Visual Contract")
            if isinstance(visual_contract_section, str):
                prompt = _append_prompt_extension(
                    prompt,
                    visual_contract_section,
                    intro=(
                        "Additional response-contract guidance is provided below. "
                        "If there is any conflict, follow the visual response keys and constraints above."
                    ),
                )
                _emit_observation_skill_prompt_diagnostic(
                    scope="visual",
                    status="response_contract_loaded",
                    path=response_contract_path,
                )
            else:
                _emit_observation_skill_prompt_diagnostic(
                    scope="visual",
                    status="response_contract_missing_visual_section",
                    path=response_contract_path,
                )
        else:
            _emit_observation_skill_prompt_diagnostic(
                scope="visual",
                status="response_contract_unavailable",
                path=response_contract_path,
                detail=reason,
            )

    _OBSERVATION_PROMPT_CACHE[cache_key] = prompt
    return prompt


@dataclass(slots=True)
class ObservationVisualVerificationRequest:
    message_id: str
    now_timestamp: float | None = None
    max_history_records: int = 20
    observation_id: str | None = None


@dataclass(slots=True)
class ObservationVisualVerificationResult:
    envelope: VisualVerificationEnvelope
    validation: dict[str, Any]
    llm_meta: dict[str, Any]
    preflight: dict[str, Any]
    referenced_tracking_evidence: TrackingEvidenceEnvelope
    measurement_provenance: dict[str, dict[str, Any]]


class ObservationVisualVerificationError(RuntimeError):
    def __init__(self, code: str, message: str, *, details: dict[str, Any] | None = None) -> None:
        super().__init__(message)
        self.code = code
        self.details = {} if details is None else details


def _resolve_model(env_name: str = "OBSERVATION_AGENT_MODEL", default_model: str = DEFAULT_OBSERVATION_AGENT_MODEL) -> str:
    return llm_call.resolve_model(env_name, default_model)


def _resolve_visual_model() -> str:
    preferred = llm_call.resolve_model("OBSERVATION_AGENT_VISUAL_MODEL", "")
    if isinstance(preferred, str) and preferred.strip():
        return preferred.strip()
    return llm_call.resolve_model("OBSERVATION_VISUAL_AGENT_MODEL", DEFAULT_OBSERVATION_VISUAL_MODEL)


def _resolve_timeout_seconds() -> float:
    return llm_call.resolve_timeout_seconds(DEFAULT_LLM_TIMEOUT_SECONDS)


def _resolve_retry_limit() -> int:
    return llm_call.resolve_retry_limit(DEFAULT_LLM_RETRY_LIMIT)


def _resolve_retry_backoff_seconds() -> float:
    return llm_call.resolve_retry_backoff_seconds(DEFAULT_LLM_RETRY_BACKOFF_SECONDS)


def _resolve_observation_max_output_tokens() -> int | None:
    return llm_call.resolve_max_output_tokens(
        "OBSERVATION_AGENT_MAX_OUTPUT_TOKENS",
        DEFAULT_OBSERVATION_AGENT_MAX_OUTPUT_TOKENS,
    )


def _classify_llm_error(error: Exception) -> str:
    return llm_call.classify_llm_error(error)


def _create_openai_client() -> AsyncOpenAI:
    return llm_call.create_openai_client(DEFAULT_OPENAI_BASE_URL)


def _extract_json_object(raw_text: str) -> dict[str, Any] | None:
    payload = llm_call.extract_json_object(raw_text)
    if isinstance(payload, dict):
        return payload
    return None


def _coerce_str_list(value: Any) -> list[str]:
    return llm_call.coerce_str_list(value)


def _coerce_bool(value: Any, default: bool = False) -> bool:
    return llm_call.coerce_bool(value, default)


def _coerce_str(value: Any, default: str) -> str:
    return llm_call.coerce_str(value, default)


def _derive_timeout_source(error: Exception) -> str | None:
    if isinstance(error, asyncio.TimeoutError):
        return "local_asyncio_deadline"

    exception_type = type(error)
    name = exception_type.__name__.lower()
    module = exception_type.__module__.lower()
    text = f"{exception_type.__name__}:{error}".lower()

    if "timeout" not in name and "timeout" not in text:
        return None

    if "httpx" in module or "openai" in module:
        return "sdk_http_timeout"

    if any(token in name for token in ("readtimeout", "connecttimeout", "writetimeout", "pooltimeout", "apitimeouterror")):
        return "sdk_http_timeout"

    return "timeout_unknown_source"


def _supports_vision_inputs(model: str) -> bool:
    normalized = model.strip().lower()
    if not normalized:
        return False
    if any(normalized.startswith(prefix) for prefix in _KNOWN_TEXT_ONLY_MODEL_PREFIXES):
        return False
    if any(normalized.startswith(prefix) for prefix in _KNOWN_MULTIMODAL_MODEL_PREFIXES):
        return True
    return False


def _encode_image_bytes_as_data_url(image_bytes: bytes) -> str:
    if not isinstance(image_bytes, bytes) or len(image_bytes) == 0:
        raise ObservationVisualVerificationError(
            "image_bytes_missing",
            "Image bytes are required for visual verification",
        )
    payload = base64.b64encode(image_bytes).decode("ascii")
    return f"data:image/jpeg;base64,{payload}"


def _coerce_optional_float(value: Any) -> float | None:
    if isinstance(value, (int, float)):
        return float(value)
    return None


def _coerce_status(value: Any, *, allowed: set[str], default: str) -> str:
    if isinstance(value, str) and value in allowed:
        return value
    return default


def _require_visual_payload_shape(payload: dict[str, Any]) -> None:
    required_keys = {
        "verification_status",
        "visibility_status",
        "identity_consistency",
        "possible_id_switch",
        "uncertainty",
        "limitations",
        "supporting_evidence_refs",
        "contradicting_evidence_refs",
        "visual_content_inspected",
    }
    missing = sorted(key for key in required_keys if key not in payload)
    if missing:
        raise ObservationVisualVerificationError(
            "malformed_verification_response",
            "Visual verification response is missing required keys",
            details={"missing_keys": missing},
        )


def _build_visual_verification_envelope(
    *,
    request: ObservationVisualVerificationRequest,
    llm_payload: dict[str, Any],
    referenced_evidence: TrackingEvidenceEnvelope,
    source_evidence_refs: list[str],
    identity_claim: dict[str, Any] | None = None,
) -> VisualVerificationEnvelope:
    _require_visual_payload_shape(llm_payload)

    observation_id = request.observation_id
    if not isinstance(observation_id, str) or not observation_id.strip():
        observation_id = (
            f"verify-{referenced_evidence.message_id}-"
            f"{int(float(referenced_evidence.timestamp) * 1_000_000)}"
        )

    verification_status = _coerce_status(
        llm_payload.get("verification_status"),
        allowed={"supported", "contradicted", "inconclusive"},
        default="inconclusive",
    )
    visibility_status = _coerce_status(
        llm_payload.get("visibility_status"),
        allowed={"visible", "partially_occluded", "occluded", "not_visible", "unknown"},
        default="unknown",
    )
    identity_consistency = _coerce_status(
        llm_payload.get("identity_consistency"),
        allowed={"consistent", "inconsistent", "unknown"},
        default="unknown",
    )

    supporting_refs = _coerce_str_list(llm_payload.get("supporting_evidence_refs"))
    contradicting_refs = _coerce_str_list(llm_payload.get("contradicting_evidence_refs"))

    identity_claim_id = None
    identity_claim_status = None
    referenced_detection_reference = None
    referenced_proposed_app_identity_id = None
    referenced_identity_snapshot_generation = None
    referenced_identity_snapshot_version = None
    identity_claim_evidence_refs: list[str] = []
    identity_claim_alternatives: list[str] = []
    identity_claim_provenance: dict[str, Any] = {}
    if isinstance(identity_claim, dict):
        claim_id = identity_claim.get("claim_id")
        if isinstance(claim_id, str) and claim_id.strip():
            identity_claim_id = claim_id

        claim_status = identity_claim.get("claim_status")
        if isinstance(claim_status, str) and claim_status.strip():
            identity_claim_status = claim_status

        claim_detection_reference = identity_claim.get("detection_reference")
        if isinstance(claim_detection_reference, str) and claim_detection_reference.strip():
            referenced_detection_reference = claim_detection_reference

        claim_proposed_identity = identity_claim.get("proposed_app_identity_id")
        if isinstance(claim_proposed_identity, str) and claim_proposed_identity.strip():
            referenced_proposed_app_identity_id = claim_proposed_identity

        claim_generation = identity_claim.get("identity_snapshot_generation")
        if isinstance(claim_generation, int):
            referenced_identity_snapshot_generation = claim_generation

        claim_version = identity_claim.get("identity_snapshot_version")
        if isinstance(claim_version, int):
            referenced_identity_snapshot_version = claim_version

        identity_claim_evidence_refs = _coerce_str_list(identity_claim.get("identity_evidence_refs"))
        identity_claim_alternatives = _coerce_str_list(identity_claim.get("alternative_app_identity_ids"))
        claim_provenance = identity_claim.get("provenance")
        if isinstance(claim_provenance, dict):
            identity_claim_provenance = dict(claim_provenance)

    return VisualVerificationEnvelope(
        schema_version=referenced_evidence.schema_version,
        observation_id=observation_id.strip(),
        referenced_track_id=referenced_evidence.track_id,
        referenced_message_id=referenced_evidence.message_id,
        timestamp=(
            float(request.now_timestamp)
            if isinstance(request.now_timestamp, (int, float))
            else float(referenced_evidence.timestamp)
        ),
        source_evidence_refs=list(source_evidence_refs),
        verification_status=verification_status,
        visibility_status=visibility_status,
        identity_consistency=identity_consistency,
        possible_id_switch=_coerce_bool(llm_payload.get("possible_id_switch"), default=False),
        uncertainty=_coerce_str_list(llm_payload.get("uncertainty")),
        limitations=_coerce_str_list(llm_payload.get("limitations")),
        supporting_evidence_refs=supporting_refs,
        contradicting_evidence_refs=contradicting_refs,
        confidence=_coerce_optional_float(llm_payload.get("confidence")),
        recommended_follow_up=(
            llm_payload.get("recommended_follow_up")
            if isinstance(llm_payload.get("recommended_follow_up"), str)
            else None
        ),
        visual_content_inspected=_coerce_bool(llm_payload.get("visual_content_inspected"), default=True),
        identity_claim_id=identity_claim_id,
        identity_claim_status=identity_claim_status,
        referenced_detection_reference=referenced_detection_reference,
        referenced_proposed_app_identity_id=referenced_proposed_app_identity_id,
        referenced_identity_snapshot_generation=referenced_identity_snapshot_generation,
        referenced_identity_snapshot_version=referenced_identity_snapshot_version,
        identity_claim_evidence_refs=identity_claim_evidence_refs,
        identity_claim_alternatives=identity_claim_alternatives,
        identity_claim_provenance=identity_claim_provenance,
    )


def _validate_identity_claim_for_visual_verification(
    *,
    claim: dict[str, Any],
    referenced_evidence: TrackingEvidenceEnvelope,
) -> list[str]:
    reasons: list[str] = []

    claim_id = claim.get("claim_id")
    if not isinstance(claim_id, str) or not claim_id.strip():
        reasons.append("missing_claim_id")

    proposed_app_identity_id = claim.get("proposed_app_identity_id")
    if not isinstance(proposed_app_identity_id, str) or not proposed_app_identity_id.strip():
        reasons.append("missing_proposed_app_identity_id")

    detection_reference = claim.get("detection_reference")
    if not isinstance(detection_reference, str) or not detection_reference.strip():
        reasons.append("missing_detection_reference")
    elif detection_reference not in referenced_evidence.source_evidence_refs:
        reasons.append("detection_reference_not_bound_to_evidence")

    snapshot_generation = claim.get("identity_snapshot_generation")
    if not isinstance(snapshot_generation, int):
        reasons.append("missing_identity_snapshot_generation")

    snapshot_version = claim.get("identity_snapshot_version")
    if not isinstance(snapshot_version, int):
        reasons.append("missing_identity_snapshot_version")

    claim_status = claim.get("claim_status")
    if isinstance(claim_status, str) and claim_status.startswith("unusable"):
        reasons.append("claim_marked_unusable")

    claim_usable = claim.get("claim_usable")
    if claim_usable is False:
        reasons.append("claim_usable_false")

    resolution_status = claim.get("identity_resolution_status")
    if isinstance(resolution_status, str) and resolution_status.startswith("unresolved_"):
        reasons.append("identity_resolution_unresolved")

    return reasons


def normalize_track_coordinate_metadata(snapshot: dict[str, Any]) -> dict[str, Any]:
    normalized = dict(snapshot)
    quality_flags = normalized.get("quality_flags")
    if not isinstance(quality_flags, list):
        quality_flags = []
    else:
        quality_flags = [item for item in quality_flags if isinstance(item, str) and item.strip()]

    position_kind = normalized.get("position_kind")
    ground_coordinate_unit = normalized.get("ground_coordinate_unit")

    valid_kinds = {"relative_ground_estimate", "calibrated_ground_plane", "simulated_ground_track"}
    if not isinstance(position_kind, str) or position_kind not in valid_kinds:
        position_kind = "relative_ground_estimate"
        ground_coordinate_unit = "relative_units"
        quality_flags.append("position_kind_normalized:unknown_kind")

    if position_kind == "relative_ground_estimate":
        if ground_coordinate_unit != "relative_units":
            ground_coordinate_unit = "relative_units"
            quality_flags.append("ground_unit_normalized:relative_units")
    elif position_kind == "calibrated_ground_plane":
        if (
            not isinstance(ground_coordinate_unit, str)
            or not ground_coordinate_unit.strip()
            or ground_coordinate_unit == "relative_units"
        ):
            position_kind = "relative_ground_estimate"
            ground_coordinate_unit = "relative_units"
            quality_flags.append("position_kind_normalized:invalid_calibrated_unit")
    elif position_kind == "simulated_ground_track":
        if ground_coordinate_unit != "relative_units":
            ground_coordinate_unit = "relative_units"
            quality_flags.append("ground_unit_normalized:relative_units")

    normalized["position_kind"] = position_kind
    normalized["ground_coordinate_unit"] = ground_coordinate_unit
    normalized["quality_flags"] = quality_flags
    return normalized


def extract_latest_track_snapshot(
    radar_state: dict[str, Any] | None,
    track_id: str,
) -> dict[str, Any]:
    if not isinstance(radar_state, dict):
        return {"available": False}

    tracks = radar_state.get("tracks")
    if not isinstance(tracks, list):
        return {"available": False}

    selected_track = None
    for item in tracks:
        if not isinstance(item, dict):
            continue
        if item.get("track_id") == track_id:
            selected_track = item
            break

    if not isinstance(selected_track, dict):
        return {"available": False}

    snapshot = {
        "available": True,
        "track_id": selected_track.get("track_id"),
        "timestamp": selected_track.get("timestamp"),
        "pixel_position": selected_track.get("pixel_position"),
        "ground_position": selected_track.get("ground_position"),
        "ground_coordinate_unit": selected_track.get("ground_coordinate_unit"),
        "position_kind": selected_track.get("position_kind"),
        "relative_depth": selected_track.get("relative_depth"),
        "confidence": selected_track.get("confidence"),
        "quality_flags": selected_track.get("quality_flags"),
    }
    return normalize_track_coordinate_metadata(snapshot)


def extract_tracking_agent_context(
    radar_state: dict[str, Any] | None,
    track_id: str,
) -> dict[str, Any]:
    if not isinstance(radar_state, dict):
        return {"available": False}

    observation = radar_state.get("tracking_agent_observation")
    if not isinstance(observation, dict):
        return {"available": False}

    raw_updates = observation.get("updates")
    selected_updates: list[dict[str, Any]] = []
    if isinstance(raw_updates, list):
        for item in raw_updates:
            if not isinstance(item, dict):
                continue

            detection_id = item.get("detection_id")
            resolved_track_id = item.get("resolved_track_id")
            if detection_id != track_id and resolved_track_id != track_id:
                continue

            selected_updates.append(
                {
                    "detection_id": detection_id,
                    "resolved_track_id": resolved_track_id,
                    "accepted": item.get("accepted"),
                    "rejection_reasons": item.get("rejection_reasons"),
                    "uncertainties": item.get("uncertainties"),
                    "supporting_evidence": item.get("supporting_evidence"),
                }
            )

    return {
        "available": True,
        "source_agent": observation.get("source_agent"),
        "vlm_model": observation.get("vlm_model"),
        "timestamp": observation.get("timestamp"),
        "proposal_latency_ms": observation.get("proposal_latency_ms"),
        "uncertainties": observation.get("uncertainties"),
        "selected_updates": selected_updates,
    }


def extract_coordinate_context(radar_state: dict[str, Any] | None) -> dict[str, Any]:
    if not isinstance(radar_state, dict):
        return {"available": False}
    return {
        "available": True,
        "coordinate_system": radar_state.get("coordinate_system"),
        "calibration_status": radar_state.get("calibration_status"),
        "camera_status": radar_state.get("camera_status"),
        "detector_status": radar_state.get("detector_status"),
        "last_observation_timestamp": radar_state.get("last_observation_timestamp"),
    }


def build_observation_llm_input(
    track_id: str,
    created_at: float,
    *,
    coordinator: Any,
    max_history_records: int,
    radar_state: dict[str, Any] | None = None,
) -> tuple[dict[str, Any], list[Any], list[str], list[dict[str, Any]]]:
    history = coordinator.get_track_history(track_id)
    relevant_history = history[-max_history_records:]
    deterministic_summary = coordinator.build_observation_summary(track_id, created_at=created_at)
    supporting_ids = [record.observation_id for record in relevant_history]

    records_payload = [record.to_dict() for record in relevant_history]

    summary_payload = deterministic_summary.to_dict()
    summary_payload["supporting_observation_ids"] = supporting_ids

    latest_track_snapshot = extract_latest_track_snapshot(radar_state, track_id)
    tracking_agent_context = extract_tracking_agent_context(radar_state, track_id)
    coordinate_context = extract_coordinate_context(radar_state)
    summary_payload["latest_track_snapshot"] = latest_track_snapshot
    summary_payload["tracking_agent_context"] = tracking_agent_context
    summary_payload["coordinate_context"] = coordinate_context

    measurements_payload = {
        "velocity_x": deterministic_summary.velocity_x,
        "velocity_z": deterministic_summary.velocity_z,
        "speed": deterministic_summary.speed,
        "confidence": deterministic_summary.confidence,
        "sample_count": deterministic_summary.sample_count,
    }

    llm_input = {
        "track_id": track_id,
        "created_at": created_at,
        "summary_measurements": measurements_payload,
        "quality_uncertainties": deterministic_summary.uncertainties,
        "history_records": records_payload,
        "latest_track_snapshot": latest_track_snapshot,
        "tracking_agent_context": tracking_agent_context,
        "coordinate_context": coordinate_context,
    }

    return summary_payload, relevant_history, supporting_ids, [llm_input]


def validate_observation_llm_payload(
    payload: dict[str, Any],
    fallback_summary: dict[str, Any],
    valid_observation_ids: set[str],
) -> dict[str, Any]:
    interpretation = {
        "summary": _coerce_str(
            payload.get("summary"),
            "Observation agent could not produce a structured interpretation.",
        ),
        "measured_facts": _coerce_str_list(payload.get("measured_facts")),
        "interpretations": _coerce_str_list(payload.get("interpretations")),
        "hypotheses": _coerce_str_list(payload.get("hypotheses")),
        "conflicting_evidence": _coerce_str_list(payload.get("conflicting_evidence")),
        "uncertainties": _coerce_str_list(payload.get("uncertainties")),
        "needs_more_observations": _coerce_bool(payload.get("needs_more_observations"), default=False),
    }

    candidate_ids = _coerce_str_list(payload.get("supporting_observation_ids"))
    filtered_ids = [item for item in candidate_ids if item in valid_observation_ids]
    if not filtered_ids:
        filtered_ids = list(fallback_summary.get("supporting_observation_ids", []))

    summary = dict(fallback_summary)
    summary.update(interpretation)
    summary["supporting_observation_ids"] = filtered_ids

    decision_payload = payload.get("decision")
    decision_present = "decision" in payload
    if decision_present:
        summary["observation_decision_present"] = True
        if not isinstance(decision_payload, dict):
            summary["observation_decision_validation_error"] = "decision_not_object"
            return summary

        action_raw = decision_payload.get("action")
        action = action_raw.strip() if isinstance(action_raw, str) else None
        if action not in OBSERVATION_DECISION_ACTIONS:
            summary["observation_decision_validation_error"] = "decision_action_invalid"
            return summary

        normalized_decision = normalize_observation_decision(
            decision_payload,
            fallback_action=OBSERVATION_ACTION_INCONCLUSIVE,
            fallback_reason="decision_reason_missing",
        )

        if action in OBSERVATION_DECISION_REQUEST_ACTIONS:
            tool_requests = normalized_decision.get("tool_requests")
            tool_request = tool_requests[0] if isinstance(tool_requests, list) and tool_requests else None
            if not isinstance(tool_request, dict):
                summary["observation_decision_validation_error"] = "decision_tool_request_required"
                return summary
            tool_name = tool_request.get("tool_name")
            if not isinstance(tool_name, str):
                summary["observation_decision_validation_error"] = "decision_tool_name_invalid"
                return summary
            expected_tool_name = OBSERVATION_REQUEST_ACTION_TO_TOOL_NAME.get(action)
            if tool_name != expected_tool_name:
                summary["observation_decision_validation_error"] = "decision_tool_name_mismatch_for_action"
                return summary
            arguments = tool_request.get("arguments")
            if not isinstance(arguments, dict):
                summary["observation_decision_validation_error"] = "decision_tool_arguments_invalid"
                return summary
            if tool_name != OBSERVATION_TOOL_GET_TRACK_EVIDENCE_HISTORY:
                summary["observation_decision_validation_error"] = "decision_tool_name_not_allowed"
                return summary

        summary["observation_decision"] = normalized_decision
    else:
        summary["observation_decision_present"] = False
    return summary


async def invoke_llm_json_response(
    *,
    model: str,
    system_prompt: str,
    user_payload: dict[str, Any],
    timeout_seconds: float,
) -> dict[str, Any]:
    invoke_started = time.perf_counter()
    attempt_context = latency_instrumentation.get_llm_attempt_context() or {}
    provider_label = "openai_compatible"
    reservation = provider_call_budget.reserve_or_raise(provider_call_budget.ROLE_OBSERVATION_TEXT)
    started = time.perf_counter()
    client = _create_openai_client()
    finish_reason: str | None = None
    usage_payload: dict[str, Any] | None = None
    try:
        max_output_tokens = _resolve_observation_max_output_tokens()
        request_kwargs: dict[str, Any] = {
            "model": model,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": json.dumps(user_payload)},
            ],
        }
        if max_output_tokens is not None:
            request_kwargs["max_tokens"] = max_output_tokens
        response = await asyncio.wait_for(
            client.chat.completions.create(**request_kwargs),
            timeout=timeout_seconds,
        )
        usage_payload = llm_call.extract_usage_dict(response)
        if not response.choices:
            raise RuntimeError("llm_empty_response")
        finish_reason = getattr(response.choices[0], "finish_reason", None)
        if finish_reason == "length":
            raise RuntimeError("llm_output_truncated")
        content = response.choices[0].message.content or ""
        parsed = _extract_json_object(content)
        if parsed is None:
            raise RuntimeError("llm_invalid_json_response")

        if isinstance(parsed, dict):
            parsed["__provider_meta"] = {
                "finish_reason": finish_reason,
                "usage": usage_payload,
            }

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
            stage="observation_agent_llm_request",
            duration_ms=round((time.perf_counter() - invoke_started) * 1000.0, 3),
            role="observation_agent",
            provider=provider_label,
            model=model,
            timeout_seconds=timeout_seconds,
            attempt_number=attempt_context.get("attempt_number"),
            attempts_total=attempt_context.get("attempts_total"),
            retry_limit=attempt_context.get("retry_limit"),
            status="ok",
            usage=usage_payload,
            finish_reason=finish_reason,
        )
        return parsed
    except Exception as error:
        latency_ms = round((time.perf_counter() - started) * 1000.0, 3)
        provider_call_budget.finalize_provider_call_attempt(
            reservation,
            outcome="error",
            latency_ms=latency_ms,
            usage=usage_payload,
            finish_reason=finish_reason,
            error_code=llm_call.classify_llm_error(error),
        )
        latency_instrumentation.emit_event(
            "llm_request_completed",
            stage="observation_agent_llm_request",
            duration_ms=round((time.perf_counter() - invoke_started) * 1000.0, 3),
            role="observation_agent",
            provider=provider_label,
            model=model,
            timeout_seconds=timeout_seconds,
            attempt_number=attempt_context.get("attempt_number"),
            attempts_total=attempt_context.get("attempts_total"),
            retry_limit=attempt_context.get("retry_limit"),
            status="error",
            usage=usage_payload,
            finish_reason=finish_reason,
            error_code=llm_call.classify_llm_error(error),
            error=f"{type(error).__name__}:{error}",
        )
        raise
    finally:
        close_method = getattr(client, "close", None)
        if callable(close_method):
            close_result = close_method()
            if asyncio.iscoroutine(close_result):
                await close_result


def call_observation_agent_with_retry(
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
    selected_model = model or _resolve_model()
    selected_timeout = _resolve_timeout_seconds() if timeout_seconds is None else float(timeout_seconds)
    selected_retry_limit = _resolve_retry_limit() if retry_limit is None else int(retry_limit)
    selected_backoff = _resolve_retry_backoff_seconds() if retry_backoff_seconds is None else float(retry_backoff_seconds)
    classify_error = classify_error_fn or _classify_llm_error
    selected_prompt = _resolve_observation_text_system_prompt(system_prompt)

    attempts = selected_retry_limit + 1
    last_error: str | None = None
    last_error_code: str | None = None
    started = time.perf_counter()
    for attempt_index in range(attempts):
        attempt_started = time.perf_counter()
        previous_attempt_context = latency_instrumentation.set_llm_attempt_context(
            {
                "attempt_number": attempt_index + 1,
                "attempts_total": attempts,
                "retry_limit": selected_retry_limit,
            }
        )
        try:
            payload = asyncio.run(
                invoke(
                    model=selected_model,
                    system_prompt=selected_prompt,
                    user_payload=user_payload,
                    timeout_seconds=selected_timeout,
                )
            )
            provider_meta = payload.pop("__provider_meta", None) if isinstance(payload, dict) else None
            finish_reason = None
            usage = None
            if isinstance(provider_meta, dict):
                raw_finish_reason = provider_meta.get("finish_reason")
                if isinstance(raw_finish_reason, str):
                    finish_reason = raw_finish_reason
                raw_usage = provider_meta.get("usage")
                if isinstance(raw_usage, dict):
                    usage = raw_usage
            latency_instrumentation.emit_event(
                "llm_attempt_completed",
                stage="observation_agent_llm_attempt",
                duration_ms=round((time.perf_counter() - attempt_started) * 1000.0, 3),
                role="observation_agent",
                provider="openai_compatible",
                model=selected_model,
                timeout_seconds=selected_timeout,
                attempt_number=attempt_index + 1,
                attempts_total=attempts,
                retry_limit=selected_retry_limit,
                status="ok",
                usage=usage,
                finish_reason=finish_reason,
            )
            latency_ms = round((time.perf_counter() - started) * 1000.0, 3)
            return payload, {
                "status": "ok",
                "model": selected_model,
                "latency_ms": latency_ms,
                "error": None,
                "error_code": None,
                "attempts": attempt_index + 1,
                "retry_count": attempt_index,
                "finish_reason": finish_reason,
                "usage": usage,
            }
        except Exception as error:
            last_error_code = classify_error(error)
            last_error = f"{type(error).__name__}:{error}"
            latency_instrumentation.emit_event(
                "llm_attempt_completed",
                stage="observation_agent_llm_attempt",
                duration_ms=round((time.perf_counter() - attempt_started) * 1000.0, 3),
                role="observation_agent",
                provider="openai_compatible",
                model=selected_model,
                timeout_seconds=selected_timeout,
                attempt_number=attempt_index + 1,
                attempts_total=attempts,
                retry_limit=selected_retry_limit,
                status="error",
                error_code=last_error_code,
                error=last_error,
            )
            has_more_attempts = attempt_index < attempts - 1
            if has_more_attempts and selected_backoff > 0:
                time.sleep(selected_backoff * (2**attempt_index))
        finally:
            latency_instrumentation.set_llm_attempt_context(previous_attempt_context)

    latency_ms = round((time.perf_counter() - started) * 1000.0, 3)
    return None, {
        "status": "error",
        "model": selected_model,
        "latency_ms": latency_ms,
        "error": last_error or "unknown_error",
        "error_code": last_error_code or "runtime_error",
        "attempts": attempts,
        "retry_count": max(0, attempts - 1),
        "finish_reason": None,
        "usage": None,
    }


async def invoke_visual_verification_llm_response(
    *,
    model: str,
    system_prompt: str,
    user_payload: dict[str, Any],
    image_data_url: str,
    timeout_seconds: float,
    max_output_tokens: int | None = None,
    reasoning_effort: str | None = None,
) -> dict[str, Any]:
    reservation = provider_call_budget.reserve_or_raise(provider_call_budget.ROLE_OBSERVATION_VISUAL)
    started = time.perf_counter()
    client: AsyncOpenAI | None = None
    try:
        client = _create_openai_client()
        request_kwargs: dict[str, Any] = {
            "model": model,
            "messages": [
                {"role": "system", "content": system_prompt},
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": json.dumps(user_payload)},
                        {"type": "image_url", "image_url": {"url": image_data_url}},
                    ],
                },
            ],
        }
        if isinstance(max_output_tokens, int) and max_output_tokens > 0:
            request_kwargs["max_tokens"] = max_output_tokens
        if isinstance(reasoning_effort, str) and reasoning_effort.strip():
            request_kwargs["reasoning_effort"] = reasoning_effort.strip()
        response = await asyncio.wait_for(
            client.chat.completions.create(**request_kwargs),
            timeout=timeout_seconds,
        )
        latency_ms = round((time.perf_counter() - started) * 1000.0, 3)
        provider_call_budget.finalize_provider_call_attempt(
            reservation,
            outcome="ok",
            latency_ms=latency_ms,
            usage=llm_call.extract_usage_dict(response),
        )
        if not response.choices:
            raise RuntimeError("llm_empty_response")
        content = response.choices[0].message.content or ""
        parsed = _extract_json_object(content)
        if parsed is None:
            raise RuntimeError("llm_invalid_json_response")
        return parsed
    except Exception as error:
        latency_ms = round((time.perf_counter() - started) * 1000.0, 3)
        provider_call_budget.finalize_provider_call_attempt(
            reservation,
            outcome="error",
            latency_ms=latency_ms,
            error_code=llm_call.classify_llm_error(error),
        )
        raise
    finally:
        if client is not None:
            close_method = getattr(client, "close", None)
            if callable(close_method):
                close_result = close_method()
                if asyncio.iscoroutine(close_result):
                    await close_result


def verify_tracking_evidence_for_observation(
    request: ObservationVisualVerificationRequest,
    *,
    evidence_root_dir: Path,
    coordinator: AgentCoordinator | None = None,
    consume_fn: Callable[..., Any] | None = None,
    invoke_fn: Callable[..., Awaitable[dict[str, Any]]] | None = None,
    model: str | None = None,
    timeout_seconds: float | None = None,
    retry_limit: int | None = None,
    retry_backoff_seconds: float | None = None,
    classify_error_fn: Callable[[Exception], str] | None = None,
    system_prompt: str | None = None,
) -> ObservationVisualVerificationResult:
    selected_coordinator = coordinator or AgentCoordinator()
    selected_model = model or _resolve_visual_model()
    if not _supports_vision_inputs(selected_model):
        raise ObservationVisualVerificationError(
            "unsupported_vision_model",
            "Selected observation visual model does not support image inputs",
            details={"model": selected_model},
        )

    consume_tracking_evidence = consume_fn or consume_tracking_evidence_by_message_id

    try:
        evidence_package = consume_tracking_evidence(
            ObservationEvidenceRequest(
                message_id=request.message_id,
                now_timestamp=request.now_timestamp,
                require_visual_evidence=True,
                max_history_records=request.max_history_records,
            ),
            evidence_root_dir=evidence_root_dir,
            coordinator=selected_coordinator,
        )
    except ObservationEvidenceConsumptionError as error:
        raise ObservationVisualVerificationError(
            "evidence_unavailable",
            "Unable to consume tracking evidence for visual verification",
            details={"upstream_code": error.code, "upstream_details": error.details},
        ) from error

    if evidence_package.image_evidence is None:
        raise ObservationVisualVerificationError(
            "image_evidence_missing",
            "Visual verification requires retrievable image evidence",
            details={"message_id": request.message_id},
        )

    image_data_url = _encode_image_bytes_as_data_url(evidence_package.image_evidence.image_bytes)

    visual_input = {
        "message_id": evidence_package.message_id,
        "track_id": evidence_package.envelope.track_id,
        "tracking_claims": evidence_package.envelope.tracking_claims.to_dict(),
        "measurement_provenance": evidence_package.measurement_provenance,
        "bounded_history": [record.to_dict() for record in evidence_package.bounded_history],
        "source_evidence_refs": list(evidence_package.source_references),
    }

    identity_claim: dict[str, Any] | None = None
    if _identity_claim_verification_enabled():
        if not _tracking_identity_evidence_enabled():
            raise ObservationVisualVerificationError(
                "identity_claim_flag_mismatch",
                "Observation identity-claim verification requires tracking identity evidence to be enabled",
                details={
                    "message_id": request.message_id,
                    "feature_flags": {
                        "OBSERVATION_IDENTITY_CLAIM_VERIFICATION_ENABLED": True,
                        "TRACKING_IDENTITY_EVIDENCE_ENABLED": False,
                    },
                },
            )

        raw_identity_claim = evidence_package.envelope.tracking_claims.identity_claim
        if not isinstance(raw_identity_claim, dict):
            raise ObservationVisualVerificationError(
                "identity_claim_unusable",
                "Identity-claim verification is enabled but no identity claim was provided",
                details={
                    "message_id": request.message_id,
                    "unusable_reasons": ["missing_identity_claim"],
                },
            )
        identity_claim = dict(raw_identity_claim)
        unusable_reasons = _validate_identity_claim_for_visual_verification(
            claim=identity_claim,
            referenced_evidence=evidence_package.envelope,
        )
        if unusable_reasons:
            raise ObservationVisualVerificationError(
                "identity_claim_unusable",
                "Identity claim is not usable for independent visual verification",
                details={
                    "message_id": request.message_id,
                    "identity_claim_id": identity_claim.get("claim_id"),
                    "unusable_reasons": unusable_reasons,
                },
            )

        visual_input["identity_claim"] = identity_claim
        visual_input["identity_claim_alternatives"] = _coerce_str_list(
            identity_claim.get("alternative_app_identity_ids")
        )
        visual_input["identity_claim_provenance"] = (
            identity_claim.get("provenance")
            if isinstance(identity_claim.get("provenance"), dict)
            else {}
        )

    invoke = invoke_fn or invoke_visual_verification_llm_response
    selected_timeout = _resolve_timeout_seconds() if timeout_seconds is None else float(timeout_seconds)
    selected_retry_limit = _resolve_retry_limit() if retry_limit is None else int(retry_limit)
    selected_backoff = _resolve_retry_backoff_seconds() if retry_backoff_seconds is None else float(retry_backoff_seconds)
    classify_error = classify_error_fn or _classify_llm_error
    selected_prompt = _resolve_observation_visual_system_prompt(system_prompt)

    attempts = selected_retry_limit + 1
    last_error: str | None = None
    last_error_code: str | None = None
    last_exception_class: str | None = None
    last_timeout_source: str | None = None
    last_attempt_latency_ms: float | None = None
    llm_payload: dict[str, Any] | None = None
    started = time.perf_counter()
    for attempt_index in range(attempts):
        attempt_started = time.perf_counter()
        try:
            llm_payload = asyncio.run(
                invoke(
                    model=selected_model,
                    system_prompt=selected_prompt,
                    user_payload=visual_input,
                    image_data_url=image_data_url,
                    timeout_seconds=selected_timeout,
                )
            )
            llm_meta = {
                "status": "ok",
                "model": selected_model,
                "latency_ms": round((time.perf_counter() - started) * 1000.0, 3),
                "error": None,
                "error_code": None,
                "attempts": attempt_index + 1,
                "retry_count": attempt_index,
            }
            break
        except Exception as error:
            last_error_code = classify_error(error)
            last_error = f"{type(error).__name__}:{error}"
            last_exception_class = type(error).__name__
            last_timeout_source = _derive_timeout_source(error)
            last_attempt_latency_ms = round((time.perf_counter() - attempt_started) * 1000.0, 3)
            if attempt_index < attempts - 1 and selected_backoff > 0:
                time.sleep(selected_backoff * (2**attempt_index))
    else:
        latency_ms = round((time.perf_counter() - started) * 1000.0, 3)
        raise ObservationVisualVerificationError(
            "provider_failure",
            "Visual verification provider invocation failed",
            details={
                "error": last_error or "unknown_error",
                "error_code": last_error_code or "runtime_error",
                "model": selected_model,
                "attempts": attempts,
                "retry_count": max(0, attempts - 1),
                "latency_ms": latency_ms,
                "attempt_latency_ms": last_attempt_latency_ms,
                "configured_timeout_seconds": selected_timeout,
                "exception_class": last_exception_class,
                "timeout_source": last_timeout_source,
            },
        )

    if not isinstance(llm_payload, dict):
        raise ObservationVisualVerificationError(
            "malformed_verification_response",
            "Visual verification response was not a JSON object",
            details={"model": selected_model},
        )

    envelope = _build_visual_verification_envelope(
        request=request,
        llm_payload=llm_payload,
        referenced_evidence=evidence_package.envelope,
        source_evidence_refs=list(evidence_package.source_references),
        identity_claim=identity_claim,
    )

    validation_now_timestamp = (
        float(request.now_timestamp)
        if isinstance(request.now_timestamp, (int, float))
        else float(time.time())
    )
    max_verification_age_seconds = _resolve_observation_visual_max_verification_age_seconds()

    validation = selected_coordinator.validate_visual_verification_envelope(
        envelope,
        evidence_by_message_id={
            evidence_package.envelope.message_id: evidence_package.envelope,
        },
        now_timestamp=validation_now_timestamp,
        max_verification_age_seconds=max_verification_age_seconds,
    )
    if not bool(validation.get("valid", False)):
        raise ObservationVisualVerificationError(
            "coordinator_validation_rejected",
            "Visual verification envelope rejected by coordinator validation",
            details={
                "validation": validation,
                "observation_id": envelope.observation_id,
                "referenced_message_id": envelope.referenced_message_id,
            },
        )

    return ObservationVisualVerificationResult(
        envelope=envelope,
        validation=validation,
        llm_meta=llm_meta,
        preflight=evidence_package.preflight,
        referenced_tracking_evidence=evidence_package.envelope,
        measurement_provenance=evidence_package.measurement_provenance,
    )
