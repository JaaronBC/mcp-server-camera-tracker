from __future__ import annotations

import argparse
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

import cv2
import numpy as np


DEFAULT_SIM_LLM_REASONING_MODEL = "gemini-2.0-flash-lite"
DEFAULT_SIM_LLM_TIMEOUT_SECONDS = 6.0
DEFAULT_SIM_LLM_MAX_CALLS = 16
DEFAULT_SIM_LLM_SYSTEM_PROMPT = (
    "You are a synthetic evidence interpretation assistant for tracking simulation. "
    "You must only interpret provided evidence. Never invent coordinates, measurements, or observations. "
    "If no observation exists for the frame, never claim observed state. "
    "Return strict JSON only with keys: state, confidence, explanation, uncertainty, limitations. "
    "state must be one of observed, estimated, unknown. "
    "Use estimated only when a deterministic estimate exists and observation is missing. "
    "Use unknown when evidence is insufficient."
)


@dataclass(frozen=True)
class Vec2:
    x: float
    y: float


@dataclass(frozen=True)
class SyntheticObservation:
    object_id: str
    frame_index: int
    position: Vec2
    source: str


@dataclass(frozen=True)
class ObjectSpec:
    object_id: str
    initial_position: Vec2
    velocity: Vec2
    occlusion_windows: tuple[tuple[int, int], ...]
    invalid_reasoning_frames: tuple[int, ...] = ()
    resolution_frames: tuple[int, ...] = ()
    prediction_horizon_frames: int = 18


@dataclass(frozen=True)
class DeterministicEstimate:
    position: Vec2
    predicted_for_frame: int
    source_frames: tuple[int, ...]
    uncertainty: tuple[str, ...]
    provenance: dict[str, Any]


@dataclass(frozen=True)
class PredictionLifecycle:
    object_id: str
    started_at_frame: int
    expires_at_frame: int
    update_interval_frames: int
    source_observation_frame: int
    source_observation_position: Vec2
    path_by_frame: dict[int, Vec2]
    terminated_by_resolution_at_frame: int | None = None


@dataclass(frozen=True)
class ReasoningInterpretation:
    valid: bool
    state: str
    explanation: str
    uncertainty: tuple[str, ...]
    limitations: tuple[str, ...]
    confidence: float


@dataclass(frozen=True)
class ObjectStepState:
    object_id: str
    frame_index: int
    true_position: Vec2
    observation: SyntheticObservation | None
    estimate: DeterministicEstimate | None
    representation_state: str
    representation_reason: str
    provenance: dict[str, Any]
    uncertainty: tuple[str, ...]
    reasoning: ReasoningInterpretation


class DeterministicTrackPredictor:
    def __init__(self) -> None:
        self._observations: list[SyntheticObservation] = []

    def ingest_observation(self, observation: SyntheticObservation) -> None:
        self._observations.append(observation)
        if len(self._observations) > 4:
            self._observations = self._observations[-4:]

    def predict(self, *, predicted_for_frame: int) -> DeterministicEstimate | None:
        if not self._observations:
            return None

        if len(self._observations) == 1:
            only = self._observations[-1]
            return DeterministicEstimate(
                position=only.position,
                predicted_for_frame=predicted_for_frame,
                source_frames=(only.frame_index,),
                uncertainty=("insufficient_velocity_history",),
                provenance={
                    "method": "constant_velocity_extrapolation",
                    "source": "deterministic_predictor",
                    "observation_source": only.source,
                },
            )

        prev = self._observations[-2]
        last = self._observations[-1]
        dt = max(1, int(last.frame_index - prev.frame_index))
        vx = (last.position.x - prev.position.x) / float(dt)
        vy = (last.position.y - prev.position.y) / float(dt)
        ahead = int(predicted_for_frame - last.frame_index)

        return DeterministicEstimate(
            position=Vec2(
                x=float(last.position.x + (vx * ahead)),
                y=float(last.position.y + (vy * ahead)),
            ),
            predicted_for_frame=predicted_for_frame,
            source_frames=(prev.frame_index, last.frame_index),
            uncertainty=("temporary_occlusion",),
            provenance={
                "method": "constant_velocity_extrapolation",
                "source": "deterministic_predictor",
                "observation_source": last.source,
            },
        )


class MockReasoningAgent:
    def interpret(self, *, evidence: dict[str, Any], force_invalid: bool = False) -> dict[str, Any]:
        if force_invalid:
            return {"explanation": 123, "bad": True}

        observed = bool(evidence.get("has_observation", False))
        has_estimate = bool(evidence.get("has_estimate", False))
        estimate_age = int(evidence.get("estimate_age_frames", 999))

        if observed:
            return {
                "state": "observed",
                "confidence": 0.96,
                "explanation": "Direct synthetic observation is available for this frame.",
                "uncertainty": ["sensor_noise_synthetic"],
                "limitations": ["single_camera_synthetic_scene"],
            }
        if has_estimate and estimate_age <= int(evidence.get("max_estimate_age_frames", 0)):
            return {
                "state": "estimated",
                "confidence": max(0.35, 0.82 - (0.08 * estimate_age)),
                "explanation": "Object is temporarily not observed; deterministic estimate is used.",
                "uncertainty": ["temporary_occlusion", "extrapolation_drift_risk"],
                "limitations": ["no_direct_measurement_this_frame"],
            }
        return {
            "state": "unknown",
            "confidence": 0.25,
            "explanation": "No reliable current observation or valid estimate is available.",
            "uncertainty": ["information_gap"],
            "limitations": ["prediction_horizon_exceeded"],
        }


def invoke_llm_reasoning_with_shared_provider(
    *,
    evidence: dict[str, Any],
    model: str,
    timeout_seconds: float,
    system_prompt: str,
) -> tuple[dict[str, Any] | None, dict[str, Any]]:
    from camera_tracker.agents.reasoning.agent_reasoning import call_reasoning_agent_with_retry

    user_payload = {
        "simulation": "hybrid_deterministic_prediction_reasoning",
        "policy": {
            "do_not_invent_measurements": True,
            "do_not_upgrade_estimate_to_observation": True,
            "explain_uncertainty_and_limitations": True,
        },
        "evidence": evidence,
    }
    return call_reasoning_agent_with_retry(
        user_payload,
        model=model,
        timeout_seconds=timeout_seconds,
        retry_limit=0,
        retry_backoff_seconds=0.0,
        system_prompt=system_prompt,
    )


class HybridSimulationEngine:
    def __init__(
        self,
        *,
        specs: list[ObjectSpec],
        frame_count: int,
        max_estimate_age_frames: int,
        observation_noise_amplitude: float = 0.35,
        reasoning_mode: str = "mock",
        allow_paid_provider_requests: bool = False,
        llm_model: str = DEFAULT_SIM_LLM_REASONING_MODEL,
        llm_timeout_seconds: float = DEFAULT_SIM_LLM_TIMEOUT_SECONDS,
        llm_max_calls: int = DEFAULT_SIM_LLM_MAX_CALLS,
        llm_system_prompt: str = DEFAULT_SIM_LLM_SYSTEM_PROMPT,
        llm_invoke_fn: Callable[..., tuple[dict[str, Any] | None, dict[str, Any]]] | None = None,
        prediction_update_interval_frames: int = 6,
    ) -> None:
        self.specs = list(specs)
        self.frame_count = max(1, int(frame_count))
        self.max_estimate_age_frames = max(1, int(max_estimate_age_frames))
        self.observation_noise_amplitude = max(0.0, float(observation_noise_amplitude))
        self.reasoning_mode = "llm" if str(reasoning_mode).strip().lower() == "llm" else "mock"
        self.allow_paid_provider_requests = bool(allow_paid_provider_requests)
        self.llm_model = str(llm_model).strip() or DEFAULT_SIM_LLM_REASONING_MODEL
        self.llm_timeout_seconds = max(0.5, float(llm_timeout_seconds))
        self.llm_max_calls = max(1, int(llm_max_calls))
        self.llm_system_prompt = str(llm_system_prompt).strip() or DEFAULT_SIM_LLM_SYSTEM_PROMPT
        self.llm_invoke_fn = llm_invoke_fn or invoke_llm_reasoning_with_shared_provider
        self.prediction_update_interval_frames = max(1, int(prediction_update_interval_frames))
        self.reasoning_agent = MockReasoningAgent()
        self.predictors: dict[str, DeterministicTrackPredictor] = {
            spec.object_id: DeterministicTrackPredictor() for spec in self.specs
        }
        self.last_observed_frame_by_object: dict[str, int | None] = {
            spec.object_id: None for spec in self.specs
        }
        self.last_observed_position_by_object: dict[str, Vec2 | None] = {
            spec.object_id: None for spec in self.specs
        }
        self.active_prediction_lifecycle_by_object: dict[str, PredictionLifecycle | None] = {
            spec.object_id: None for spec in self.specs
        }
        self.current_frame = 0
        self._llm_call_attempted_count = 0
        self._llm_call_succeeded_count = 0
        self._llm_call_failed_count = 0
        self._llm_fallback_count = 0

    def reasoning_runtime_summary(self) -> dict[str, Any]:
        return {
            "reasoning_mode": self.reasoning_mode,
            "allow_paid_provider_requests": self.allow_paid_provider_requests,
            "llm_model": self.llm_model,
            "llm_call_attempted_count": self._llm_call_attempted_count,
            "llm_call_succeeded_count": self._llm_call_succeeded_count,
            "llm_call_failed_count": self._llm_call_failed_count,
            "llm_fallback_count": self._llm_fallback_count,
        }

    def _build_mock_fallback_payload(
        self,
        *,
        evidence: dict[str, Any],
        limitation_code: str,
        explanation_prefix: str,
    ) -> dict[str, Any]:
        payload = self.reasoning_agent.interpret(evidence=evidence, force_invalid=False)
        if not isinstance(payload, dict):
            payload = {}
        limitations = payload.get("limitations")
        normalized_limitations = [
            item for item in (limitations if isinstance(limitations, list) else [])
            if isinstance(item, str) and item.strip()
        ]
        if limitation_code not in normalized_limitations:
            normalized_limitations.append(limitation_code)
        explanation = payload.get("explanation")
        base_explanation = str(explanation).strip() if isinstance(explanation, str) else ""
        payload["limitations"] = normalized_limitations
        payload["explanation"] = (
            f"{explanation_prefix}; {base_explanation}" if base_explanation else explanation_prefix
        )
        return payload

    def _resolve_reasoning_payload(
        self,
        *,
        evidence: dict[str, Any],
        force_invalid: bool,
    ) -> dict[str, Any]:
        if force_invalid:
            return self.reasoning_agent.interpret(evidence=evidence, force_invalid=True)

        if self.reasoning_mode != "llm":
            return self.reasoning_agent.interpret(evidence=evidence, force_invalid=False)

        if not self.allow_paid_provider_requests:
            self._llm_fallback_count += 1
            return self._build_mock_fallback_payload(
                evidence=evidence,
                limitation_code="paid_provider_call_not_approved",
                explanation_prefix="LLM mode configured, but paid provider requests are disabled",
            )

        if self._llm_call_attempted_count >= self.llm_max_calls:
            self._llm_fallback_count += 1
            return self._build_mock_fallback_payload(
                evidence=evidence,
                limitation_code="llm_call_budget_reached",
                explanation_prefix="LLM call budget reached; using deterministic mock interpretation",
            )

        self._llm_call_attempted_count += 1
        try:
            llm_payload, _meta = self.llm_invoke_fn(
                evidence=evidence,
                model=self.llm_model,
                timeout_seconds=self.llm_timeout_seconds,
                system_prompt=self.llm_system_prompt,
            )
        except Exception:
            self._llm_call_failed_count += 1
            self._llm_fallback_count += 1
            return self._build_mock_fallback_payload(
                evidence=evidence,
                limitation_code="llm_call_failed",
                explanation_prefix="LLM request failed; using deterministic mock interpretation",
            )

        if not isinstance(llm_payload, dict):
            self._llm_call_failed_count += 1
            self._llm_fallback_count += 1
            return self._build_mock_fallback_payload(
                evidence=evidence,
                limitation_code="llm_invalid_payload",
                explanation_prefix="LLM response invalid; using deterministic mock interpretation",
            )

        self._llm_call_succeeded_count += 1
        return llm_payload

    def _is_occluded(self, spec: ObjectSpec, frame_index: int) -> bool:
        for start, end in spec.occlusion_windows:
            if int(start) <= frame_index <= int(end):
                return True
        return False

    def _true_position(self, spec: ObjectSpec, frame_index: int) -> Vec2:
        return Vec2(
            x=float(spec.initial_position.x + (spec.velocity.x * frame_index)),
            y=float(spec.initial_position.y + (spec.velocity.y * frame_index)),
        )

    def _noisy_observation_position(self, *, true_position: Vec2, frame_index: int) -> Vec2:
        jitter_x = self.observation_noise_amplitude * math.sin(frame_index * 0.17)
        jitter_y = self.observation_noise_amplitude * math.cos(frame_index * 0.13)
        return Vec2(x=float(true_position.x + jitter_x), y=float(true_position.y + jitter_y))

    def _normalize_reasoning(self, payload: Any, *, fallback_reason: str) -> ReasoningInterpretation:
        if not isinstance(payload, dict):
            return ReasoningInterpretation(
                valid=False,
                state="unknown",
                explanation=f"invalid_agent_response: {fallback_reason}",
                uncertainty=("invalid_agent_response",),
                limitations=("agent_contract_violation",),
                confidence=0.0,
            )

        state = payload.get("state")
        explanation = payload.get("explanation")
        confidence = payload.get("confidence")
        uncertainty = payload.get("uncertainty")
        limitations = payload.get("limitations")

        if state not in {"observed", "estimated", "unknown"}:
            return ReasoningInterpretation(
                valid=False,
                state="unknown",
                explanation=f"invalid_agent_response: {fallback_reason}",
                uncertainty=("invalid_agent_state",),
                limitations=("agent_contract_violation",),
                confidence=0.0,
            )
        if not isinstance(explanation, str) or not explanation.strip():
            return ReasoningInterpretation(
                valid=False,
                state="unknown",
                explanation=f"invalid_agent_response: {fallback_reason}",
                uncertainty=("invalid_agent_explanation",),
                limitations=("agent_contract_violation",),
                confidence=0.0,
            )

        uncertainty_items = tuple(
            str(item).strip()
            for item in (uncertainty if isinstance(uncertainty, list) else [])
            if isinstance(item, str) and item.strip()
        )
        limitation_items = tuple(
            str(item).strip()
            for item in (limitations if isinstance(limitations, list) else [])
            if isinstance(item, str) and item.strip()
        )
        confidence_value = float(confidence) if isinstance(confidence, (int, float)) else 0.0
        confidence_value = min(1.0, max(0.0, confidence_value))

        return ReasoningInterpretation(
            valid=True,
            state=str(state),
            explanation=str(explanation).strip(),
            uncertainty=uncertainty_items,
            limitations=limitation_items,
            confidence=confidence_value,
        )

    def _build_prediction_path(
        self,
        *,
        lifecycle_start_frame: int,
        source_observation_frame: int,
        source_observation_position: Vec2,
        velocity: Vec2,
        horizon_frames: int,
    ) -> dict[int, Vec2]:
        path: dict[int, Vec2] = {}
        horizon = max(1, int(horizon_frames))
        for offset in range(0, horizon + 1):
            frame = int(lifecycle_start_frame + offset)
            delta_from_source = int(frame - source_observation_frame)
            path[frame] = Vec2(
                x=float(source_observation_position.x + (velocity.x * delta_from_source)),
                y=float(source_observation_position.y + (velocity.y * delta_from_source)),
            )
        return path

    def _start_prediction_lifecycle_if_needed(
        self,
        *,
        spec: ObjectSpec,
        frame_index: int,
    ) -> None:
        existing = self.active_prediction_lifecycle_by_object.get(spec.object_id)
        if existing is not None:
            return

        last_observed_frame = self.last_observed_frame_by_object.get(spec.object_id)
        last_observed_position = self.last_observed_position_by_object.get(spec.object_id)
        if not isinstance(last_observed_frame, int) or not isinstance(last_observed_position, Vec2):
            return

        horizon = min(max(1, int(spec.prediction_horizon_frames)), int(self.max_estimate_age_frames))
        path = self._build_prediction_path(
            lifecycle_start_frame=frame_index,
            source_observation_frame=last_observed_frame,
            source_observation_position=last_observed_position,
            velocity=spec.velocity,
            horizon_frames=horizon,
        )
        self.active_prediction_lifecycle_by_object[spec.object_id] = PredictionLifecycle(
            object_id=spec.object_id,
            started_at_frame=frame_index,
            expires_at_frame=frame_index + horizon,
            update_interval_frames=self.prediction_update_interval_frames,
            source_observation_frame=last_observed_frame,
            source_observation_position=last_observed_position,
            path_by_frame=path,
            terminated_by_resolution_at_frame=None,
        )

    def _terminate_prediction_lifecycle(self, *, object_id: str, resolution_frame: int | None = None) -> None:
        active = self.active_prediction_lifecycle_by_object.get(object_id)
        if active is None:
            return
        if isinstance(resolution_frame, int):
            self.active_prediction_lifecycle_by_object[object_id] = PredictionLifecycle(
                object_id=active.object_id,
                started_at_frame=active.started_at_frame,
                expires_at_frame=active.expires_at_frame,
                update_interval_frames=active.update_interval_frames,
                source_observation_frame=active.source_observation_frame,
                source_observation_position=active.source_observation_position,
                path_by_frame=dict(active.path_by_frame),
                terminated_by_resolution_at_frame=resolution_frame,
            )
        self.active_prediction_lifecycle_by_object[object_id] = None

    def _estimate_from_active_lifecycle(
        self,
        *,
        spec: ObjectSpec,
        frame_index: int,
    ) -> DeterministicEstimate | None:
        active = self.active_prediction_lifecycle_by_object.get(spec.object_id)
        if active is None:
            return None

        if frame_index in set(spec.resolution_frames):
            self._terminate_prediction_lifecycle(object_id=spec.object_id, resolution_frame=frame_index)
            return None

        if frame_index > int(active.expires_at_frame):
            self._terminate_prediction_lifecycle(object_id=spec.object_id)
            return None

        elapsed = max(0, int(frame_index - active.started_at_frame))
        slot = int(elapsed // active.update_interval_frames)
        update_frame = int(active.started_at_frame + (slot * active.update_interval_frames))
        if update_frame > active.expires_at_frame:
            update_frame = int(active.expires_at_frame)

        marker_position = active.path_by_frame.get(update_frame)
        if not isinstance(marker_position, Vec2):
            return None

        return DeterministicEstimate(
            position=marker_position,
            predicted_for_frame=frame_index,
            source_frames=(active.source_observation_frame, update_frame),
            uncertainty=("temporary_occlusion", "deterministic_predicted_path"),
            provenance={
                "method": "predefined_motion_path_projection",
                "source": "deterministic_predictor",
                "prediction_lifecycle_started_at_frame": active.started_at_frame,
                "prediction_lifecycle_expires_at_frame": active.expires_at_frame,
                "prediction_update_interval_frames": active.update_interval_frames,
                "marker_updated_at_frame": update_frame,
            },
        )

    def _build_step_state(self, *, spec: ObjectSpec, frame_index: int) -> ObjectStepState:
        predictor = self.predictors[spec.object_id]
        true_position = self._true_position(spec, frame_index)
        occluded = self._is_occluded(spec, frame_index)

        observation: SyntheticObservation | None = None
        if not occluded:
            observed_position = self._noisy_observation_position(
                true_position=true_position,
                frame_index=frame_index,
            )
            observation = SyntheticObservation(
                object_id=spec.object_id,
                frame_index=frame_index,
                position=observed_position,
                source="synthetic_sensor",
            )
            predictor.ingest_observation(observation)
            self.last_observed_frame_by_object[spec.object_id] = frame_index
            self.last_observed_position_by_object[spec.object_id] = observed_position
            self._terminate_prediction_lifecycle(object_id=spec.object_id)

        if occluded:
            self._start_prediction_lifecycle_if_needed(
                spec=spec,
                frame_index=frame_index,
            )

        estimate = self._estimate_from_active_lifecycle(
            spec=spec,
            frame_index=frame_index,
        )
        last_observed_frame = self.last_observed_frame_by_object[spec.object_id]
        estimate_age = (
            int(frame_index - last_observed_frame)
            if isinstance(last_observed_frame, int)
            else 10_000
        )

        if observation is not None:
            representation_state = "observed"
            representation_reason = "current_synthetic_observation_available"
            provenance = {
                "source": "synthetic_sensor",
                "observation_frame": frame_index,
            }
            uncertainty = ("sensor_noise_synthetic",)
        elif estimate is not None and estimate_age <= self.max_estimate_age_frames:
            representation_state = "estimated"
            representation_reason = "temporary_observation_gap_with_active_prediction_lifecycle"
            provenance = {
                "source": "deterministic_predictor",
                "method": estimate.provenance.get("method"),
                "source_frames": list(estimate.source_frames),
                "predicted_for_frame": estimate.predicted_for_frame,
                "marker_updated_at_frame": estimate.provenance.get("marker_updated_at_frame"),
                "prediction_update_interval_frames": estimate.provenance.get("prediction_update_interval_frames"),
            }
            uncertainty = tuple(estimate.uncertainty)
        else:
            representation_state = "unknown"
            active_lifecycle = self.active_prediction_lifecycle_by_object.get(spec.object_id)
            if frame_index in set(spec.resolution_frames):
                representation_reason = "prediction_lifecycle_terminated_by_resolution_event"
            elif active_lifecycle is None and occluded:
                representation_reason = "prediction_lifecycle_expired_or_unavailable"
            else:
                representation_reason = "insufficient_valid_information"
            provenance = {
                "source": "none",
                "last_observed_frame": last_observed_frame,
            }
            uncertainty = ("information_gap",)

        reasoning_evidence = {
            "object_id": spec.object_id,
            "frame_index": frame_index,
            "has_observation": observation is not None,
            "has_estimate": estimate is not None,
            "estimate_age_frames": estimate_age,
            "max_estimate_age_frames": self.max_estimate_age_frames,
            "representation_state": representation_state,
            "uncertainty": list(uncertainty),
            "provenance": provenance,
        }
        raw_reasoning = self._resolve_reasoning_payload(
            evidence=reasoning_evidence,
            force_invalid=(frame_index in set(spec.invalid_reasoning_frames)),
        )
        reasoning = self._normalize_reasoning(
            raw_reasoning,
            fallback_reason=f"object={spec.object_id}, frame={frame_index}",
        )

        if reasoning.state == "observed" and observation is None:
            reasoning = ReasoningInterpretation(
                valid=False,
                state="unknown",
                explanation="invalid_agent_response: observation_not_available_for_claimed_observed_state",
                uncertainty=("invalid_agent_claim",),
                limitations=("agent_contract_violation",),
                confidence=0.0,
            )

        return ObjectStepState(
            object_id=spec.object_id,
            frame_index=frame_index,
            true_position=true_position,
            observation=observation,
            estimate=estimate,
            representation_state=representation_state,
            representation_reason=representation_reason,
            provenance=provenance,
            uncertainty=uncertainty,
            reasoning=reasoning,
        )

    def step(self) -> list[ObjectStepState] | None:
        if self.current_frame >= self.frame_count:
            return None
        states = [
            self._build_step_state(spec=spec, frame_index=self.current_frame)
            for spec in self.specs
        ]
        self.current_frame += 1
        return states


class SimulationRenderer:
    def __init__(self, *, width: int = 1280, height: int = 720) -> None:
        self.width = int(width)
        self.height = int(height)
        self.map_w = int(self.width * 0.68)
        self.panel_w = self.width - self.map_w
        self.world_min_x = -5.0
        self.world_max_x = 95.0
        self.world_min_y = -10.0
        self.world_max_y = 70.0

    def _to_pixel(self, position: Vec2) -> tuple[int, int]:
        normalized_x = (position.x - self.world_min_x) / (self.world_max_x - self.world_min_x)
        normalized_y = (position.y - self.world_min_y) / (self.world_max_y - self.world_min_y)
        px = int(max(0, min(self.map_w - 1, normalized_x * (self.map_w - 1))))
        py = int(max(0, min(self.height - 1, (1.0 - normalized_y) * (self.height - 1))))
        return px, py

    def _draw_grid(self, frame: np.ndarray) -> None:
        panel = frame[:, : self.map_w]
        panel[:] = (18, 20, 24)
        for x in range(0, self.map_w, 80):
            cv2.line(panel, (x, 0), (x, self.height), (40, 45, 55), 1)
        for y in range(0, self.height, 80):
            cv2.line(panel, (0, y), (self.map_w, y), (40, 45, 55), 1)
        cv2.rectangle(panel, (0, 0), (self.map_w - 1, self.height - 1), (80, 80, 80), 1)

    def _draw_estimate_marker(self, frame: np.ndarray, center: tuple[int, int], color: tuple[int, int, int]) -> None:
        cx, cy = center
        points = np.array(
            [[cx, cy - 7], [cx + 7, cy], [cx, cy + 7], [cx - 7, cy]],
            dtype=np.int32,
        )
        cv2.polylines(frame, [points], True, color, 2)

    def render(self, *, frame_index: int, step_states: list[ObjectStepState]) -> np.ndarray:
        frame = np.zeros((self.height, self.width, 3), dtype=np.uint8)
        self._draw_grid(frame)

        panel = frame[:, self.map_w :]
        panel[:] = (28, 30, 36)
        cv2.rectangle(panel, (0, 0), (self.panel_w - 1, self.height - 1), (90, 90, 90), 1)

        cv2.putText(
            panel,
            f"Frame {frame_index}",
            (18, 30),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.72,
            (230, 230, 230),
            2,
            cv2.LINE_AA,
        )
        cv2.putText(panel, "OBS=green  EST=yellow  UNK=red", (18, 55), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (210, 210, 210), 1, cv2.LINE_AA)

        y = 88
        for state in step_states:
            true_xy = self._to_pixel(state.true_position)
            cv2.circle(frame[:, : self.map_w], true_xy, 2, (160, 160, 160), -1)

            if state.representation_state == "observed" and state.observation is not None:
                obs_xy = self._to_pixel(state.observation.position)
                cv2.circle(frame[:, : self.map_w], obs_xy, 6, (70, 235, 70), -1)
                cv2.putText(frame[:, : self.map_w], f"{state.object_id}:OBS", (obs_xy[0] + 8, obs_xy[1] - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (70, 235, 70), 1, cv2.LINE_AA)
            elif state.representation_state == "estimated" and state.estimate is not None:
                est_xy = self._to_pixel(state.estimate.position)
                self._draw_estimate_marker(frame[:, : self.map_w], est_xy, (0, 230, 230))
                cv2.putText(frame[:, : self.map_w], f"{state.object_id}:EST", (est_xy[0] + 8, est_xy[1] - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (0, 230, 230), 1, cv2.LINE_AA)
            else:
                x0, y0 = true_xy
                cv2.line(frame[:, : self.map_w], (x0 - 6, y0 - 6), (x0 + 6, y0 + 6), (40, 60, 255), 2)
                cv2.line(frame[:, : self.map_w], (x0 - 6, y0 + 6), (x0 + 6, y0 - 6), (40, 60, 255), 2)
                cv2.putText(frame[:, : self.map_w], f"{state.object_id}:UNK", (x0 + 8, y0 - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (40, 60, 255), 1, cv2.LINE_AA)

            cv2.putText(panel, f"{state.object_id}  state={state.representation_state.upper()}", (18, y), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (235, 235, 235), 1, cv2.LINE_AA)
            y += 20
            cv2.putText(panel, f"reasoning={state.reasoning.state} conf={state.reasoning.confidence:.2f}", (18, y), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (220, 220, 220), 1, cv2.LINE_AA)
            y += 18
            cv2.putText(panel, f"uncertainty={','.join(state.uncertainty)}", (18, y), cv2.FONT_HERSHEY_SIMPLEX, 0.40, (185, 185, 185), 1, cv2.LINE_AA)
            y += 18
            explanation = state.reasoning.explanation
            short_explanation = explanation[:54] + ("..." if len(explanation) > 54 else "")
            cv2.putText(panel, short_explanation, (18, y), cv2.FONT_HERSHEY_SIMPLEX, 0.38, (170, 170, 170), 1, cv2.LINE_AA)
            y += 26

        return frame


def build_default_specs() -> list[ObjectSpec]:
    return [
        ObjectSpec(
            object_id="obj-A",
            initial_position=Vec2(6.0, 8.0),
            velocity=Vec2(0.82, 0.46),
            occlusion_windows=((40, 64), (125, 134)),
            invalid_reasoning_frames=(50,),
        ),
        ObjectSpec(
            object_id="obj-B",
            initial_position=Vec2(14.0, 56.0),
            velocity=Vec2(0.58, -0.44),
            occlusion_windows=((18, 28), (92, 113)),
            invalid_reasoning_frames=(),
        ),
    ]


def run_simulation(
    *,
    frame_count: int,
    fps: int,
    display: bool,
    output_video_path: Path | None,
    reasoning_mode: str = "mock",
    allow_paid_provider_requests: bool = False,
    llm_model: str = DEFAULT_SIM_LLM_REASONING_MODEL,
    llm_timeout_seconds: float = DEFAULT_SIM_LLM_TIMEOUT_SECONDS,
    llm_max_calls: int = DEFAULT_SIM_LLM_MAX_CALLS,
) -> dict[str, Any]:
    engine = HybridSimulationEngine(
        specs=build_default_specs(),
        frame_count=frame_count,
        max_estimate_age_frames=16,
        reasoning_mode=reasoning_mode,
        allow_paid_provider_requests=allow_paid_provider_requests,
        llm_model=llm_model,
        llm_timeout_seconds=llm_timeout_seconds,
        llm_max_calls=llm_max_calls,
    )
    renderer = SimulationRenderer()

    video_writer: cv2.VideoWriter | None = None
    if output_video_path is not None:
        output_video_path.parent.mkdir(parents=True, exist_ok=True)
        video_writer = cv2.VideoWriter(
            str(output_video_path),
            cv2.VideoWriter_fourcc(*"mp4v"),
            float(max(1, fps)),
            (renderer.width, renderer.height),
        )

    state_counts = {"observed": 0, "estimated": 0, "unknown": 0}
    invalid_reasoning_count = 0

    window_name = "Hybrid Deterministic Prediction + Reasoning Simulation"
    if display:
        cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)

    frame_index = 0
    while True:
        step_states = engine.step()
        if step_states is None:
            break

        for state in step_states:
            state_counts[state.representation_state] += 1
            if not state.reasoning.valid:
                invalid_reasoning_count += 1

        frame = renderer.render(frame_index=frame_index, step_states=step_states)

        if video_writer is not None:
            video_writer.write(frame)

        if display:
            cv2.imshow(window_name, frame)
            wait_ms = max(1, int(round(1000.0 / float(max(1, fps)))))
            key = cv2.waitKey(wait_ms)
            if key in {27, ord("q"), ord("Q")}:
                break

        frame_index += 1

    if video_writer is not None:
        video_writer.release()
    if display:
        cv2.destroyAllWindows()

    return {
        "frames_executed": frame_index,
        "representation_counts": state_counts,
        "invalid_reasoning_count": invalid_reasoning_count,
        "reasoning_runtime": engine.reasoning_runtime_summary(),
        "output_video_path": str(output_video_path) if output_video_path is not None else None,
    }


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Dynamic synthetic hybrid deterministic prediction + reasoning simulation with temporary observation gaps."
    )
    parser.add_argument("--frames", type=int, default=180, help="Number of simulation frames.")
    parser.add_argument("--fps", type=int, default=15, help="Playback FPS for display and optional video output.")
    parser.add_argument("--headless", action="store_true", help="Disable GUI display and run off-screen.")
    parser.add_argument(
        "--reasoning-mode",
        choices=("mock", "llm"),
        default="mock",
        help="Reasoning backend: mock (offline) or llm (shared provider path).",
    )
    parser.add_argument(
        "--llm-model",
        default=DEFAULT_SIM_LLM_REASONING_MODEL,
        help="Model used when --reasoning-mode llm (default: Gemini Flash Lite experimental).",
    )
    parser.add_argument(
        "--llm-timeout-seconds",
        type=float,
        default=DEFAULT_SIM_LLM_TIMEOUT_SECONDS,
        help="Provider timeout in seconds for each LLM reasoning request.",
    )
    parser.add_argument(
        "--llm-max-calls",
        type=int,
        default=DEFAULT_SIM_LLM_MAX_CALLS,
        help="Maximum number of LLM calls per run before fallback to mock reasoning.",
    )
    parser.add_argument(
        "--allow-paid-provider-requests",
        action="store_true",
        help="Explicit approval gate required before any paid provider request is made in llm mode.",
    )
    parser.add_argument(
        "--output-video",
        type=Path,
        default=None,
        help="Optional MP4 output path for the rendered simulation.",
    )
    return parser.parse_args()


def main() -> int:
    args = _parse_args()
    summary = run_simulation(
        frame_count=max(1, int(args.frames)),
        fps=max(1, int(args.fps)),
        display=not bool(args.headless),
        output_video_path=args.output_video,
        reasoning_mode=str(args.reasoning_mode),
        allow_paid_provider_requests=bool(args.allow_paid_provider_requests),
        llm_model=str(args.llm_model),
        llm_timeout_seconds=float(args.llm_timeout_seconds),
        llm_max_calls=max(1, int(args.llm_max_calls)),
    )
    print(summary)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())