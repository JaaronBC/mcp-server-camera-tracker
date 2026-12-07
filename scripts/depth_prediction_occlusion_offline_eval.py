from __future__ import annotations

import json
import math
import sys
import tempfile
import time
from collections import deque
from copy import deepcopy
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from camera_tracker.core.config import resolve_captures_dir, resolve_depth_models_dir
from camera_tracker.dashboard.rendering import (
    _collect_prediction_radar_overlays,
    build_synthetic_horizontal_projection_entries,
    compute_relative_horizontal_distance,
)
from camera_tracker.perception.model_depth_runtime import (
    ModelDepthRuntime,
    sample_model_depth_median_from_bbox,
)
from camera_tracker.perception.tracking_types import GroundPosition, PixelPosition, RadarTrackSnapshot
from scripts.tracking_prediction_accuracy_eval import (
    AcceleratedPixelFixture,
    LinearGroundFixture,
    LinearPixelFixture,
    _build_unit_separated_aggregate_error,
    _evaluate_accelerated_pixel_fixture,
    _evaluate_contract_checks,
    _evaluate_engine_rejection_cases,
    _evaluate_linear_ground_fixture,
    _evaluate_linear_pixel_fixture,
)

CAPTURES_DIR = resolve_captures_dir(Path(__file__))
DEFAULT_DEPTH_MODEL_PATH = resolve_depth_models_dir(Path(__file__)) / "yolo26n-depth.pt"


@dataclass(frozen=True, slots=True)
class DepthScenario:
    scenario_id: str
    frame_code: int
    expected: str


def _iso_utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _collect_depth_measurement(
    runtime: ModelDepthRuntime,
    *,
    frame_reference: str,
    frame_timestamp: float,
    frame: np.ndarray,
    detection_snapshots: list[dict[str, Any]] | None = None,
    timeout_seconds: float = 1.0,
) -> tuple[Any | None, dict[str, Any]]:
    deadline = time.time() + max(0.1, float(timeout_seconds))

    submit_reason: str | None = None
    while time.time() < deadline:
        submit_result = runtime.maybe_submit_frame(
            frame_reference=frame_reference,
            frame_timestamp=frame_timestamp,
            frame=frame,
            detection_snapshots=detection_snapshots,
            now=time.time(),
        )
        if bool(submit_result.get("submitted", False)):
            submit_reason = None
            break
        submit_reason = str(submit_result.get("reason")) if submit_result.get("reason") is not None else None
        if submit_reason not in {"model_depth_busy", "model_depth_throttled"}:
            return None, {"available": False, "reason": submit_reason or "model_depth_submit_failed"}
        time.sleep(0.01)

    if submit_reason is not None and time.time() >= deadline:
        return None, {
            "available": False,
            "reason": "model_depth_submit_timeout",
            "submit_reason": submit_reason,
        }

    while time.time() < deadline:
        measurement, meta = runtime.pop_measurement_for_frame(
            frame_reference=frame_reference,
            now=time.time(),
        )
        reason = meta.get("reason") if isinstance(meta, dict) else None
        if measurement is not None:
            return measurement, meta if isinstance(meta, dict) else {"available": True, "reason": None}
        if reason in {
            "model_depth_unavailable_for_frame",
            "model_depth_unavailable_historical",
            "model_depth_busy",
            None,
        }:
            time.sleep(0.01)
            continue
        return None, meta if isinstance(meta, dict) else {"available": False, "reason": "model_depth_unknown_error"}

    return None, {"available": False, "reason": "model_depth_collection_timeout"}


def _synthetic_depth_infer(frame: np.ndarray, _device: str) -> np.ndarray:
    code = int(frame[0, 0, 0])
    if code == 10:
        depth_map = np.full((32, 32), 1.5, dtype=np.float32)
        depth_map[8:24, 8:24] = 3.0
        return depth_map
    if code == 20:
        return np.full((32, 32), np.nan, dtype=np.float32)
    if code == 30:
        return np.zeros((32, 32), dtype=np.float32)
    return np.full((32, 32), 2.0, dtype=np.float32)


def evaluate_depth_runtime_scenarios(*, device_preference: str = "cpu") -> dict[str, Any]:
    runtime = ModelDepthRuntime(
        enabled=True,
        model_path=DEFAULT_DEPTH_MODEL_PATH,
        target_hz=240.0,
        max_frame_age_seconds=2.0,
        min_finite_ratio=0.95,
        min_positive_ratio=0.95,
        device_preference=device_preference,
        infer_fn=_synthetic_depth_infer,
    )

    scenarios = [
        DepthScenario("valid_depth", 10, "available"),
        DepthScenario("invalid_finite_ratio", 20, "model_depth_invalid_finite_ratio"),
        DepthScenario("invalid_positive_ratio", 30, "model_depth_invalid_positive_ratio"),
    ]

    results: list[dict[str, Any]] = []
    try:
        for index, scenario in enumerate(scenarios):
            frame = np.zeros((32, 32, 3), dtype=np.uint8)
            frame[0, 0, 0] = scenario.frame_code
            frame_reference = f"depth-scenario-{index}-{scenario.scenario_id}"
            detection_snapshots = [
                {
                    "track_id": "track-depth",
                    "detection_id": f"det-depth-{index}",
                    "pixel_bbox": {"x1": 8.0, "y1": 8.0, "x2": 24.0, "y2": 24.0},
                    "detection_reference": f"dref-{index}",
                    "app_identity_id": "identity-depth",
                    "timestamp": float(index),
                }
            ]

            measurement, meta = _collect_depth_measurement(
                runtime,
                frame_reference=frame_reference,
                frame_timestamp=time.time(),
                frame=frame,
                detection_snapshots=detection_snapshots,
            )

            if measurement is None:
                results.append(
                    {
                        "scenario_id": scenario.scenario_id,
                        "status": "unavailable",
                        "expected": scenario.expected,
                        "actual_reason": meta.get("reason") if isinstance(meta, dict) else "unknown",
                    }
                )
                continue

            sampled = sample_model_depth_median_from_bbox(
                measurement.depth_map,
                x1=8.0,
                y1=8.0,
                x2=24.0,
                y2=24.0,
                margin_ratio=0.15,
            )
            expected_depth = 3.0
            results.append(
                {
                    "scenario_id": scenario.scenario_id,
                    "status": "available",
                    "expected": scenario.expected,
                    "device": measurement.device,
                    "sampled_depth_value": sampled,
                    "expected_depth_value": expected_depth,
                    "abs_error": (None if sampled is None else abs(float(sampled) - expected_depth)),
                    "inference_latency_ms": measurement.inference_latency_ms,
                    "finite_ratio": measurement.finite_ratio,
                    "positive_ratio": measurement.positive_ratio,
                    "quality_flags": list(measurement.quality_flags),
                }
            )

        unavailable_measurement, unavailable_meta = runtime.pop_measurement_for_frame(
            frame_reference="never-submitted",
            now=time.time(),
        )
        results.append(
            {
                "scenario_id": "missing_observation_depth",
                "status": "unavailable" if unavailable_measurement is None else "available",
                "expected": "model_depth_unavailable_for_frame",
                "actual_reason": unavailable_meta.get("reason") if isinstance(unavailable_meta, dict) else "unknown",
            }
        )
    finally:
        runtime.shutdown()

    summary = {
        "available_count": sum(1 for item in results if item.get("status") == "available"),
        "unavailable_count": sum(1 for item in results if item.get("status") == "unavailable"),
        "invalid_count": sum(
            1
            for item in results
            if item.get("actual_reason") in {"model_depth_invalid_finite_ratio", "model_depth_invalid_positive_ratio"}
        ),
    }
    return {
        "runtime": {
            "model_path": str(DEFAULT_DEPTH_MODEL_PATH),
            "device_preference": device_preference,
            "requested_reuse": "YOLO26n-depth runtime",
        },
        "scenarios": results,
        "summary": summary,
    }


def evaluate_horizontal_projection_scenarios() -> dict[str, Any]:
    fixtures = [
        {
            "label": "elevation_change_30deg",
            "anchor_x": 0.0,
            "anchor_z": 1.0,
            "radial_distance": 6.0,
            "elevation_degrees": 30.0,
            "coordinate_unit": "relative_uncalibrated_units",
        },
        {
            "label": "elevation_change_60deg",
            "anchor_x": 1.5,
            "anchor_z": 2.0,
            "radial_distance": 6.0,
            "elevation_degrees": 60.0,
            "coordinate_unit": "relative_uncalibrated_units",
        },
        {
            "label": "invalid_unit_case",
            "anchor_x": 0.0,
            "anchor_z": 0.0,
            "radial_distance": 4.0,
            "elevation_degrees": 20.0,
            "coordinate_unit": "meters",
        },
    ]

    accepted, rejected = build_synthetic_horizontal_projection_entries(
        fixtures=fixtures,
        mapping_mode="relative_image_plane",
    )
    _, incompatible_mode_rejected = build_synthetic_horizontal_projection_entries(
        fixtures=fixtures[:1],
        mapping_mode="calibrated_ground_plane",
    )

    comparisons: list[dict[str, Any]] = []
    for entry in accepted:
        expected_horizontal = compute_relative_horizontal_distance(
            radial_distance=float(entry["radial_distance"]),
            elevation_degrees=float(entry["elevation_degrees"]),
        )
        raw_error = abs(float(entry["radial_distance"]) - expected_horizontal)
        projected_error = abs(float(entry["horizontal_distance"]) - expected_horizontal)
        comparisons.append(
            {
                "label": entry["label"],
                "unit": entry["unit"],
                "raw_radial_error": raw_error,
                "projected_horizontal_error": projected_error,
            }
        )

    return {
        "accepted_entries": accepted,
        "rejected_entries": rejected,
        "incompatible_mode_rejections": incompatible_mode_rejected,
        "comparisons": comparisons,
    }


def evaluate_prediction_baseline() -> dict[str, Any]:
    with tempfile.TemporaryDirectory() as temp_dir:
        root = Path(temp_dir)
        fixture_results = [
            _evaluate_linear_pixel_fixture(
                root,
                LinearPixelFixture(
                    fixture_id="constant_horizontal_motion",
                    description="Constant horizontal pixel motion with zero vertical change.",
                    t1=1000.0,
                    t2=1001.0,
                    x1=10.0,
                    y1=20.0,
                    x2=20.0,
                    y2=20.0,
                    now=1001.2,
                    horizon_seconds=0.5,
                ),
            ),
            _evaluate_linear_ground_fixture(
                root,
                LinearGroundFixture(
                    fixture_id="stationary_object_metric",
                    description="Stationary object in calibrated metric coordinates.",
                    unit="meters",
                    t1=2000.0,
                    t2=2001.0,
                    x1=3.0,
                    z1=4.0,
                    x2=3.0,
                    z2=4.0,
                    now=2001.2,
                    horizon_seconds=0.5,
                ),
            ),
            _evaluate_accelerated_pixel_fixture(
                root,
                AcceleratedPixelFixture(
                    fixture_id="non_linear_bias_reference",
                    description="Acceleration-induced bias reference for constant-velocity baseline.",
                    t1=0.0,
                    t2=1.0,
                    x0=0.0,
                    y0=0.0,
                    vx0=8.0,
                    vy0=2.0,
                    ax=4.0,
                    ay=-2.0,
                    now=1.2,
                    horizon_seconds=0.5,
                ),
            ),
        ]
        engine_rejections = _evaluate_engine_rejection_cases(root)

    return {
        "fixture_results": fixture_results,
        "aggregate_error": _build_unit_separated_aggregate_error(fixture_results),
        "contract_checks": _evaluate_contract_checks(),
        "engine_rejection_checks": engine_rejections,
    }


def evaluate_visualization_consistency() -> dict[str, Any]:
    now = 1000.0
    tracks = {
        "track-1": RadarTrackSnapshot(
            track_id="track-1",
            timestamp=now,
            pixel_position=PixelPosition(x=100.0, y=80.0),
            ground_position=GroundPosition(x=2.0, z=3.0),
            ground_coordinate_unit="meters",
            position_kind="calibrated_ground_plane",
            quality_flags=["position_kind:calibrated_ground_plane"],
            confidence=0.95,
            relative_depth=0.2,
        )
    }
    tracks_before = {key: value.to_dict() for key, value in tracks.items()}

    evidence = {
        "identity-1": {
            "classification": "occlusion_candidate",
            "source_yolo_track_id": "track-1",
            "predicted_for_timestamp": now + 0.4,
            "source_estimated_at": now,
            "expires_at": now + 1.0,
            "coordinate_system": "calibrated_ground_plane",
            "coordinate_unit": "meters",
            "estimated_ground_position": {"x": 2.3, "z": 3.4, "unit": "meters"},
            "uncertainty": ["brief_occlusion"],
        }
    }
    evidence_before = deepcopy(evidence)

    overlays = _collect_prediction_radar_overlays(
        tracks=tracks,
        trails={"track-1": deque([(2.0, 3.0)], maxlen=10)},
        prediction_evidence_by_identity=evidence,
        now=now + 0.1,
        mapping_mode="calibrated_ground_plane",
        calibration_status="loaded",
    )

    separation_verified = False
    if overlays:
        first = overlays[0]
        separation_verified = first.get("confirmed_point") != first.get("estimated_point")

    return {
        "overlay_count": len(overlays),
        "separation_verified": separation_verified,
        "confirmed_tracks_mutated": ({key: value.to_dict() for key, value in tracks.items()} != tracks_before),
        "evidence_mutated": (evidence != evidence_before),
        "classification_policy": "estimates_remain_advisory_not_confirmed_measurements",
    }


def _build_missing_data_summary(
    *,
    depth_report: dict[str, Any],
    baseline_report: dict[str, Any],
    projection_report: dict[str, Any],
) -> dict[str, Any]:
    depth_scenarios = depth_report.get("scenarios", []) if isinstance(depth_report.get("scenarios"), list) else []
    engine_rejections = (
        baseline_report.get("engine_rejection_checks", [])
        if isinstance(baseline_report.get("engine_rejection_checks"), list)
        else []
    )
    projection_rejections = (
        projection_report.get("rejected_entries", [])
        if isinstance(projection_report.get("rejected_entries"), list)
        else []
    )

    return {
        "depth_unavailable_count": sum(
            1
            for item in depth_scenarios
            if item.get("actual_reason") in {
                "model_depth_unavailable_for_frame",
                "model_depth_collection_timeout",
            }
        ),
        "depth_invalid_count": sum(
            1
            for item in depth_scenarios
            if item.get("actual_reason") in {
                "model_depth_invalid_finite_ratio",
                "model_depth_invalid_positive_ratio",
            }
        ),
        "prediction_missing_observation_rejections": sum(
            1
            for item in engine_rejections
            if item.get("case") == "insufficient_history"
        ),
        "incompatible_coordinate_unit_rejections": sum(
            1 for item in projection_rejections if item.get("reason") == "incompatible_coordinate_unit"
        ),
    }


def _build_uncertainty_summary(baseline_report: dict[str, Any]) -> dict[str, Any]:
    fixture_results = baseline_report.get("fixture_results", []) if isinstance(baseline_report.get("fixture_results"), list) else []
    contract_checks = baseline_report.get("contract_checks", []) if isinstance(baseline_report.get("contract_checks"), list) else []

    accepted = [item for item in fixture_results if item.get("status") == "accepted"]
    accepted_with_uncertainty = 0
    for item in accepted:
        proposal = item.get("proposal") if isinstance(item.get("proposal"), dict) else {}
        uncertainty = proposal.get("uncertainty") if isinstance(proposal.get("uncertainty"), list) else []
        if uncertainty:
            accepted_with_uncertainty += 1

    uncertainty_contract_enforced = False
    for check in contract_checks:
        if check.get("check") != "uncertainty_required":
            continue
        errors = check.get("errors") if isinstance(check.get("errors"), list) else []
        if (check.get("actual_valid") is False) and ("missing_uncertainty" in errors):
            uncertainty_contract_enforced = True

    return {
        "accepted_prediction_count": len(accepted),
        "accepted_with_uncertainty_count": accepted_with_uncertainty,
        "uncertainty_contract_enforced": uncertainty_contract_enforced,
    }


def _build_markdown_report(payload: dict[str, Any]) -> str:
    lines: list[str] = []
    lines.append("# Depth-Aware Prediction and Occlusion Offline Comparative Evaluation")
    lines.append("")
    lines.append(f"- Generated at: `{payload.get('generated_at')}`")
    lines.append(f"- Artifact root: `{payload.get('artifact_root')}`")
    lines.append("- Scope: offline synthetic fixtures only (no live counter-UAS runtime modifications)")
    lines.append("")

    aggregate = payload.get("prediction_baseline", {}).get("aggregate_error", {})
    lines.append("## Prediction Error by Coordinate Unit")
    lines.append("")
    lines.append(f"- Cross-unit aggregation status: `{aggregate.get('cross_unit_aggregate', {}).get('status')}`")
    by_unit = aggregate.get("by_unit", {}) if isinstance(aggregate.get("by_unit"), dict) else {}
    for unit in sorted(by_unit.keys()):
        metrics = by_unit.get(unit, {})
        lines.append(
            f"- Unit `{unit}`: count=`{metrics.get('accepted_fixture_count')}`, "
            f"max_l2=`{metrics.get('max_l2_error')}`, mean_l2=`{metrics.get('mean_l2_error')}`"
        )
    lines.append("")

    lines.append("## Missing Data and Invalid Data Handling")
    lines.append("")
    missing = payload.get("missing_data_handling", {})
    for key in [
        "depth_unavailable_count",
        "depth_invalid_count",
        "prediction_missing_observation_rejections",
        "incompatible_coordinate_unit_rejections",
    ]:
        lines.append(f"- {key}: `{missing.get(key)}`")
    lines.append("")

    lines.append("## Uncertainty and Estimate/Confirmed Separation")
    lines.append("")
    uncertainty = payload.get("uncertainty", {})
    for key in [
        "accepted_prediction_count",
        "accepted_with_uncertainty_count",
        "uncertainty_contract_enforced",
    ]:
        lines.append(f"- {key}: `{uncertainty.get(key)}`")
    viz = payload.get("visualization_consistency", {})
    lines.append(f"- visualization_separation_verified: `{viz.get('separation_verified')}`")
    lines.append(f"- confirmed_tracks_mutated: `{viz.get('confirmed_tracks_mutated')}`")
    lines.append(f"- evidence_mutated: `{viz.get('evidence_mutated')}`")
    lines.append("")

    lines.append("## Scenario Coverage")
    lines.append("")
    for item in payload.get("scenario_coverage", []):
        lines.append(f"- {item}")

    return "\n".join(lines)


def run_offline_evaluation() -> dict[str, Any]:
    baseline_report = evaluate_prediction_baseline()
    projection_report = evaluate_horizontal_projection_scenarios()
    depth_report = evaluate_depth_runtime_scenarios(device_preference="cpu")
    visualization_report = evaluate_visualization_consistency()

    missing_data_handling = _build_missing_data_summary(
        depth_report=depth_report,
        baseline_report=baseline_report,
        projection_report=projection_report,
    )
    uncertainty = _build_uncertainty_summary(baseline_report)

    return {
        "generated_at": _iso_utc_now(),
        "evaluation_mode": "offline_synthetic_only",
        "isolation": {
            "live_counter_uas_tracking_modified": False,
            "operational_trajectory_prediction_modified": False,
            "occlusion_recovery_runtime_modified": False,
            "identity_reassociation_modified": False,
            "threat_assessment_modified": False,
            "external_llm_calls_required": False,
        },
        "reused_components": {
            "depth_runtime": "camera_tracker.perception.model_depth_runtime.ModelDepthRuntime",
            "horizontal_projection": "camera_tracker.dashboard.rendering.build_synthetic_horizontal_projection_entries",
            "prediction_baseline_harness": "scripts.tracking_prediction_accuracy_eval",
            "prediction_visualization": "camera_tracker.dashboard.rendering._collect_prediction_radar_overlays",
        },
        "scenario_coverage": [
            "constant_horizontal_motion",
            "changing_elevation",
            "stationary_objects",
            "simulated_missing_observations",
            "invalid_or_unavailable_depth",
            "incompatible_coordinate_units",
        ],
        "prediction_baseline": baseline_report,
        "horizontal_projection": projection_report,
        "depth_runtime": depth_report,
        "visualization_consistency": visualization_report,
        "missing_data_handling": missing_data_handling,
        "uncertainty": uncertainty,
    }


def main() -> None:
    timestamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    artifact_root = CAPTURES_DIR / "experiments" / f"depth_prediction_occlusion_offline_eval_{timestamp}"
    artifact_root.mkdir(parents=True, exist_ok=True)

    payload = run_offline_evaluation()
    payload["artifact_root"] = str(artifact_root.resolve())

    json_path = artifact_root / "depth_prediction_occlusion_offline_eval.json"
    json_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    markdown_path = artifact_root / "depth_prediction_occlusion_offline_eval.md"
    markdown_path.write_text(_build_markdown_report(payload), encoding="utf-8")

    print(
        json.dumps(
            {
                "status": "ok",
                "artifact_root": str(artifact_root.resolve()),
                "json_report": str(json_path.resolve()),
                "markdown_report": str(markdown_path.resolve()),
                "scenario_coverage": payload.get("scenario_coverage", []),
                "missing_data_handling": payload.get("missing_data_handling", {}),
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()