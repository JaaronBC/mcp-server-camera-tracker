from __future__ import annotations

from collections import deque
from typing import Any

from camera_tracker.perception.calibration import GroundPlaneCalibration, map_image_to_ground
from camera_tracker.perception.geometry import image_to_relative_ground
from camera_tracker.core.contracts import BoundingBox, DetectionCandidate
from camera_tracker.agents.observation.observation_types import Observation
from camera_tracker.perception.tracking_types import GroundPosition, PixelPosition, RadarTrackSnapshot
from camera_tracker.perception.runtime_support import (
    build_tracking_detection_id,
    build_tracking_detection_reference,
    estimate_relative_depth_from_image_geometry,
    normalize_position_metadata,
)
from camera_tracker.perception.model_depth_runtime import ModelDepthFrameMeasurement, sample_model_depth_median_from_bbox


def _bbox_iou(a: dict[str, float], b: dict[str, float]) -> float:
    ax1 = float(a["x1"])
    ay1 = float(a["y1"])
    ax2 = float(a["x2"])
    ay2 = float(a["y2"])
    bx1 = float(b["x1"])
    by1 = float(b["y1"])
    bx2 = float(b["x2"])
    by2 = float(b["y2"])

    inter_x1 = max(ax1, bx1)
    inter_y1 = max(ay1, by1)
    inter_x2 = min(ax2, bx2)
    inter_y2 = min(ay2, by2)

    inter_w = max(0.0, inter_x2 - inter_x1)
    inter_h = max(0.0, inter_y2 - inter_y1)
    inter_area = inter_w * inter_h
    if inter_area <= 0.0:
        return 0.0

    area_a = max(0.0, (ax2 - ax1)) * max(0.0, (ay2 - ay1))
    area_b = max(0.0, (bx2 - bx1)) * max(0.0, (by2 - by1))
    denominator = area_a + area_b - inter_area
    if denominator <= 0.0:
        return 0.0
    return inter_area / denominator


def build_tracking_frame_outputs(
    *,
    boxes: Any,
    model_names: dict[int, str],
    now: float,
    frame_shape: tuple[int, ...],
    calibration: GroundPlaneCalibration | None,
    track_trails: dict[str, deque[tuple[float, float]]],
    max_ground_x: float,
    max_ground_z: float,
    frame_reference: str | None = None,
    model_depth_measurement: ModelDepthFrameMeasurement | None = None,
    model_depth_freshness_seconds: float | None = None,
    model_depth_sample_margin_ratio: float = 0.15,
    model_depth_historical_min_iou: float = 0.6,
    enable_relative_depth_estimation: bool = True,
    prefer_model_depth_for_ground_estimation: bool = False,
    model_depth_display_max: float = 8.0,
) -> tuple[dict[str, RadarTrackSnapshot], list[dict], list[DetectionCandidate], list[str]]:
    tracks: dict[str, RadarTrackSnapshot] = {}
    detections_for_file: list[dict] = []
    tracking_candidates: list[DetectionCandidate] = []
    selected_event_reasons: list[str] = []

    if boxes is None or boxes.id is None:
        return tracks, detections_for_file, tracking_candidates, selected_event_reasons

    coordinates = boxes.xyxy.cpu().tolist()
    track_ids = boxes.id.int().cpu().tolist()
    classes = boxes.cls.int().cpu().tolist()
    confidences = boxes.conf.cpu().tolist()

    frame_height, frame_width = frame_shape[:2]

    for detection_index, (bbox, track_id, cls_idx, confidence) in enumerate(zip(
        coordinates,
        track_ids,
        classes,
        confidences,
    )):
        x1, y1, x2, y2 = bbox
        center_x = (x1 + x2) / 2.0
        center_y = y2
        relative_depth = None
        if enable_relative_depth_estimation:
            relative_depth = estimate_relative_depth_from_image_geometry(
                x1,
                y1,
                x2,
                y2,
                frame_width,
                frame_height,
            )
        quality_flags: list[str] = []
        position_kind = "relative_ground_estimate"
        ground_unit = "relative_units"

        if calibration is not None:
            try:
                ground_x, ground_z = map_image_to_ground(
                    calibration.matrix,
                    center_x,
                    center_y,
                )
                position_kind = "calibrated_ground_plane"
                ground_unit = calibration.unit
                quality_flags.append("ground_plane_homography")

                if (
                    ground_x < -max_ground_x
                    or ground_x > max_ground_x
                    or ground_z < 0.0
                    or ground_z > max_ground_z
                ):
                    ground_x, image_based_ground_z = image_to_relative_ground(
                        center_x,
                        center_y,
                        frame_width,
                        frame_height,
                        max_ground_x,
                        max_ground_z,
                    )
                    if relative_depth is not None:
                        ground_z = relative_depth * max_ground_z
                        quality_flags.append("estimated_ground_from_relative_depth")
                    else:
                        ground_z = image_based_ground_z
                    position_kind = "relative_ground_estimate"
                    ground_unit = "relative_units"
                    quality_flags.append("calibration_projection_out_of_bounds")
                    quality_flags.append("estimated_ground_from_image")
            except Exception:
                ground_x, ground_z = image_to_relative_ground(
                    center_x,
                    center_y,
                    frame_width,
                    frame_height,
                    max_ground_x,
                    max_ground_z,
                )
                quality_flags.append("calibration_projection_failed")
                quality_flags.append("estimated_ground_from_image")
        else:
            ground_x, image_based_ground_z = image_to_relative_ground(
                center_x,
                center_y,
                frame_width,
                frame_height,
                max_ground_x,
                max_ground_z,
            )
            if relative_depth is not None:
                ground_z = relative_depth * max_ground_z
                quality_flags.append("estimated_ground_from_relative_depth")
            else:
                ground_z = image_based_ground_z
            quality_flags.append("estimated_ground_from_image")

        position_kind, ground_unit, quality_flags = normalize_position_metadata(
            position_kind=position_kind,
            ground_coordinate_unit=ground_unit,
            quality_flags=quality_flags,
        )

        track_key = str(track_id)
        detection_id = build_tracking_detection_id(track_key)
        detection_reference = build_tracking_detection_reference(
            frame_timestamp=now,
            detection_index=detection_index,
            detection_id=detection_id,
            yolo_track_id=track_key,
        )

        model_depth_metadata: dict[str, Any] | None = None
        depth_sample_bbox = {
            "x1": float(x1),
            "y1": float(y1),
            "x2": float(x2),
            "y2": float(y2),
        }
        model_depth_association_mode: str | None = None
        model_depth_association_iou: float | None = None
        if (
            model_depth_measurement is not None
            and frame_reference is not None
            and model_depth_measurement.frame_reference == frame_reference
        ):
            model_depth_association_mode = "same_frame"
        elif model_depth_measurement is not None:
            snapshots = (
                model_depth_measurement.detection_snapshots
                if isinstance(model_depth_measurement.detection_snapshots, list)
                else []
            )
            best_snapshot_bbox: dict[str, float] | None = None
            best_snapshot_iou = 0.0
            for snapshot in snapshots:
                if not isinstance(snapshot, dict):
                    continue
                if str(snapshot.get("track_id", "")) != track_key:
                    continue
                snapshot_bbox = snapshot.get("pixel_bbox")
                if not isinstance(snapshot_bbox, dict):
                    continue
                if not all(
                    isinstance(snapshot_bbox.get(coord), (int, float))
                    for coord in ("x1", "y1", "x2", "y2")
                ):
                    continue
                normalized_snapshot_bbox = {
                    "x1": float(snapshot_bbox["x1"]),
                    "y1": float(snapshot_bbox["y1"]),
                    "x2": float(snapshot_bbox["x2"]),
                    "y2": float(snapshot_bbox["y2"]),
                }
                overlap = _bbox_iou(depth_sample_bbox, normalized_snapshot_bbox)
                if overlap > best_snapshot_iou:
                    best_snapshot_iou = overlap
                    best_snapshot_bbox = normalized_snapshot_bbox

            if best_snapshot_bbox is not None and best_snapshot_iou >= max(0.0, min(1.0, model_depth_historical_min_iou)):
                depth_sample_bbox = best_snapshot_bbox
                model_depth_association_mode = "historical_track_id_iou"
                model_depth_association_iou = float(best_snapshot_iou)

        if model_depth_measurement is not None and model_depth_association_mode is not None:
            sampled_model_depth = sample_model_depth_median_from_bbox(
                model_depth_measurement.depth_map,
                x1=depth_sample_bbox["x1"],
                y1=depth_sample_bbox["y1"],
                x2=depth_sample_bbox["x2"],
                y2=depth_sample_bbox["y2"],
                margin_ratio=model_depth_sample_margin_ratio,
            )
            if sampled_model_depth is not None:
                model_depth_metadata = {
                    "value": float(sampled_model_depth),
                    "provenance": model_depth_measurement.provenance,
                    "frame_reference": model_depth_measurement.frame_reference,
                    "frame_timestamp": float(model_depth_measurement.frame_timestamp),
                    "produced_at": float(model_depth_measurement.produced_at),
                    "freshness_seconds": (
                        None
                        if model_depth_freshness_seconds is None
                        else float(model_depth_freshness_seconds)
                    ),
                    "device": model_depth_measurement.device,
                    "requested_device": model_depth_measurement.requested_device,
                    "device_fallback_reason": model_depth_measurement.device_fallback_reason,
                    "inference_latency_ms": float(model_depth_measurement.inference_latency_ms),
                    "finite_ratio": float(model_depth_measurement.finite_ratio),
                    "positive_ratio": float(model_depth_measurement.positive_ratio),
                    "quality_flags": list(model_depth_measurement.quality_flags),
                    "association_mode": model_depth_association_mode,
                    "association_iou": model_depth_association_iou,
                    "target_frame_reference": frame_reference,
                }
                quality_flags.append("model_depth_available")
                if model_depth_association_mode == "historical_track_id_iou":
                    quality_flags.append("model_depth_historical_association")
            else:
                quality_flags.append("model_depth_sampling_unavailable")
        elif model_depth_measurement is not None:
            quality_flags.append("model_depth_historical_association_unavailable")

        if prefer_model_depth_for_ground_estimation:
            bounded_display_max = max(0.001, float(model_depth_display_max))
            model_depth_value = (
                float(model_depth_metadata.get("value"))
                if isinstance(model_depth_metadata, dict)
                and isinstance(model_depth_metadata.get("value"), (int, float))
                else None
            )
            if model_depth_value is not None:
                depth_ratio = max(0.0, min(model_depth_value / bounded_display_max, 1.0))
                ground_z = depth_ratio * max_ground_z
                quality_flags.append("estimated_ground_from_model_depth_display_scaled")
                if model_depth_value > bounded_display_max:
                    quality_flags.append("model_depth_out_of_display_range")
            else:
                quality_flags.append("model_depth_unavailable_for_ground_estimation")

        if enable_relative_depth_estimation and relative_depth is not None:
            quality_flags.append("relative_depth_estimate:image_geometry")
        elif enable_relative_depth_estimation:
            quality_flags.append("relative_depth_unavailable")
        else:
            quality_flags.append("relative_depth_estimation_disabled")

        motion_history = []
        existing_trail = track_trails.get(track_key)
        if existing_trail is not None:
            for index, (trail_x, trail_z) in enumerate(existing_trail):
                motion_history.append(
                    {
                        "history_index": index,
                        "ground_x": trail_x,
                        "ground_z": trail_z,
                    }
                )

        observation = Observation(
            track_id=track_key,
            timestamp=now,
            source="camera",
            bbox_xyxy=[x1, y1, x2, y2],
            pixel_position=PixelPosition(x=center_x, y=center_y),
            ground_position=GroundPosition(x=ground_x, z=ground_z),
            ground_coordinate_unit=ground_unit,
            position_kind=position_kind,
            detection_confidence=round(float(confidence), 3),
            quality_flags=quality_flags,
        )

        tracks[track_key] = RadarTrackSnapshot(
            track_id=track_key,
            timestamp=now,
            pixel_position=observation.pixel_position,
            ground_position=observation.ground_position,
            ground_coordinate_unit=observation.ground_coordinate_unit,
            position_kind=observation.position_kind,
            quality_flags=observation.quality_flags,
            confidence=observation.detection_confidence,
            relative_depth=relative_depth,
            model_depth=model_depth_metadata,
        )

        tracking_candidates.append(
            DetectionCandidate(
                detection_id=detection_id,
                timestamp=now,
                yolo_track_id=track_key,
                label=model_names[int(cls_idx)],
                detection_confidence=round(float(confidence), 3),
                pixel_bbox=BoundingBox(x1=float(x1), y1=float(y1), x2=float(x2), y2=float(y2)),
                pixel_center_x=float(center_x),
                pixel_center_y=float(center_y),
                relative_depth=relative_depth,
                ground_x=float(ground_x),
                ground_z=float(ground_z),
                ground_coordinate_unit=ground_unit,
                position_kind=position_kind,
                motion_history=motion_history,
                app_identity_id=None,
                detection_reference=detection_reference,
                model_depth=model_depth_metadata,
            )
        )

        if float(confidence) < 0.5:
            selected_event_reasons.append("low_detection_confidence")
        if "calibration_projection_failed" in quality_flags:
            selected_event_reasons.append("calibration_projection_failed")

        detections_for_file.append(
            {
                "id": int(track_id),
                "label": model_names[int(cls_idx)],
                "confidence": round(float(confidence), 3),
                "x": round(center_x, 2),
                "y": round(center_y, 2),
                "relative_depth": relative_depth,
                "model_depth": model_depth_metadata,
                "position_kind": position_kind,
                "ground_coordinate_unit": ground_unit,
                "position_frame": position_kind,
            }
        )

    return tracks, detections_for_file, tracking_candidates, selected_event_reasons
