from __future__ import annotations

from collections import deque
import json
import tempfile
import time
import unittest
from pathlib import Path
from unittest.mock import patch

from camera_tracker.dashboard import rendering
from camera_tracker.dashboard.state import SharedDashboardState
from camera_tracker.core.observability.state_publisher import collect_radar_publish_snapshot
from camera_tracker.perception.tracking_types import GroundPosition, RadarTrackSnapshot


class TestDashboardRenderingAssessmentSummary(unittest.TestCase):
    def test_read_dashboard_state_snapshot_uses_effective_mapping_mode(self) -> None:
        state = SharedDashboardState()
        with state.lock:
            state.calibration_status = "loaded"
            state.mapping_mode = "relative_image_plane"

        snapshot = rendering._read_dashboard_state_snapshot(state)
        self.assertEqual(snapshot["mapping_mode"], "relative_image_plane")

    def test_read_dashboard_state_snapshot_reports_calibrated_when_tracks_are_calibrated(self) -> None:
        state = SharedDashboardState()
        with state.lock:
            state.calibration_status = "loaded"
            state.mapping_mode = "relative_image_plane"
            state.active_tracks = {
                "t1": RadarTrackSnapshot(
                    track_id="t1",
                    timestamp=1.0,
                    pixel_position=None,
                    ground_position=GroundPosition(x=1.0, z=2.0),
                    ground_coordinate_unit="meters",
                    position_kind="calibrated_ground_plane",
                    quality_flags=[],
                    confidence=None,
                    relative_depth=None,
                )
            }

        snapshot = rendering._read_dashboard_state_snapshot(state)
        self.assertEqual(snapshot["mapping_mode"], "calibrated_ground_plane")

    def test_renderer_snapshot_mode_matches_published_coordinate_system(self) -> None:
        state = SharedDashboardState()
        with state.lock:
            state.calibration_status = "loaded"
            state.mapping_mode = "relative_image_plane"
            state.active_tracks = {
                "t1": RadarTrackSnapshot(
                    track_id="t1",
                    timestamp=1.0,
                    pixel_position=None,
                    ground_position=GroundPosition(x=1.0, z=2.0),
                    ground_coordinate_unit="meters",
                    position_kind="calibrated_ground_plane",
                    quality_flags=[],
                    confidence=None,
                    relative_depth=None,
                )
            }

        renderer_snapshot = rendering._read_dashboard_state_snapshot(state)
        published_snapshot = collect_radar_publish_snapshot(state)
        self.assertEqual(
            renderer_snapshot["mapping_mode"],
            published_snapshot["coordinate_system"],
        )

    def test_published_snapshot_includes_partner_identification_fields(self) -> None:
        state = SharedDashboardState()
        with state.lock:
            state.tracking_partner_identification_enabled = True
            state.latest_tracking_partner_identification_by_track = {
                "t1": "DJI Mini 4 Pro",
            }
            state.latest_tracking_partner_identification_summary = {
                "enabled": True,
                "available": True,
                "reason": None,
            }

        published_snapshot = collect_radar_publish_snapshot(state)

        self.assertTrue(published_snapshot["tracking_partner_identification_enabled"])
        self.assertEqual(
            published_snapshot["latest_tracking_partner_identification_by_track"].get("t1"),
            "DJI Mini 4 Pro",
        )
        self.assertEqual(
            published_snapshot["latest_tracking_partner_identification_summary"].get("available"),
            True,
        )

    def test_renderer_snapshot_includes_partner_identification_fields(self) -> None:
        state = SharedDashboardState()
        with state.lock:
            state.tracking_partner_identification_enabled = True
            state.latest_tracking_partner_identification_by_track = {
                "12": "DJI Mini 4 Pro",
            }
            state.latest_tracking_partner_identification_summary = {
                "enabled": True,
                "available": True,
                "reason": None,
            }

        snapshot = rendering._read_dashboard_state_snapshot(state)
        self.assertTrue(snapshot["partner_identification_enabled"])
        self.assertEqual(
            snapshot["partner_labels_by_track"].get("12"),
            "DJI Mini 4 Pro",
        )
        self.assertEqual(
            snapshot["partner_identification_summary"].get("available"),
            True,
        )

    def test_track_display_label_falls_back_to_partner_identification_label(self) -> None:
        resolved = rendering._resolve_track_display_label(
            "12",
            display_identity_by_track=None,
            partner_labels_by_track={"12": "DJI Mini 4 Pro"},
        )

        self.assertEqual(resolved, "12 (DJI Mini 4 Pro)")

    def test_radar_panel_title_uses_relative_mode_and_units(self) -> None:
        title = rendering._build_radar_panel_title(
            mapping_mode="relative_image_plane",
            tracks={},
        )
        self.assertIn("relative_image_plane", title)
        self.assertIn("relative_units", title)

    def test_radar_panel_title_uses_calibrated_mode_and_track_unit(self) -> None:
        tracks = {
            "t1": RadarTrackSnapshot(
                track_id="t1",
                timestamp=1.0,
                pixel_position=None,
                ground_position=GroundPosition(x=1.0, z=2.0),
                ground_coordinate_unit="meters",
                position_kind="calibrated_ground_plane",
                quality_flags=[],
                confidence=None,
                relative_depth=None,
            )
        }
        title = rendering._build_radar_panel_title(
            mapping_mode="calibrated_ground_plane",
            tracks=tracks,
        )
        self.assertIn("calibrated_ground_plane", title)
        self.assertIn("unit=meters", title)

    def test_radar_panel_title_preserves_simulation_fallback(self) -> None:
        title = rendering._build_radar_panel_title(
            mapping_mode="simulation_fallback",
            tracks={},
        )
        self.assertIn("simulation_fallback", title)
        self.assertIn("relative_units", title)

    def test_format_ground_detail_line_includes_coordinate_unit(self) -> None:
        snapshot = RadarTrackSnapshot(
            track_id="track-1",
            timestamp=1.0,
            pixel_position=None,
            ground_position=GroundPosition(x=1.25, z=2.5),
            ground_coordinate_unit="relative_units",
            position_kind="relative_ground_estimate",
            quality_flags=[],
            confidence=None,
            relative_depth=None,
        )

        line = rendering._format_ground_detail_line(snapshot)
        self.assertIn("ground [relative_units]", line)
        self.assertIn("(1.25, 2.50)", line)

    def test_format_assessment_summary_unavailable(self) -> None:
        summary, limits, color = rendering._format_assessment_summary(time.time(), None)

        self.assertIn("assessment: unavailable", summary)
        self.assertIn("event_log=missing_or_empty", limits)
        self.assertEqual(color, (170, 170, 170))

    def test_format_assessment_summary_fresh(self) -> None:
        now = time.time()
        payload = {
            "timestamp": now - 2.0,
            "status": "ok",
            "assessment_label": "stable_motion",
            "handoff_quality": "healthy",
            "observation_agent_error_code": None,
            "reasoning_agent_error_code": None,
            "cycle_error_code": None,
        }

        summary, limits, color = rendering._format_assessment_summary(now, payload)

        self.assertIn("status=ok", summary)
        self.assertIn("label=stable_motion", summary)
        self.assertIn("handoff=healthy", summary)
        self.assertIn("fresh", summary)
        self.assertIn("obs_err=none", limits)
        self.assertIn("rea_err=none", limits)
        self.assertIn("cycle_err=none", limits)
        self.assertEqual(color, (180, 220, 180))

    def test_format_assessment_summary_stale(self) -> None:
        now = time.time()
        payload = {
            "timestamp": now - (rendering.AGENT_EVENT_FRESHNESS_SECONDS + 5.0),
            "status": "ok",
            "assessment_label": "n/a",
            "handoff_quality": "healthy",
        }

        summary, _limits, color = rendering._format_assessment_summary(now, payload)

        self.assertIn("stale", summary)
        self.assertEqual(color, (0, 180, 255))

    def test_load_latest_agent_event_uses_last_valid_json_line(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            events_path = Path(temp_dir) / "agent_events.jsonl"
            events_path.write_text(
                "\n".join(
                    [
                        "not-json",
                        json.dumps({"timestamp": 1.0, "status": "ok", "assessment_label": "old"}),
                        json.dumps({"timestamp": 2.0, "status": "error", "assessment_label": "latest"}),
                    ]
                ),
                encoding="utf-8",
            )

            mtime, payload = rendering._load_latest_agent_event(0.0, None, events_path=events_path)

            self.assertGreater(mtime, 0.0)
            self.assertIsInstance(payload, dict)
            assert isinstance(payload, dict)
            self.assertIn("latest", payload)
            self.assertIsInstance(payload["latest"], dict)
            self.assertEqual(payload["latest"].get("assessment_label"), "latest")

    def test_select_assessment_event_prefers_selected_track(self) -> None:
        snapshot = {
            "latest": {"track_id": "track-b", "assessment_label": "global-latest"},
            "latest_by_track": {
                "track-a": {"track_id": "track-a", "assessment_label": "track-a-latest"},
            },
        }

        selected = rendering._select_assessment_event(snapshot, "track-a")

        self.assertIsInstance(selected, dict)
        assert isinstance(selected, dict)
        self.assertEqual(selected.get("assessment_label"), "track-a-latest")

    def test_select_assessment_event_falls_back_to_global(self) -> None:
        snapshot = {
            "latest": {"track_id": "track-b", "assessment_label": "global-latest"},
            "latest_by_track": {
                "track-a": {"track_id": "track-a", "assessment_label": "track-a-latest"},
            },
        }

        selected = rendering._select_assessment_event(snapshot, "track-z")

        self.assertIsInstance(selected, dict)
        assert isinstance(selected, dict)
        self.assertEqual(selected.get("assessment_label"), "global-latest")

    def test_load_latest_agent_event_tail_reader_preserves_latest_payload(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            events_path = Path(temp_dir) / "agent_events.jsonl"
            large_prefix = "x" * 4000
            old_payload = json.dumps({"timestamp": 1.0, "track_id": "track-old", "assessment_label": "old"})
            latest_payload = json.dumps({"timestamp": 99.0, "track_id": "track-a", "assessment_label": "latest"})
            events_path.write_text("\n".join([large_prefix, old_payload, latest_payload]), encoding="utf-8")

            original_tail_bytes = rendering.AGENT_EVENTS_TAIL_MAX_BYTES
            rendering.AGENT_EVENTS_TAIL_MAX_BYTES = 256
            try:
                _mtime, payload = rendering._load_latest_agent_event(0.0, None, events_path=events_path)
            finally:
                rendering.AGENT_EVENTS_TAIL_MAX_BYTES = original_tail_bytes

            self.assertIsInstance(payload, dict)
            assert isinstance(payload, dict)
            self.assertEqual(payload.get("latest", {}).get("assessment_label"), "latest")

    def test_tail_reader_keeps_latest_by_track_for_selected_track(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            events_path = Path(temp_dir) / "agent_events.jsonl"
            lines = ["pad-" + ("y" * 2000)]
            lines.append(json.dumps({"timestamp": 10.0, "track_id": "track-a", "assessment_label": "old-a"}))
            lines.append(json.dumps({"timestamp": 11.0, "track_id": "track-b", "assessment_label": "old-b"}))
            lines.append(json.dumps({"timestamp": 20.0, "track_id": "track-a", "assessment_label": "new-a"}))
            lines.append(json.dumps({"timestamp": 21.0, "track_id": "track-b", "assessment_label": "new-b"}))
            events_path.write_text("\n".join(lines), encoding="utf-8")

            original_tail_bytes = rendering.AGENT_EVENTS_TAIL_MAX_BYTES
            rendering.AGENT_EVENTS_TAIL_MAX_BYTES = 512
            try:
                _mtime, payload = rendering._load_latest_agent_event(0.0, None, events_path=events_path)
            finally:
                rendering.AGENT_EVENTS_TAIL_MAX_BYTES = original_tail_bytes

            self.assertIsInstance(payload, dict)
            assert isinstance(payload, dict)
            selected = rendering._select_assessment_event(payload, "track-a")
            self.assertIsInstance(selected, dict)
            assert isinstance(selected, dict)
            self.assertEqual(selected.get("assessment_label"), "new-a")


class TestDashboardModelDepthAvailabilityPresentation(unittest.TestCase):
    @staticmethod
    def _snapshot(
        *,
        track_id: str = "track-1",
        x: float = 1.0,
        z: float = 2.0,
        model_depth: dict | None = None,
    ) -> RadarTrackSnapshot:
        return RadarTrackSnapshot(
            track_id=track_id,
            timestamp=1000.0,
            pixel_position=None,
            ground_position=GroundPosition(x=x, z=z),
            ground_coordinate_unit="relative_units",
            position_kind="relative_ground_estimate",
            quality_flags=[],
            confidence=None,
            relative_depth=None,
            model_depth=model_depth,
        )

    @staticmethod
    def _availability(snapshot: RadarTrackSnapshot) -> tuple[bool, str | None]:
        with patch.object(rendering, "TRACKING_MODEL_DEPTH_ENABLED", True):
            return rendering._resolve_model_depth_presentation_availability(snapshot)

    def test_valid_model_depth_measurement_is_available(self) -> None:
        snapshot = self._snapshot(
            model_depth={
                "value": 2.3,
                "freshness_seconds": 0.1,
                "provenance": "yolo26n-depth",
            }
        )

        available, reason = self._availability(snapshot)

        self.assertTrue(available)
        self.assertIsNone(reason)

    def test_missing_model_depth_measurement_is_unavailable(self) -> None:
        snapshot = self._snapshot(model_depth=None)

        available, reason = self._availability(snapshot)

        self.assertFalse(available)
        self.assertEqual(reason, "measurement_missing")

    def test_stale_model_depth_measurement_is_unavailable(self) -> None:
        snapshot = self._snapshot(
            model_depth={
                "value": 2.3,
                "freshness_seconds": rendering.TRACKING_MODEL_DEPTH_MAX_FRAME_AGE_SECONDS + 1.0,
                "provenance": "yolo26n-depth",
            }
        )

        available, reason = self._availability(snapshot)

        self.assertFalse(available)
        self.assertEqual(reason, "model_depth_stale")
    def test_invalid_numeric_model_depth_measurement_is_unavailable(self) -> None:
        snapshot = self._snapshot(
            model_depth={
                "value": float("nan"),
                "freshness_seconds": 0.1,
                "provenance": "yolo26n-depth",
            }
        )

        available, reason = self._availability(snapshot)

        self.assertFalse(available)
        self.assertEqual(reason, "sample_unavailable")

    def test_held_cached_depth_is_presented_as_available(self) -> None:
        snapshot = self._snapshot(
            model_depth={
                "value": 2.8,
                "freshness_seconds": rendering.TRACKING_MODEL_DEPTH_MAX_FRAME_AGE_SECONDS + 4.0,
                "provenance": "yolo26n-depth",
                "tracking_depth_state": "held",
            }
        )

        available, reason = self._availability(snapshot)

        self.assertTrue(available)
        self.assertIsNone(reason)

    def test_alternating_valid_and_unavailable_states_are_preserved(self) -> None:
        snapshots = [
            self._snapshot(model_depth={"value": 2.2, "freshness_seconds": 0.1}),
            self._snapshot(model_depth=None),
            self._snapshot(model_depth={"value": 2.4, "freshness_seconds": 0.2}),
            self._snapshot(model_depth={"value": float("nan"), "freshness_seconds": 0.1}),
        ]

        states = [
            self._availability(snapshot)[0]
            for snapshot in snapshots
        ]

        self.assertEqual(states, [True, False, True, False])

    def test_unavailable_marker_point_does_not_encode_distance_changes(self) -> None:
        near_snapshot = self._snapshot(z=0.8, model_depth=None)
        far_snapshot = self._snapshot(z=8.0, model_depth=None)

        near_unavailable_point = rendering._resolve_radar_marker_point(
            snapshot=near_snapshot,
            depth_available=False,
            width=640,
            height=360,
            margin=40,
        )
        far_unavailable_point = rendering._resolve_radar_marker_point(
            snapshot=far_snapshot,
            depth_available=False,
            width=640,
            height=360,
            margin=40,
        )

        near_available_point = rendering._resolve_radar_marker_point(
            snapshot=near_snapshot,
            depth_available=True,
            width=640,
            height=360,
            margin=40,
        )
        far_available_point = rendering._resolve_radar_marker_point(
            snapshot=far_snapshot,
            depth_available=True,
            width=640,
            height=360,
            margin=40,
        )

        self.assertEqual(near_unavailable_point[1], far_unavailable_point[1])
        self.assertNotEqual(near_available_point[1], far_available_point[1])

    def test_resolve_track_display_label_uses_stable_identity_label_when_available(self) -> None:
        display_map = {
            "12": {
                "display_label": "app-1",
                "app_identity_id": "app-1",
                "status": "visible",
                "provisional": False,
            }
        }
        label = rendering._resolve_track_display_label("12", display_map)
        self.assertEqual(label, "app-1")

    def test_resolve_track_display_label_falls_back_to_unknown_model(self) -> None:
        self.assertEqual(
            rendering._resolve_track_display_label("12", None),
            "12 (unknown model)",
        )
        self.assertEqual(
            rendering._resolve_track_display_label("12", {"12": {"display_label": ""}}),
            "12 (unknown model)",
        )

    def test_wait_delay_uses_default_for_webcam(self) -> None:
        delay_ms = rendering._resolve_dashboard_wait_key_delay_ms(
            video_path=None,
            current_frame_key=10.0,
            previously_presented_frame_key=9.0,
        )
        self.assertEqual(delay_ms, max(1, int(1000 / rendering.RENDER_HZ)))

    def test_wait_delay_uses_minimal_delay_for_new_recorded_frame(self) -> None:
        delay_ms = rendering._resolve_dashboard_wait_key_delay_ms(
            video_path="data/samples/test1.mov",
            current_frame_key=10.0,
            previously_presented_frame_key=9.0,
        )
        self.assertEqual(delay_ms, 1)

    def test_wait_delay_uses_default_when_recorded_frame_unchanged(self) -> None:
        delay_ms = rendering._resolve_dashboard_wait_key_delay_ms(
            video_path="data/samples/test1.mov",
            current_frame_key=10.0,
            previously_presented_frame_key=10.0,
        )
        self.assertEqual(delay_ms, max(1, int(1000 / rendering.RENDER_HZ)))

    def test_experimental_depth_display_prioritizes_model_depth(self) -> None:
        snapshot = RadarTrackSnapshot(
            track_id="track-1",
            timestamp=1.0,
            pixel_position=None,
            ground_position=GroundPosition(x=0.5, z=2.0),
            ground_coordinate_unit="relative_units",
            position_kind="relative_ground_estimate",
            quality_flags=[],
            confidence=None,
            relative_depth=0.222,
            model_depth={
                "value": 4.56789,
                "provenance": "yolo26n-depth",
                "device": "mps",
                "requested_device": "mps",
                "device_fallback_reason": None,
                "quality_flags": [],
            },
        )

        lines = rendering._build_experimental_depth_display_lines(snapshot)
        self.assertIn("model_depth(unvalidated): 4.56789", lines[0])
        self.assertEqual(
            lines[1],
            "measurement: source=model_inference units=model_native_unvalidated_units",
        )
        self.assertIn("model_depth_display_range: max=8.000 display_value=4.56789", lines[2])
        self.assertEqual(lines[3], "model_depth_status: available in_range")
        self.assertIn("model_provenance(unvalidated): yolo26n-depth", lines[4])
        self.assertEqual(lines[5], "model_freshness_seconds: unavailable")
        self.assertIn("selected=mps", lines[6])

    def test_experimental_depth_display_reports_unavailable_without_substitution(self) -> None:
        snapshot = RadarTrackSnapshot(
            track_id="track-1",
            timestamp=1.0,
            pixel_position=None,
            ground_position=GroundPosition(x=0.5, z=2.0),
            ground_coordinate_unit="relative_units",
            position_kind="relative_ground_estimate",
            quality_flags=[],
            confidence=None,
            relative_depth=0.333,
            model_depth=None,
        )

        lines = rendering._build_experimental_depth_display_lines(snapshot)
        self.assertEqual(lines[0], "model_depth(unvalidated): Unavailable")
        self.assertEqual(
            lines[1],
            "measurement: source=model_inference units=model_native_unvalidated_units",
        )
        self.assertIn("model_depth_display_range: max=8.000 display_value=unavailable", lines[2])
        self.assertEqual(lines[3], "model_depth_status: unavailable reason=measurement_missing")
        self.assertIn("model_provenance(unvalidated): unavailable", lines[4])

    def test_experimental_depth_display_reports_cpu_fallback(self) -> None:
        snapshot = RadarTrackSnapshot(
            track_id="track-1",
            timestamp=1.0,
            pixel_position=None,
            ground_position=GroundPosition(x=0.5, z=2.0),
            ground_coordinate_unit="relative_units",
            position_kind="relative_ground_estimate",
            quality_flags=[],
            confidence=None,
            relative_depth=None,
            model_depth={
                "value": 3.14159,
                "provenance": "yolo26n-depth",
                "device": "cpu",
                "requested_device": "mps",
                "device_fallback_reason": "mps_inference_failed",
                "quality_flags": ["model_depth_device_fallback_cpu"],
            },
        )

        lines = rendering._build_experimental_depth_display_lines(snapshot)
        self.assertIn("fallback=mps_inference_failed", lines[6])
        self.assertIn("selected=cpu", lines[6])

    def test_depth_display_uses_configured_max_independent_of_raw_value(self) -> None:
        snapshot = RadarTrackSnapshot(
            track_id="track-1",
            timestamp=1.0,
            pixel_position=None,
            ground_position=GroundPosition(x=0.5, z=2.0),
            ground_coordinate_unit="relative_units",
            position_kind="relative_ground_estimate",
            quality_flags=[],
            confidence=None,
            relative_depth=None,
            model_depth={
                "value": 4.0,
                "provenance": "yolo26n-depth",
                "device": "mps",
                "requested_device": "mps",
                "quality_flags": [],
            },
        )

        original_max = rendering.TRACKING_MODEL_DEPTH_DISPLAY_MAX
        try:
            rendering.TRACKING_MODEL_DEPTH_DISPLAY_MAX = 2.0
            compact_scale_lines = rendering._build_experimental_depth_display_lines(snapshot)

            rendering.TRACKING_MODEL_DEPTH_DISPLAY_MAX = 8.0
            broad_scale_lines = rendering._build_experimental_depth_display_lines(snapshot)
        finally:
            rendering.TRACKING_MODEL_DEPTH_DISPLAY_MAX = original_max

        self.assertIn("model_depth(unvalidated): 4.00000 native_unverified_units", compact_scale_lines[0])
        self.assertIn("max=2.000 display_value=2.00000", compact_scale_lines[2])
        self.assertIn("out_of_range(raw>2.000)", compact_scale_lines[3])
        self.assertIn("max=8.000 display_value=4.00000", broad_scale_lines[2])
        self.assertIn("available in_range", broad_scale_lines[3])

    def test_experimental_depth_display_marks_stale_measurement_unavailable(self) -> None:
        snapshot = RadarTrackSnapshot(
            track_id="track-1",
            timestamp=1.0,
            pixel_position=None,
            ground_position=GroundPosition(x=0.5, z=2.0),
            ground_coordinate_unit="relative_units",
            position_kind="relative_ground_estimate",
            quality_flags=[],
            confidence=None,
            relative_depth=None,
            model_depth={
                "value": 4.5,
                "provenance": "yolo26n-depth",
                "freshness_seconds": rendering.TRACKING_MODEL_DEPTH_MAX_FRAME_AGE_SECONDS + 1.0,
                "quality_flags": [],
            },
        )

        lines = rendering._build_experimental_depth_display_lines(snapshot)
        self.assertEqual(lines[0], "model_depth(unvalidated): Unavailable")
        self.assertEqual(lines[3], "model_depth_status: unavailable reason=model_depth_stale")


class TestPredictionAvailabilityStatus(unittest.TestCase):
    def test_prediction_status_runtime_stopped(self) -> None:
        line, color = rendering._resolve_prediction_overlay_status(
            running=False,
            camera_status="stopped",
            detector_status="stopped",
            mapping_mode="relative_image_plane",
            calibration_status="loaded",
            estimate_diagnostics=None,
            prediction_evidence_by_identity=None,
        )

        self.assertIn("runtime stopped", line)
        self.assertEqual(color, (170, 170, 170))

    def test_prediction_status_unsupported_coordinate_mode(self) -> None:
        line, _ = rendering._resolve_prediction_overlay_status(
            running=True,
            camera_status="running",
            detector_status="running",
            mapping_mode="unsupported_mode",
            calibration_status="loaded",
            estimate_diagnostics=None,
            prediction_evidence_by_identity={},
        )

        self.assertIn("unsupported coordinate mode", line)

    def test_prediction_status_calibrated_requires_loaded_calibration(self) -> None:
        line, _ = rendering._resolve_prediction_overlay_status(
            running=True,
            camera_status="running",
            detector_status="running",
            mapping_mode="calibrated_ground_plane",
            calibration_status="unavailable",
            estimate_diagnostics=None,
            prediction_evidence_by_identity={},
        )

        self.assertIn("calibration unavailable", line)

    def test_prediction_status_no_generated_estimate(self) -> None:
        line, _ = rendering._resolve_prediction_overlay_status(
            running=True,
            camera_status="running",
            detector_status="running",
            mapping_mode="calibrated_ground_plane",
            calibration_status="loaded",
            estimate_diagnostics={
                "current_valid_count": 0,
                "expired_count": 0,
                "rejected_or_invalid_count": 0,
            },
            prediction_evidence_by_identity={},
        )

        self.assertIn("awaiting occlusion evidence", line)

    def test_prediction_status_idle_no_occlusion_trigger(self) -> None:
        line, _ = rendering._resolve_prediction_overlay_status(
            running=True,
            camera_status="running",
            detector_status="running",
            mapping_mode="calibrated_ground_plane",
            calibration_status="loaded",
            estimate_diagnostics={
                "current_valid_count": 0,
                "expired_count": 0,
                "rejected_or_invalid_count": 0,
                "rejected_reason_counts": {"estimation_not_warranted": 3},
            },
            prediction_evidence_by_identity={},
        )

        self.assertIn("no occlusion trigger", line)

    def test_prediction_status_idle_awaiting_occlusion_evidence(self) -> None:
        line, _ = rendering._resolve_prediction_overlay_status(
            running=True,
            camera_status="running",
            detector_status="running",
            mapping_mode="calibrated_ground_plane",
            calibration_status="loaded",
            estimate_diagnostics={
                "current_valid_count": 0,
                "expired_count": 0,
                "rejected_or_invalid_count": 0,
                "rejected_reason_counts": {"insufficient_or_invalid_history_or_horizon": 2},
            },
            prediction_evidence_by_identity={},
        )

        self.assertIn("awaiting occlusion evidence", line)

    def test_prediction_status_rejected_estimate(self) -> None:
        line, _ = rendering._resolve_prediction_overlay_status(
            running=True,
            camera_status="running",
            detector_status="running",
            mapping_mode="calibrated_ground_plane",
            calibration_status="loaded",
            estimate_diagnostics={
                "current_valid_count": 0,
                "expired_count": 0,
                "rejected_or_invalid_count": 2,
            },
            prediction_evidence_by_identity={},
        )

        self.assertIn("estimate rejected", line)

    def test_prediction_status_uses_valid_count_when_promoted_map_empty(self) -> None:
        line, _ = rendering._resolve_prediction_overlay_status(
            running=True,
            camera_status="running",
            detector_status="running",
            mapping_mode="relative_image_plane",
            calibration_status="loaded",
            estimate_diagnostics={
                "current_valid_count": 3,
                "expired_count": 0,
                "rejected_or_invalid_count": 0,
            },
            prediction_evidence_by_identity={},
        )

        self.assertIn("3 overlay candidate", line)

    def test_prediction_status_expired_estimate(self) -> None:
        line, _ = rendering._resolve_prediction_overlay_status(
            running=True,
            camera_status="running",
            detector_status="running",
            mapping_mode="calibrated_ground_plane",
            calibration_status="loaded",
            estimate_diagnostics={
                "current_valid_count": 0,
                "expired_count": 1,
                "rejected_or_invalid_count": 0,
            },
            prediction_evidence_by_identity={},
        )

        self.assertIn("estimate expired", line)


class TestPredictionRadarOverlays(unittest.TestCase):
    def test_collect_prediction_overlays_supports_relative_mode(self) -> None:
        now = time.time()
        tracks = {
            "track-1": RadarTrackSnapshot(
                track_id="track-1",
                timestamp=now,
                pixel_position=None,
                ground_position=GroundPosition(x=1.0, z=2.0),
                ground_coordinate_unit="relative_units",
                position_kind="relative_ground_estimate",
                quality_flags=[],
                confidence=None,
                relative_depth=None,
            )
        }

        overlays = rendering._collect_prediction_radar_overlays(
            tracks=tracks,
            trails={},
            prediction_evidence_by_identity={
                "id-1": {
                    "expires_at": now + 1.0,
                    "predicted_for_timestamp": now,
                    "source_estimated_at": now - 0.1,
                    "source_yolo_track_id": "track-1",
                    "coordinate_system": "relative_image_plane",
                    "coordinate_unit": "relative_units",
                    "estimated_ground_position": {"x": 1.5, "z": 2.5},
                    "uncertainty": ["temporary_occlusion"],
                }
            },
            now=now,
            mapping_mode="relative_image_plane",
            calibration_status="unavailable",
        )

        self.assertEqual(len(overlays), 1)
        self.assertEqual(overlays[0]["source_track_id"], "track-1")


    def test_collect_prediction_overlays_relative_mode_falls_back_to_confirmed_point(self) -> None:
        now = time.time()
        tracks = {
            "track-1": RadarTrackSnapshot(
                track_id="track-1",
                timestamp=now,
                pixel_position=None,
                ground_position=GroundPosition(x=1.0, z=2.0),
                ground_coordinate_unit="relative_units",
                position_kind="relative_ground_estimate",
                quality_flags=[],
                confidence=None,
                relative_depth=None,
            )
        }

        overlays = rendering._collect_prediction_radar_overlays(
            tracks=tracks,
            trails={},
            prediction_evidence_by_identity={
                "track:1": {
                    "expires_at": now + 1.0,
                    "predicted_for_timestamp": now,
                    "source_estimated_at": now - 0.1,
                    "source_yolo_track_id": "track-1",
                    "coordinate_system": "relative_image_plane",
                    "coordinate_unit": None,
                    "estimated_ground_position": None,
                    "uncertainty": ["not_visible"],
                }
            },
            now=now,
            mapping_mode="relative_image_plane",
            calibration_status="unavailable",
        )

        self.assertEqual(len(overlays), 1)
        self.assertEqual(overlays[0]["source_track_id"], "track-1")
        self.assertEqual(overlays[0]["confirmed_point"], overlays[0]["estimated_point"])

    def test_collect_prediction_overlays_uses_estimated_point_when_track_missing(self) -> None:
        now = time.time()

        overlays = rendering._collect_prediction_radar_overlays(
            tracks={},
            trails={},
            prediction_evidence_by_identity={
                "id-1": {
                    "expires_at": now + 1.0,
                    "predicted_for_timestamp": now,
                    "source_estimated_at": now - 0.1,
                    "source_yolo_track_id": "track-missing",
                    "coordinate_system": "relative_image_plane",
                    "coordinate_unit": "relative_units",
                    "estimated_ground_position": {"x": 1.5, "z": 2.5},
                    "uncertainty": ["temporary_occlusion"],
                }
            },
            now=now,
            mapping_mode="relative_image_plane",
            calibration_status="unavailable",
        )

        self.assertEqual(len(overlays), 1)
        self.assertEqual(overlays[0]["source_track_id"], "track-missing")
        self.assertEqual(overlays[0]["estimated_point"], (1.5, 2.5))
        self.assertEqual(overlays[0]["confirmed_point"], (1.5, 2.5))

    def test_collect_prediction_overlays_extrapolates_from_trail_in_relative_mode(self) -> None:
        now = time.time()

        overlays = rendering._collect_prediction_radar_overlays(
            tracks={},
            trails={
                "track-1": deque(
                    [
                        (1.0, 2.0),
                        (1.4, 2.6),
                    ],
                    maxlen=8,
                )
            },
            prediction_evidence_by_identity={
                "id-1": {
                    "expires_at": now + 1.0,
                    "predicted_for_timestamp": now,
                    "source_estimated_at": now - 0.1,
                    "source_yolo_track_id": "track-1",
                    "coordinate_system": "relative_image_plane",
                    "coordinate_unit": "relative_units",
                    "estimated_ground_position": None,
                    "uncertainty": ["temporary_occlusion"],
                }
            },
            now=now,
            mapping_mode="relative_image_plane",
            calibration_status="unavailable",
        )

        self.assertEqual(len(overlays), 1)
        self.assertEqual(overlays[0]["confirmed_point"], (1.4, 2.6))
        estimated_point = overlays[0]["estimated_point"]
        self.assertIsInstance(estimated_point, tuple)
        assert isinstance(estimated_point, tuple)
        self.assertAlmostEqual(estimated_point[0], 1.8, places=6)
        self.assertAlmostEqual(estimated_point[1], 3.2, places=6)

if __name__ == "__main__":
    unittest.main()
