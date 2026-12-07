from __future__ import annotations

import json
import tempfile
import time
import unittest
from pathlib import Path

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

    def test_resolve_track_display_label_falls_back_to_raw_track_id(self) -> None:
        self.assertEqual(
            rendering._resolve_track_display_label("12", None),
            "12",
        )
        self.assertEqual(
            rendering._resolve_track_display_label("12", {"12": {"display_label": ""}}),
            "12",
        )


if __name__ == "__main__":
    unittest.main()
