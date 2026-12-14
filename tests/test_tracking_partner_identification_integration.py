from __future__ import annotations

from types import SimpleNamespace
import unittest

from camera_tracker.dashboard import tracking_loop


class TestTrackingPartnerIdentificationIntegration(unittest.TestCase):
    def test_apply_partner_identification_labels_updates_candidates_and_detection_rows(self) -> None:
        candidate = SimpleNamespace(yolo_track_id="12", label="person")
        detections_for_file = [{"track_id": "12", "label": "person"}]

        tracking_loop._apply_partner_identification_labels(
            tracking_candidates=[candidate],
            detections_for_file=detections_for_file,
            labels_by_track={"12": "DJI Mini 4 Pro (L 298 mm)"},
        )

        self.assertEqual(candidate.label, "DJI Mini 4 Pro (L 298 mm)")
        self.assertEqual(detections_for_file[0]["label"], "DJI Mini 4 Pro (L 298 mm)")

    def test_partner_identification_runtime_disabled_by_env_returns_disabled_summary(self) -> None:
        with unittest.mock.patch.dict("camera_tracker.dashboard.tracking_loop.os.environ", {"PARTNER_IDENTIFICATION_ENABLED": "0"}, clear=False):
            runtime, summary = tracking_loop._initialize_partner_identification_runtime_if_enabled()

        self.assertIsNone(runtime)
        self.assertIsInstance(summary, dict)
        assert isinstance(summary, dict)
        self.assertFalse(summary.get("enabled"))
        self.assertEqual(summary.get("reason"), "disabled_by_env")

    def test_apply_partner_identification_labels_normalizes_numeric_track_ids(self) -> None:
        candidate = SimpleNamespace(yolo_track_id="12", label="drone")
        detections_for_file = [{"track_id": "12", "label": "drone"}]

        tracking_loop._apply_partner_identification_labels(
            tracking_candidates=[candidate],
            detections_for_file=detections_for_file,
            labels_by_track={12: "DJI Mini 4 Pro"},
        )

        self.assertEqual(candidate.label, "DJI Mini 4 Pro")
        self.assertEqual(detections_for_file[0]["label"], "DJI Mini 4 Pro")


if __name__ == "__main__":
    unittest.main()
