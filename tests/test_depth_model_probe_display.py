from __future__ import annotations

import unittest

from scripts import depth_model_probe as probe


class TestDepthModelProbeDisplay(unittest.TestCase):
    def test_model_depth_display_shows_unvalidated_label(self) -> None:
        text = probe._format_model_depth_display(0.12345)
        self.assertIn("ModelDepth(model_native_unvalidated)", text)
        self.assertIn("0.12345", text)

    def test_model_depth_display_unavailable(self) -> None:
        text = probe._format_model_depth_display(None)
        self.assertEqual(text, "ModelDepth(model_native_unvalidated): Unavailable")

    def test_serialize_detection_samples_keeps_methods_separate(self) -> None:
        measurement = probe._build_model_depth_measurement_contract(
            value=None,
            provenance=None,
            freshness_seconds=None,
            quality_flags=[],
            max_freshness_seconds=2.0,
            display_max_depth=8.0,
            reason="sample_unavailable",
        )
        sample = probe.DetectionSample(
            index=0,
            xyxy=(1.0, 2.0, 11.0, 22.0),
            confidence=0.9,
            class_id=0,
            label="ref-0",
            model_depth_value=None,
            model_depth_measurement=measurement,
        )

        serialized = probe._serialize_detection_samples([sample])

        self.assertEqual(len(serialized), 1)
        row = serialized[0]
        self.assertIn("model_depth_value", row)
        self.assertIn("model_depth_measurement", row)
        self.assertEqual(row["model_measurement_source"], "model_inference_only")
        self.assertEqual(row["model_depth_value"], None)
        self.assertNotIn("area", row)
        self.assertNotIn("bottom_y", row)


if __name__ == "__main__":
    unittest.main()
