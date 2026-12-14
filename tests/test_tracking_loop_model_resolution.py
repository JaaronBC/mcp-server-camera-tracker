from __future__ import annotations

import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from camera_tracker.dashboard import tracking_loop


class TestTrackingLoopModelResolution(unittest.TestCase):
    def test_prefers_detection_drone_model_when_present(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            models_dir = Path(temp_dir)
            drone_model = models_dir / "droneModel.pt"
            drone_model.write_text("stub", encoding="utf-8")

            with patch.object(tracking_loop, "resolve_detection_models_dir", return_value=models_dir):
                resolved = tracking_loop.resolve_model_path()

        self.assertEqual(resolved, str(drone_model))

    def test_respects_tracking_detection_model_path_override(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            models_dir = Path(temp_dir) / "models"
            models_dir.mkdir(parents=True, exist_ok=True)
            override_model = models_dir / "custom.pt"
            override_model.write_text("stub", encoding="utf-8")

            with (
                patch.object(tracking_loop, "resolve_detection_models_dir", return_value=models_dir),
                patch.dict(os.environ, {"TRACKING_DETECTION_MODEL_PATH": str(override_model)}, clear=False),
            ):
                resolved = tracking_loop.resolve_model_path()

        self.assertEqual(resolved, str(override_model))


if __name__ == "__main__":
    unittest.main()
