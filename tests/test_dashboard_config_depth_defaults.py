from __future__ import annotations

import importlib
import os
import unittest
from pathlib import Path
from unittest.mock import patch


class TestDashboardDepthDefaults(unittest.TestCase):
    def test_default_model_depth_checkpoint_is_yolo26s(self) -> None:
        with patch.dict(os.environ, {}, clear=True):
            config_module = importlib.import_module("camera_tracker.dashboard.config")
            config_module = importlib.reload(config_module)

        model_path = Path(str(config_module.TRACKING_MODEL_DEPTH_MODEL_PATH))
        self.assertEqual(model_path.name, "yolo26s-depth.pt")


if __name__ == "__main__":
    unittest.main()
