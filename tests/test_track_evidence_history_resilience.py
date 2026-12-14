from __future__ import annotations

import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from camera_tracker.agents.observation.tools import track_evidence_history


class TestTrackEvidenceHistoryResilience(unittest.TestCase):
    def test_handles_envelope_deleted_during_mtime_sort(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            evidence_root = Path(temp_dir) / "tracking_evidence"
            envelopes_dir = evidence_root / "envelopes"
            envelopes_dir.mkdir(parents=True, exist_ok=True)

            envelope_path = envelopes_dir / "msg-transient.json"
            envelope_path.write_text("{}", encoding="utf-8")

            original_stat = Path.stat

            def _mock_stat(path_obj: Path, *args, **kwargs):
                if path_obj.resolve() == envelope_path.resolve():
                    raise FileNotFoundError("simulated concurrent delete")
                return original_stat(path_obj, *args, **kwargs)

            with (
                patch.object(track_evidence_history, "EVIDENCE_ROOT_DIR", evidence_root),
                patch.object(Path, "stat", autospec=True, side_effect=_mock_stat),
            ):
                payload = track_evidence_history.get_track_evidence_history(track_id="track-1")

            self.assertTrue(payload["available"])
            self.assertEqual(payload["state"], "no_recorded_observation")
            self.assertEqual(payload["message_count"], 0)


if __name__ == "__main__":
    unittest.main()
