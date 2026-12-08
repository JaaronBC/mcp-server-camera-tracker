from __future__ import annotations

import unittest

from camera_tracker.analysis.jitter_metrics import aggregate_within_interval_metrics


class TestJitterMethodology(unittest.TestCase):
    def test_stationary_tracks_with_different_offsets_have_zero_within_jitter(self) -> None:
        track_a_interval = [10.0, 10.0, 10.0, 10.0]
        track_b_interval = [100.0, 100.0, 100.0, 100.0]

        result = aggregate_within_interval_metrics([track_a_interval, track_b_interval])
        aggregate = result["aggregate"]

        self.assertEqual(aggregate["samples"], 8)
        self.assertEqual(aggregate["intervals"], 2)
        self.assertAlmostEqual(float(aggregate["within_variance_weighted"]), 0.0, places=12)
        self.assertAlmostEqual(float(aggregate["within_rms_weighted"]), 0.0, places=12)
        self.assertAlmostEqual(float(aggregate["max_consecutive_displacement_weighted"]), 0.0, places=12)
        self.assertAlmostEqual(float(aggregate["max_consecutive_displacement_overall"]), 0.0, places=12)

    def test_displacement_does_not_cross_interval_boundaries(self) -> None:
        interval_one = [0.0, 0.1, 0.2]
        interval_two = [10.0, 10.1, 10.2]

        result = aggregate_within_interval_metrics([interval_one, interval_two])
        aggregate = result["aggregate"]

        self.assertLess(float(aggregate["max_consecutive_displacement_overall"]), 1.0)
        self.assertLess(float(aggregate["max_consecutive_displacement_weighted"]), 1.0)


if __name__ == "__main__":
    unittest.main()
