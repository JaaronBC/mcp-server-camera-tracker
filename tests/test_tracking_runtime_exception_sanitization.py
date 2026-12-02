from __future__ import annotations

import unittest

from camera_tracker.agents.tracking import agent_tracking


class TrackingRuntimeExceptionSanitizationTest(unittest.TestCase):
    def test_sanitized_runtime_exception_message_redacts_credentials(self) -> None:
        error = RuntimeError("Authorization: Bearer supersecrettoken api_key=abc123 sk-test-secret")
        message = agent_tracking._sanitize_runtime_exception_message(error)
        self.assertIsInstance(message, str)
        assert message is not None
        self.assertIn("[REDACTED]", message)
        self.assertNotIn("supersecrettoken", message)
        self.assertNotIn("abc123", message)
        self.assertNotIn("sk-test-secret", message)


if __name__ == "__main__":
    unittest.main()
