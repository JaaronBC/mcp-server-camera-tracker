from __future__ import annotations

import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from camera_tracker.core.providers import llm_call
from scripts.tracking_scheduler_canary_real_provider import CanaryConfig, RealProviderCompletions, run_canary


class _FakeAsyncClient:
    def __init__(self) -> None:
        async def _create(**kwargs):
            return {"usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2}}

        self.chat = type("Chat", (), {"completions": type("Completions", (), {"create": staticmethod(_create)})})()

    async def aclose(self) -> None:
        return None


class TrackingSchedulerCanaryAuthResolutionTest(unittest.TestCase):
    def test_create_openai_client_loads_env_and_passes_resolved_values(self) -> None:
        captured: dict[str, object] = {}

        def _fake_load_dotenv(*args, **kwargs):
            os.environ["OPENROUTER_API_KEY"] = "synthetic-key"
            os.environ["OPENAI_BASE_URL"] = "https://example.internal/v1"

        def _fake_async_openai(**kwargs):
            captured.update(kwargs)
            return _FakeAsyncClient()

        with patch.dict(os.environ, {}, clear=False), patch(
            "camera_tracker.core.providers.llm_call.load_dotenv", side_effect=_fake_load_dotenv
        ), patch("camera_tracker.core.providers.llm_call.AsyncOpenAI", side_effect=_fake_async_openai):
            client = llm_call.create_openai_client("https://default.invalid/v1", max_retries=0)

        self.assertIsNotNone(client)
        self.assertEqual(captured.get("base_url"), "https://example.internal/v1")
        self.assertEqual(captured.get("api_key"), "synthetic-key")
        self.assertEqual(captured.get("max_retries"), 0)

    def test_canary_completions_uses_shared_factory_with_retries_disabled(self) -> None:
        captured: dict[str, object] = {}

        def _fake_factory(default_base_url: str, *, max_retries: int | None = None, http_client=None):
            captured["default_base_url"] = default_base_url
            captured["max_retries"] = max_retries
            captured["http_client_passed"] = http_client is not None
            return _FakeAsyncClient()

        with patch("scripts.tracking_scheduler_canary_real_provider.llm_call.create_openai_client", side_effect=_fake_factory):
            _ = RealProviderCompletions(fixture_map={})

        self.assertEqual(captured.get("max_retries"), 0)
        self.assertIn("default_base_url", captured)

    def test_missing_credential_fails_before_attempt_consumption(self) -> None:
        run_dir = Path(tempfile.mkdtemp(prefix="canary_missing_credential_"))

        with patch.dict(os.environ, {"OPENROUTER_API_KEY": ""}, clear=False), patch(
            "camera_tracker.core.providers.llm_call.load_dotenv", return_value=False
        ):
            result = run_canary(
                mode="offline-real-client",
                approve_real_provider=False,
                config=CanaryConfig(deadline_seconds=8.0, max_attempts_total=1, max_attempts_per_arm=1, dry_run_latency_seconds=0.2),
                run_dir=run_dir,
                single_investigation_smoke=True,
                smoke_fixture_track_id="198",
            )

        budget = result.get("canary_budget") or {}
        self.assertEqual(int(budget.get("attempted_total") or 0), 0, result)


if __name__ == "__main__":
    unittest.main()
