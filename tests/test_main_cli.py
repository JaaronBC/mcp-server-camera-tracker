# Handles test main cli behavior.
from __future__ import annotations

import importlib
import os
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

import main
from camera_tracker.agents.orchestration.runtime import app as runtime_app


class TestMainCliArgs(unittest.TestCase):
    def test_parse_cli_args_defaults(self) -> None:
        # Performs test parse cli args defaults logic.
        with patch.dict("main.os.environ", {}, clear=False):
            options = main.parse_cli_args([])
        self.assertFalse(options.no_startup_depth_snapshot)
        self.assertFalse(options.quiet_startup_banner)
        self.assertFalse(options.disable_agent_ops_heartbeat)
        self.assertEqual(options.agent_ops_interval_seconds, 10)
        self.assertEqual(options.agent_ops_max_tracks, 10)
        self.assertEqual(options.agent_ops_summary_every_cycles, 5)
        self.assertEqual(options.agent_ops_summary_window_size, 100)
        self.assertFalse(options.disable_depth_coverage_summary)
        self.assertEqual(options.depth_coverage_summary_every_cycles, 5)
        self.assertEqual(options.depth_coverage_sample_limit, 50)
        self.assertEqual(options.handoff_degraded_warn_rate, 0.1)
        self.assertEqual(options.handoff_degraded_critical_rate, 0.3)
        self.assertIsNone(main.load_config([]).video_path)

    def test_video_path_option_is_added_to_runtime_config(self) -> None:
        # A supplied file path is retained for startup tracking.
        config = main.load_config(["--video-path", "sample.mp4"])
        self.assertEqual(config.video_path, "sample.mp4")

    def test_user_main_prompts_and_uses_webcam_when_selected(self) -> None:
        with (
            patch("main.sys.argv", ["main.py"]),
            patch("main.cli_main") as cli_main_mock,
            patch("builtins.input", side_effect=["0"]) as input_mock,
        ):
            main.user_main()

        cli_main_mock.assert_called_once_with([])
        input_mock.assert_called_once()

    def test_user_main_direct_startup_flag_skips_prompt(self) -> None:
        with (
            patch("main.sys.argv", ["main.py", "--direct-startup"]),
            patch("main.cli_main") as cli_main_mock,
            patch("builtins.input") as input_mock,
        ):
            main.user_main()

        cli_main_mock.assert_called_once_with([])
        input_mock.assert_not_called()

    def test_user_main_prompts_and_uses_video_when_selected(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            sample_file = Path(temp_dir) / "sample.mp4"
            sample_file.write_bytes(b"video")
            with (
                patch("main.sys.argv", ["main.py"]),
                patch("main.cli_main") as cli_main_mock,
                patch("builtins.input", side_effect=["1", str(sample_file)]) as input_mock,
            ):
                main.user_main()

        cli_main_mock.assert_called_once_with(["--video-path", str(sample_file)])
        self.assertEqual(input_mock.call_count, 2)

    def test_user_main_forwards_cli_args_when_video_path_is_explicit(self) -> None:
        with (
            patch("main.sys.argv", ["main.py", "--video-path", "sample.mp4"]),
            patch("main.cli_main") as cli_main_mock,
            patch("builtins.input") as input_mock,
        ):
            main.user_main()

        cli_main_mock.assert_called_once_with(["--video-path", "sample.mp4"])
        input_mock.assert_not_called()

    def test_user_main_runs_partner_identification_demo_from_flag(self) -> None:
        with (
            patch("main.sys.argv", ["main.py", "--partner-identification-demo"]),
            patch("main._run_partner_identification_demo", return_value=0) as demo_mock,
            patch("main.cli_main") as cli_main_mock,
            patch("builtins.input") as input_mock,
        ):
            main.user_main()

        demo_mock.assert_called_once_with()
        cli_main_mock.assert_not_called()
        input_mock.assert_not_called()

    def test_user_main_rejects_demo_flag_combined_with_video_path(self) -> None:
        with (
            patch("main.sys.argv", ["main.py", "--partner-identification-demo", "--video-path", "sample.mp4"]),
            patch("main._run_partner_identification_demo") as demo_mock,
            patch("main.cli_main") as cli_main_mock,
        ):
            with self.assertRaises(SystemExit) as error:
                main.user_main()

        self.assertEqual(error.exception.code, 2)
        demo_mock.assert_not_called()
        cli_main_mock.assert_not_called()

    def test_user_main_exits_when_no_interactive_input_available(self) -> None:
        with (
            patch("main.sys.argv", ["main.py"]),
            patch("builtins.input", side_effect=EOFError),
            patch("main.cli_main") as cli_main_mock,
        ):
            with self.assertRaises(SystemExit) as error:
                main.user_main()

        self.assertEqual(error.exception.code, 2)
        cli_main_mock.assert_not_called()

    def test_user_main_rejects_removed_prompt_choice_for_partner_demo(self) -> None:
        with (
            patch("main.sys.argv", ["main.py"]),
            patch("builtins.input", side_effect=["2"]),
            patch("main.cli_main") as cli_main_mock,
        ):
            with self.assertRaises(SystemExit) as error:
                main.user_main()

        self.assertEqual(error.exception.code, 2)
        cli_main_mock.assert_not_called()

    def test_user_main_exits_when_video_path_input_is_cancelled(self) -> None:
        with (
            patch("main.sys.argv", ["main.py"]),
            patch("builtins.input", side_effect=["1", EOFError]),
            patch("main.cli_main") as cli_main_mock,
        ):
            with self.assertRaises(SystemExit) as error:
                main.user_main()

        self.assertEqual(error.exception.code, 2)
        cli_main_mock.assert_not_called()

    def test_parse_cli_args_agent_ops_overrides(self) -> None:
        # Performs test parse cli args agent ops overrides logic.
        options = main.parse_cli_args(
            [
                "--disable-agent-ops-heartbeat",
                "--agent-ops-interval-seconds",
                "2.5",
                "--agent-ops-max-tracks",
                "4",
                "--agent-ops-summary-every-cycles",
                "3",
                "--agent-ops-summary-window-size",
                "50",
                "--no-startup-depth-snapshot",
                "--quiet-startup-banner",
                "--disable-depth-coverage-summary",
                "--depth-coverage-summary-every-cycles",
                "7",
                "--depth-coverage-sample-limit",
                "120",
                "--handoff-degraded-warn-rate",
                "0.2",
                "--handoff-degraded-critical-rate",
                "0.6",
            ]
        )
        self.assertTrue(options.no_startup_depth_snapshot)
        self.assertTrue(options.quiet_startup_banner)
        self.assertTrue(options.disable_agent_ops_heartbeat)
        self.assertEqual(options.agent_ops_interval_seconds, 2.5)
        self.assertEqual(options.agent_ops_max_tracks, 4)
        self.assertEqual(options.agent_ops_summary_every_cycles, 3)
        self.assertEqual(options.agent_ops_summary_window_size, 50)
        self.assertTrue(options.disable_depth_coverage_summary)
        self.assertEqual(options.depth_coverage_summary_every_cycles, 7)
        self.assertEqual(options.depth_coverage_sample_limit, 120)
        self.assertEqual(options.handoff_degraded_warn_rate, 0.2)
        self.assertEqual(options.handoff_degraded_critical_rate, 0.6)

    def test_parse_cli_args_handoff_thresholds_from_env(self) -> None:
        # Performs test parse cli args handoff thresholds from env logic.
        with patch.dict(
            "main.os.environ",
            {
                "HANDOFF_DEGRADED_WARN_RATE": "0.15",
                "HANDOFF_DEGRADED_CRITICAL_RATE": "0.45",
            },
            clear=False,
        ):
            options = main.parse_cli_args([])

        self.assertEqual(options.handoff_degraded_warn_rate, 0.15)
        self.assertEqual(options.handoff_degraded_critical_rate, 0.45)

    def test_parse_cli_args_rejects_non_positive_values(self) -> None:
        # Performs test parse cli args rejects non positive values logic.
        with self.assertRaises(SystemExit):
            main.parse_cli_args(["--agent-ops-interval-seconds", "0"])
        with self.assertRaises(SystemExit):
            main.parse_cli_args(["--agent-ops-max-tracks", "0"])
        with self.assertRaises(SystemExit):
            main.parse_cli_args(["--agent-ops-summary-every-cycles", "-1"])
        with self.assertRaises(SystemExit):
            main.parse_cli_args(["--agent-ops-summary-window-size", "0"])
        with self.assertRaises(SystemExit):
            main.parse_cli_args(["--depth-coverage-summary-every-cycles", "-1"])
        with self.assertRaises(SystemExit):
            main.parse_cli_args(["--depth-coverage-sample-limit", "0"])
        with self.assertRaises(SystemExit):
            main.parse_cli_args(["--handoff-degraded-warn-rate", "-0.1"])
        with self.assertRaises(SystemExit):
            main.parse_cli_args(["--handoff-degraded-critical-rate", "1.1"])
        with self.assertRaises(SystemExit):
            main.parse_cli_args(
                [
                    "--handoff-degraded-warn-rate",
                    "0.5",
                    "--handoff-degraded-critical-rate",
                    "0.4",
                ]
            )

    def test_verification_request_timeout_env_config(self) -> None:
        with patch.dict(os.environ, {}, clear=False):
            os.environ.pop("VERIFICATION_REQUEST_TIMEOUT_SECONDS", None)
            importlib.reload(main)
            self.assertEqual(main.VERIFICATION_REQUEST_TIMEOUT_SECONDS, 8.0)

        with patch.dict(os.environ, {"VERIFICATION_REQUEST_TIMEOUT_SECONDS": "20.0"}, clear=False):
            importlib.reload(main)
            self.assertEqual(main.VERIFICATION_REQUEST_TIMEOUT_SECONDS, 20.0)

        invalid_values = ["0", "-1", "nan", "inf", "-inf", "not-a-number"]
        for invalid in invalid_values:
            with self.subTest(invalid=invalid):
                with patch.dict(os.environ, {"VERIFICATION_REQUEST_TIMEOUT_SECONDS": invalid}, clear=False):
                    with self.assertRaisesRegex(
                        ValueError,
                        "VERIFICATION_REQUEST_TIMEOUT_SECONDS",
                    ):
                        importlib.reload(main)

        with patch.dict(os.environ, {}, clear=False):
            os.environ.pop("VERIFICATION_REQUEST_TIMEOUT_SECONDS", None)
            importlib.reload(main)

    def test_tracking_decision_startup_normalizes_one_sided_request_enablement(self) -> None:
        with patch.dict(
            "main.os.environ",
            {
                "PHASE2D_TRACKING_DECISION_IPC_ENABLED": "0",
                "PHASE2D_TRACKING_DECISION_REQUEST_ENABLED": "1",
            },
            clear=False,
        ):
            diagnostics = main._normalize_tracking_decision_startup_configuration()
            normalized_request_env = main.os.environ["PHASE2D_TRACKING_DECISION_REQUEST_ENABLED"]
            normalized_observation_env = main.os.environ["OBSERVATION_TOOL_REQUESTS_ENABLED"]

        self.assertEqual(diagnostics["compatibility_status"], "normalized_request_disabled_without_ipc")
        self.assertFalse(diagnostics["phase2d_tracking_decision_request_enabled"])
        self.assertEqual(normalized_request_env, "0")
        self.assertEqual(normalized_observation_env, "0")
        self.assertIn("request_producer_disabled_because_ipc_consumer_disabled", diagnostics["diagnostics"])

    def test_tracking_decision_startup_prefers_phase2d_request_env(self) -> None:
        with patch.dict(
            "main.os.environ",
            {
                "PHASE2D_TRACKING_DECISION_IPC_ENABLED": "1",
                "PHASE2D_TRACKING_DECISION_REQUEST_ENABLED": "0",
                "OBSERVATION_TOOL_REQUESTS_ENABLED": "1",
            },
            clear=False,
        ):
            diagnostics = main._normalize_tracking_decision_startup_configuration()
            normalized_request_env = main.os.environ["PHASE2D_TRACKING_DECISION_REQUEST_ENABLED"]
            normalized_observation_env = main.os.environ["OBSERVATION_TOOL_REQUESTS_ENABLED"]

        self.assertEqual(diagnostics["compatibility_status"], "compatible")
        self.assertFalse(diagnostics["phase2d_tracking_decision_request_enabled"])
        self.assertEqual(diagnostics["phase2d_tracking_decision_request_enabled_source"], "phase2d_request_enabled")
        self.assertEqual(normalized_request_env, "0")
        self.assertEqual(normalized_observation_env, "0")

        contracts = diagnostics.get("runtime_structured_response_contracts", {})
        tracking_contract = contracts.get("tracking", {})
        observation_contract = contracts.get("observation", {})

        self.assertIsInstance(tracking_contract.get("model_identifier"), str)
        self.assertIn(tracking_contract.get("model_identifier_source"), {"environment", "default"})
        self.assertIsInstance(tracking_contract.get("max_output_tokens"), int)
        self.assertIsNone(tracking_contract.get("response_format"))
        self.assertEqual(
            tracking_contract.get("schema_enforcement_mode"),
            "decision_contract_and_evidence_reference_validation",
        )

        self.assertIsInstance(observation_contract.get("model_identifier"), str)
        self.assertIn(observation_contract.get("model_identifier_source"), {"environment", "default"})
        self.assertIsInstance(observation_contract.get("max_output_tokens"), int)
        self.assertIsNone(observation_contract.get("response_format"))
        self.assertEqual(
            observation_contract.get("schema_enforcement_mode"),
            "normalize_and_validate_observation_decision_contract",
        )

    def test_tracking_decision_startup_reports_env_overrides_for_contract_config(self) -> None:
        with patch.dict(
            "main.os.environ",
            {
                "TRACKING_AGENT_MODEL": "vertex_ai/gemini-3.5-flash-lite",
                "OBSERVATION_AGENT_MODEL": "vertex_ai/gemini-3.5-flash-lite",
                "TRACKING_AGENT_MAX_OUTPUT_TOKENS": "768",
                "OBSERVATION_AGENT_MAX_OUTPUT_TOKENS": "1024",
                "TRACKING_AGENT_COMPACT_DECISION_MODE": "1",
                "TRACKING_AGENT_REQUIRE_DECISION": "1",
            },
            clear=False,
        ):
            diagnostics = main._normalize_tracking_decision_startup_configuration()

        contracts = diagnostics.get("runtime_structured_response_contracts", {})
        tracking_contract = contracts.get("tracking", {})
        observation_contract = contracts.get("observation", {})

        self.assertEqual(tracking_contract.get("model_identifier"), "vertex_ai/gemini-3.5-flash-lite")
        self.assertEqual(tracking_contract.get("model_identifier_source"), "environment")
        self.assertEqual(tracking_contract.get("max_output_tokens"), 768)
        self.assertEqual(tracking_contract.get("max_output_tokens_source"), "environment")
        self.assertTrue(tracking_contract.get("compact_decision_mode_enabled"))
        self.assertTrue(tracking_contract.get("decision_required"))

        self.assertEqual(observation_contract.get("model_identifier"), "vertex_ai/gemini-3.5-flash-lite")
        self.assertEqual(observation_contract.get("model_identifier_source"), "environment")
        self.assertEqual(observation_contract.get("max_output_tokens"), 1024)
        self.assertEqual(observation_contract.get("max_output_tokens_source"), "environment")

    def test_resolve_authoritative_server_environment_sets_tracking_detection_model_default(self) -> None:
        if not main.AUTHORITATIVE_TRACKING_DETECTION_MODEL_DEFAULT_PATH.is_file():
            self.skipTest("default drone detection model artifact missing")
        default_model_path = str(main.AUTHORITATIVE_TRACKING_DETECTION_MODEL_DEFAULT_PATH.resolve())
        with patch.dict("main.os.environ", {}, clear=False):
            server_env, diagnostics = main._resolve_authoritative_server_environment()

        self.assertEqual(
            server_env.get("TRACKING_DETECTION_MODEL_PATH"),
            default_model_path,
        )
        model_diagnostics = diagnostics.get("models", {})
        self.assertEqual(
            model_diagnostics.get("TRACKING_DETECTION_MODEL_PATH", {}).get("source"),
            "authoritative_default",
        )

    def test_resolve_authoritative_server_environment_enables_partner_identification_by_default(self) -> None:
        with patch.dict("main.os.environ", {}, clear=False):
            server_env, diagnostics = main._resolve_authoritative_server_environment()

        self.assertEqual(server_env.get("PARTNER_IDENTIFICATION_ENABLED"), "1")
        model_diagnostics = diagnostics.get("models", {})
        self.assertEqual(
            model_diagnostics.get("PARTNER_IDENTIFICATION_ENABLED", {}).get("source"),
            "authoritative_default",
        )

    def test_resolve_authoritative_server_environment_enables_feature_flags_by_default(self) -> None:
        with patch.dict("main.os.environ", {}, clear=True):
            server_env, diagnostics = main._resolve_authoritative_server_environment()

        self.assertEqual(server_env.get("PHASE2D_TRACKING_DECISION_IPC_ENABLED"), "1")
        self.assertEqual(server_env.get("IDENTITY_REGISTRY_ENABLED"), "1")
        self.assertEqual(server_env.get("PHASE2D_IDENTITY_REASSOCIATION_ENABLED"), "1")
        self.assertEqual(server_env.get("IDENTITY_REASSOCIATION_INTENT_ENABLED"), "1")
        self.assertIsNone(server_env.get("TRACKING_MODEL_DEPTH_ENABLED"))
        feature_flag_diagnostics = diagnostics.get("feature_flags", {})
        self.assertEqual(
            feature_flag_diagnostics.get("PHASE2D_TRACKING_DECISION_IPC_ENABLED", {}).get("source"),
            "authoritative_default",
        )
        self.assertNotIn("TRACKING_MODEL_DEPTH_ENABLED", feature_flag_diagnostics)

    def test_resolve_authoritative_server_environment_respects_explicit_tracking_model_depth_flag(self) -> None:
        with patch.dict("main.os.environ", {"TRACKING_MODEL_DEPTH_ENABLED": "1"}, clear=True):
            server_env, diagnostics = main._resolve_authoritative_server_environment()

        self.assertEqual(server_env.get("TRACKING_MODEL_DEPTH_ENABLED"), "1")
        feature_flag_diagnostics = diagnostics.get("feature_flags", {})
        self.assertNotIn("TRACKING_MODEL_DEPTH_ENABLED", feature_flag_diagnostics)


class TestShutdownLifecycle(unittest.IsolatedAsyncioTestCase):
    async def test_run_system_with_config_attempts_services_stop_when_operator_stop_fails(self) -> None:
        config = runtime_app.RuntimeConfig(
            show_startup_banner=False,
            show_startup_depth_snapshot=False,
            show_startup_pipeline_contract_snapshot=False,
            enable_agent_ops_heartbeat=False,
            agent_ops_interval_seconds=10.0,
            agent_ops_max_tracks=10,
            agent_ops_summary_every_cycles=5,
            agent_ops_summary_window_size=100,
            handoff_degraded_warn_rate=0.1,
            handoff_degraded_critical_rate=0.3,
            depth_coverage_summary_enabled=False,
            depth_coverage_summary_every_cycles=5,
            depth_coverage_sample_limit=50,
        )

        services = SimpleNamespace(
            tracking_agent="tracking_agent",
            observation_agent="observation_agent",
            reasoning_agent="reasoning_agent",
            observation_source=object(),
            session=object(),
            startup_report={"startup_agent_ops_enabled": False},
            start=AsyncMock(return_value=None),
            stop=AsyncMock(return_value=None),
        )

        operator = SimpleNamespace(
            run=AsyncMock(return_value=None),
            stop=AsyncMock(side_effect=RuntimeError("operator stop failed")),
        )

        with (
            patch("main.runtime_app.configure_logging", return_value=MagicMock()),
            patch("main.runtime_app.initialize_services", AsyncMock(return_value=services)),
            patch("main.runtime_app.RuntimeLoopCoordinator", return_value=MagicMock()),
            patch("main.runtime_app.OrchestrationAgent", return_value=operator),
            patch(
                "main._collect_startup_component_statuses",
                AsyncMock(return_value={"components": {}}),
            ),
        ):
            with self.assertRaisesRegex(RuntimeError, "operator stop failed"):
                await main.run_system_with_config(config)

        services.stop.assert_awaited_once()
        operator.stop.assert_awaited_once()

    async def test_runtime_services_stop_attempts_stdio_after_session_stop_failure(self) -> None:
        config = runtime_app.RuntimeConfig(
            show_startup_banner=False,
            show_startup_depth_snapshot=False,
            show_startup_pipeline_contract_snapshot=False,
            enable_agent_ops_heartbeat=False,
            agent_ops_interval_seconds=10.0,
            agent_ops_max_tracks=10,
            agent_ops_summary_every_cycles=5,
            agent_ops_summary_window_size=100,
            handoff_degraded_warn_rate=0.1,
            handoff_degraded_critical_rate=0.3,
            depth_coverage_summary_enabled=False,
            depth_coverage_summary_every_cycles=5,
            depth_coverage_sample_limit=50,
        )
        services = runtime_app.RuntimeServices(
            config,
            MagicMock(),
            server_path=main.SERVER_PATH,
            python_executable="python",
            stdio_client_fn=MagicMock(),
            client_session_cls=MagicMock(),
            startup_runner=AsyncMock(return_value=None),
        )

        session_context = MagicMock()
        session_context.__aexit__ = AsyncMock(side_effect=RuntimeError("session close failed"))
        stdio_context = MagicMock()
        stdio_context.__aexit__ = AsyncMock(return_value=None)

        services._session_context = session_context
        services._stdio_context = stdio_context
        services.session = object()
        services.observation_source = object()

        with self.assertRaisesRegex(RuntimeError, "session close failed"):
            await services.stop()

        session_context.__aexit__.assert_awaited_once_with(None, None, None)
        stdio_context.__aexit__.assert_awaited_once_with(None, None, None)
        self.assertIsNone(services._session_context)
        self.assertIsNone(services._stdio_context)
        self.assertIsNone(services.session)
        self.assertIsNone(services.observation_source)


if __name__ == "__main__":
    unittest.main()
