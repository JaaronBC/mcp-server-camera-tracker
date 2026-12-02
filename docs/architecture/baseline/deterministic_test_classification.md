# Stage 0 Deterministic Regression Classification (Complete Reconciliation)

This reconciliation covers all 73 inventoried test modules from `test_inventory_recomputed.txt`.

## Stage 0 Safety Rules Applied

- No production code changes.
- No test code changes.
- No webcam activation.
- No real provider calls.
- No performance benchmark runs.

## Field Definitions

- **Module path**: test module file.
- **Classification**: deterministic unit/offline integration/live-provider/etc.
- **Execution prerequisites**: env vars/files/fixtures needed.
- **Executed (this verification)**: module was executed in this session.
- **Offline-safe**: module can be executed without live provider/webcam.
- **Compliant safe-run execution**: module included in the compliant Stage 0 safe baseline execution.
- **Exclusion reason**: present only for excluded modules.

## Summary Counts

- Total discovered modules: `73`
- Executed during this verification (all runs): `73`
- Executed in compliant safe run: `71`
- Excluded from compliant safe run: `2`
- Modules with non-passing outcome in compliant safe run: `1`

## Per-Module Records

### A) Offline-safe modules executed in compliant safe run (PASS)

Record values for every module in this section:

- Classification: deterministic/offline (module-specific domain listed)
- Execution prerequisites: local repo fixtures only (or local multiprocessing/asyncio for mocked scheduler modules)
- Executed (this verification): `Yes`
- Offline-safe: `Yes`
- Compliant safe-run execution: `Yes`
- Outcome: `PASS`

- `tests/test_agent_coordinator.py` (deterministic integration)
- `tests/test_calibration.py` (perception/util deterministic)
- `tests/test_dashboard_rendering.py` (dashboard deterministic)
- `tests/test_dashboard_tracking_loop.py` (dashboard deterministic)
- `tests/test_detect_objects_shutdown.py` (deterministic shutdown path)
- `tests/test_geometry.py` (perception/util deterministic)
- `tests/test_historical_model_depth_evidence.py` (perception deterministic)
- `tests/test_identity_reassociation_consumer.py` (identity offline integration)
- `tests/test_identity_reassociation_intents.py` (identity offline integration)
- `tests/test_identity_reassociation_offline_e2e.py` (identity offline integration)
- `tests/test_identity_snapshot_bridge.py` (identity deterministic)
- `tests/test_latency_instrumentation.py` (observability deterministic)
- `tests/test_live_tracking_display.py` (dashboard deterministic; no webcam activation in test)
- `tests/test_llm_output_limits.py` (contract/limits deterministic)
- `tests/test_main_agent_ops.py` (entrypoint/runtime deterministic)
- `tests/test_main_cli.py` (entrypoint/runtime deterministic)
- `tests/test_model_depth_runtime.py` (perception deterministic)
- `tests/test_non_reasoning_live_verification_adapter.py` (offline integration with fixtures)
- `tests/test_observation_autonomy_cycle.py` (observation offline integration)
- `tests/test_observation_evidence_consumption.py` (observation deterministic)
- `tests/test_observation_evidence_preflight.py` (observation deterministic)
- `tests/test_observation_mcp_tools.py` (observation tool contracts)
- `tests/test_observation_provider_harness_preflight.py` (preflight-only; provider calls suppressed)
- `tests/test_observation_scheduler_integration.py` (observation offline integration)
- `tests/test_observation_visual_budget_integration.py` (observation/provider-budget offline integration)
- `tests/test_observation_visual_verification.py` (observation deterministic)
- `tests/test_orchestration_agent_ops.py` (orchestration deterministic)
- `tests/test_orchestration_calibration.py` (orchestration deterministic)
- `tests/test_orchestration_control.py` (orchestration deterministic)
- `tests/test_orchestration_health.py` (orchestration deterministic)
- `tests/test_orchestration_identity_snapshot_tool.py` (orchestration deterministic)
- `tests/test_orchestration_metrics.py` (orchestration deterministic)
- `tests/test_orchestration_process.py` (orchestration deterministic)
- `tests/test_orchestration_reasoning.py` (orchestration deterministic)
- `tests/test_orchestration_visual_tracking.py` (orchestration deterministic)
- `tests/test_phase1_video_identity_continuity.py` (offline fixture/video-evidence integration)
- `tests/test_provider_call_budget.py` (provider budget deterministic)
- `tests/test_reasoning_tool_wrappers.py` (reasoning deterministic)
- `tests/test_stage_d_tracking_integration.py` (tracking offline integration)
- `tests/test_tracking_agent_baseline_runner.py` (tracking deterministic)
- `tests/test_tracking_agent_phase1_observation_collaboration.py` (tracking/observation offline integration)
- `tests/test_tracking_decision_contract.py` (tracking IPC contract deterministic)
- `tests/test_tracking_decision_followup.py` (tracking deterministic)
- `tests/test_tracking_decision_ipc_execution.py` (tracking IPC deterministic)
- `tests/test_tracking_decision_ipc_transport.py` (tracking IPC deterministic)
- `tests/test_tracking_decision_lifecycle_e2e.py` (tracking IPC offline integration)
- `tests/test_tracking_estimate_proposals.py` (tracking deterministic)
- `tests/test_tracking_estimate_validation.py` (tracking deterministic)
- `tests/test_tracking_evidence_packaging.py` (tracking deterministic)
- `tests/test_tracking_evidence_protection_phase1.py` (tracking deterministic)
- `tests/test_tracking_frame_transformer.py` (tracking deterministic)
- `tests/test_tracking_identity_evidence_proposals.py` (tracking deterministic)
- `tests/test_tracking_identity_registry.py` (tracking deterministic)
- `tests/test_tracking_loop.py` (tracking deterministic)
- `tests/test_tracking_loop_missing_track_grace.py` (tracking deterministic)
- `tests/test_tracking_observation_feedback.py` (tracking deterministic)
- `tests/test_tracking_prediction_detection_advisories.py` (tracking deterministic)
- `tests/test_tracking_prediction_evidence_runtime.py` (tracking deterministic)
- `tests/test_tracking_runtime_exception_sanitization.py` (tracking deterministic)
- `tests/test_tracking_runtime_support_metrics.py` (tracking deterministic)
- `tests/test_tracking_scheduler_benchmark_accounting.py` (mocked scheduler correctness; non-performance)
- `tests/test_tracking_scheduler_benchmark_deadlock_regression.py` (mocked scheduler correctness; non-performance)
- `tests/test_tracking_scheduler_canary_auth_resolution.py` (auth/config resolution deterministic)
- `tests/test_tracking_scheduler_lifecycle_integration.py` (tracking deterministic)
- `tests/test_tracking_vlm_attempt_diagnostics.py` (tracking deterministic)
- `tests/test_verification_queue_live_integration.py` (offline integration; simulated sessions)
- `tests/test_verification_queue_precheck_diagnostics.py` (verification deterministic)
- `tests/test_verification_queue_runtime.py` (verification deterministic)
- `tests/test_visual_tracking_runtime.py` (tracking deterministic)
- `tests/test_visual_verification_contracts.py` (contract deterministic)

### B) Offline-safe module executed in compliant safe run (NON-PASS)

Record values:

- Classification: harness integration compatibility
- Execution prerequisites: `/tmp/mcp_camera_tracker_runs/run_tracking_only_harness.py` must be present
- Executed (this verification): `Yes`
- Offline-safe: `Yes`
- Compliant safe-run execution: `Yes`
- Outcome: `ERROR` (`56` errors)
- Failure characterization: harness interface mismatch (missing expected symbols such as `_build_paths`, `_milestone_state`, `RUN_DIR`, and callable `main` shape)

- `tests/test_tracking_only_harness_controls.py`

### C) Modules excluded from compliant safe run (explicitly justified)

#### `tests/test_orchestration_reasoning_live_llm.py`

- Classification: live-provider integration
- Execution prerequisites: `RUN_LIVE_LLM_TESTS=1` and `OPENROUTER_API_KEY`
- Executed (this verification): `Yes` (exploratory run)
- Offline-safe: `No`
- Compliant safe-run execution: `No`
- Outcome in exploratory run: `SKIP` (prereq-gated)
- Exclusion reason: requires live-provider enablement/credentials and is outside Stage 0 offline-safe execution scope.

#### `tests/test_tracking_scheduler_canary_real_provider.py`

- Classification: provider canary integration
- Execution prerequisites: canary mode inputs; live/offline-real-client pathways present
- Executed (this verification): `Yes` (exploratory run)
- Offline-safe: `No`
- Compliant safe-run execution: `No`
- Outcome in exploratory run: `PASS`, but outbound provider HTTP requests were observed
- Exclusion reason: provider-bound behavior conflicts with Stage 0 no-provider-call restriction.

## Notes

- Complex runtime modules were not excluded solely for complexity; they were included when offline-safe.
- Mocked scheduler correctness modules were included; performance benchmarking execution was not used as a gate criterion.
