# Function-Level Simplification Inventory

Date: 2026-12-01  
Method: Static extraction of top-level function spans (`def`/`async def`) in target modules.

## `main.py` (992 LOC)

Largest span candidates:

- `352-583` (~232 lines): `_run_tracking_decision_ipc_mcp_cycle`
- `693-850` (~158 lines): `monitor_movement`
- `885-934` (~50 lines): `run_system_with_config`

Simplification plan:

- Extract IPC request validation, dispatch, and result persistence into dedicated runtime service module.
- Move env/config resolution helpers into centralized settings layer.
- Keep `main.py` as thin composition root + CLI argument adapter.

## `agents/dashboard/tracking_loop.py` (4133 LOC)

Largest span candidates:

- `2434-2955` (~522 lines): `_consume_tracking_decision_results_if_enabled`
- `969-1362` (~394 lines): `_apply_tracking_agent_runtime_cycle`
- `1636-1983` (~348 lines): `_build_prediction_detection_advisories`
- `3123-3459` (~337 lines): `_promote_and_prune_tracking_prediction_evidence`
- `3836-4133` (~298 lines): `run_live_tracking_loop`

Simplification plan:

- Split into submodules by lifecycle: capture/inference, scheduler, decision IPC, advisories, evidence output.
- Extract pure transformations (advisory generation, evidence promotion) from stateful loop/control code.
- Encapsulate lock-protected state transitions behind an explicit scheduler/queue service API.

## `agents/tracking/agent_tracking.py` (3108 LOC)

Largest span candidates:

- `977-2061` (~1085 lines): `_emit_tracking_vlm_observation_timing_diagnostic`
- `2261-2570` (~310 lines): `_normalize_compact_response_payload`
- `2918-3108` (~191 lines): `_normalize_proposal`
- `812-976` (~165 lines): `_emit_tracking_vlm_attempt_diagnostic`

Simplification plan:

- Separate diagnostics emission from decision/normalization logic.
- Isolate response normalization and validation into contract-focused module with table-driven validation.
- Centralize provider request assembly and retry/error classification with shared provider client.

## `agents/observation/agent_observation.py` (1480 LOC)

Largest span candidates:

- `1256-1480` (~225 lines): `verify_tracking_evidence_for_observation`
- `1072-1187` (~116 lines): `call_observation_agent_with_retry`
- `549-662` (~114 lines): `_build_visual_verification_envelope`
- `965-1071` (~107 lines): `invoke_llm_json_response`

Simplification plan:

- Move envelope construction and evidence validation into dedicated evidence/contract helper modules.
- Consolidate retry/backoff/invoke logic with tracking/reasoning shared provider stack.
- Keep observation-specific policy decisions local; move transport concerns out.

## `agents/reasoning/agent_reasoning.py` (360 LOC)

Largest span candidates:

- `263-360` (~98 lines): `call_reasoning_agent_with_retry`
- `173-262` (~90 lines): `invoke_llm_json_response`

Simplification plan:

- Minimal split: keep domain-specific payload validation in-file, move invoke/retry/client creation into shared provider utility.

## `agents/orchestration/tools/ops.py` (1824 LOC)

Largest span candidates:

- `735-1129` (~395 lines): `_evaluate_track_for_cycle`
- `1533-1770` (~238 lines): `summarize_agent_event_health`
- `1340-1504` (~165 lines): `run_reasoning_cycle_and_log`

Simplification plan:

- Split cycle evaluation into pure policy evaluators + side-effect orchestration wrapper.
- Decouple event summary/pruning from cycle execution path.
- Introduce structured event repository abstraction for read/append/prune flows.

## `agents/orchestration/tools/control.py` (536 LOC)

Largest span candidates:

- `397-443` (~47 lines): `dashboard_bootstrap`
- `322-364` (~43 lines): `restart_dashboard_and_wait_ready`
- `280-321` (~42 lines): `stop_dashboard_and_confirm`

Simplification plan:

- Keep mostly intact; reduce duplicate lifecycle wrappers by parameterized process-control helper.

## `agents/contracts.py` (1030 LOC)

Structure evidence:

- Dense schema classes (`GroundPoint` .. `TrackingObservationFeedbackArtifact`) with central contract role.

Simplification plan:

- Keep contract semantics stable.
- Split by bounded context: tracking observation contracts, verification contracts, feedback contracts.
- Add explicit schema version metadata once split.

## `agents/coordinator.py` (941 LOC)

Structure evidence:

- Single `AgentCoordinator` class drives multiple responsibilities.

Simplification plan:

- Decompose into policy modules: velocity/risk heuristics, handoff assembly, validation helpers.
- Preserve public coordinator interface while extracting pure deterministic logic.
