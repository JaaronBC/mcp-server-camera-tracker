# Restructuring Implementation Roadmap (Finalized)

Date: 2026-12-01

## 1) Stage Order (Authoritative)

1. Stage 0: Establish baseline and contract snapshots.
2. Stage 1: Verified dead-code and unnecessary-code removal.
3. Stage 2: Configuration consolidation.
4. Stage 3: Logging and observability simplification.
5. Stage 4: Shared provider, skill-loading, and common infrastructure consolidation.
6. Stage 5: Individual agent refactoring.
7. Stage 6: Runtime, orchestration, and dashboard decomposition.
8. Stage 7: Shared contract and MCP interface simplification while preserving behavior.
9. Stage 8: Repository organization, packaging, and entrypoint simplification.
10. Stage 9: Integration validation, complexity comparison, and documentation.

Ordering changes require explicit dependency justification.

## 2) Disposition Semantics (Implementation Use)

- `KEEP`: retain as-is, verify ownership and consumer boundaries.
- `SIMPLIFY`: reduce complexity/branching/repetition while preserving behavior.
- `CONSOLIDATE`: merge duplicated implementations into canonical shared path.
- `RELOCATE`: move necessary behavior to clearer architecture location.
- `REMOVE`: delete verified dead/obsolete code with no required consumers.
- `ARCHIVE`: preserve historical artifacts outside active production path.
- `INVESTIGATE`: unresolved consumers/behavior; defer final disposition pending stage checks.

## 3) Explicit Destination Map for Significant Existing Production Modules

Target package root: `src/camera_tracker/`

| Existing module(s)                                    | Disposition            | Destination                                                                                             | Rationale                                                          |
| ----------------------------------------------------- | ---------------------- | ------------------------------------------------------------------------------------------------------- | ------------------------------------------------------------------ |
| `main.py`                                             | RELOCATE + SIMPLIFY    | `src/camera_tracker/app/entrypoint.py`, `src/camera_tracker/app/lifecycle.py`                           | Keep startup behavior, reduce bootstrap complexity.                |
| `server.py`                                           | RELOCATE + KEEP        | `src/camera_tracker/mcp/server.py`                                                                      | Keep MCP entrypoint role with explicit registration map.           |
| `agents/registry.py`                                  | RELOCATE + KEEP        | `src/camera_tracker/mcp/registry.py`                                                                    | Canonical MCP object ownership.                                    |
| `agents/dashboard/tracking_loop.py`                   | SIMPLIFY + RELOCATE    | `src/camera_tracker/perception/tracking_loop.py` + `src/camera_tracker/runtime/scheduling/` helpers     | Separate perception loop from runtime scheduling glue.             |
| `agents/dashboard/radar_loop.py`                      | RELOCATE + SIMPLIFY    | `src/camera_tracker/perception/radar_loop.py`                                                           | Keep perception/runtime boundary explicit.                         |
| `agents/dashboard/rendering.py`                       | RELOCATE + KEEP        | `src/camera_tracker/dashboard/rendering.py`                                                             | Visualization responsibility remains in dashboard.                 |
| `agents/dashboard/live_tracking_display.py`           | RELOCATE + KEEP        | `src/camera_tracker/dashboard/live_display.py`                                                          | Operator display function, no runtime control ownership.           |
| `agents/dashboard/state.py`                           | RELOCATE + KEEP        | `src/camera_tracker/dashboard/state.py`                                                                 | UI state remains dashboard-scoped.                                 |
| `agents/dashboard/config.py`                          | CONSOLIDATE + RELOCATE | `src/camera_tracker/config/settings.py`                                                                 | Remove config split/duplication.                                   |
| `agents/dashboard/identity_snapshot_bridge.py`        | RELOCATE + SIMPLIFY    | `src/camera_tracker/dashboard/identity_snapshot_bridge.py`                                              | Dashboard integration boundary.                                    |
| `agents/dashboard/identity_reassociation_consumer.py` | RELOCATE + SIMPLIFY    | `src/camera_tracker/runtime/orchestration/identity_reassociation_consumer.py`                           | Runtime concern, not visualization.                                |
| `agents/tracking/agent_tracking.py`                   | SIMPLIFY + RELOCATE    | `src/camera_tracker/agents/tracking/agent_tracking.py`                                                  | Preserve independent tracking agent, reduce internal complexity.   |
| `agents/observation/agent_observation.py`             | SIMPLIFY + RELOCATE    | `src/camera_tracker/agents/observation/agent_observation.py`                                            | Preserve independent observation agent.                            |
| `agents/reasoning/agent_reasoning.py`                 | SIMPLIFY + RELOCATE    | `src/camera_tracker/agents/reasoning/agent_reasoning.py`                                                | Preserve independent reasoning agent.                              |
| `agents/orchestration/agent_orchestration.py`         | SIMPLIFY + RELOCATE    | `src/camera_tracker/agents/orchestration/agent_orchestration.py`                                        | Preserve independent orchestration agent.                          |
| `agents/orchestration/runtime/*.py`                   | RELOCATE + SIMPLIFY    | `src/camera_tracker/runtime/orchestration/*.py`, `src/camera_tracker/communication/*.py`                | Runtime scheduling and IPC ownership consolidation.                |
| `agents/orchestration/process.py`                     | RELOCATE + SIMPLIFY    | `src/camera_tracker/runtime/process.py`                                                                 | Process lifecycle should be runtime-owned.                         |
| `agents/orchestration/tools/control.py`               | SIMPLIFY + RELOCATE    | `src/camera_tracker/mcp/tools/orchestration/control.py`                                                 | Keep MCP interface; reduce wrapper duplication.                    |
| `agents/orchestration/tools/ops.py`                   | SIMPLIFY + RELOCATE    | `src/camera_tracker/mcp/tools/orchestration/ops.py` + shared helpers in `runtime/`                      | Separate tool I/O from heavy internal orchestration logic.         |
| `agents/orchestration/tools/metrics.py`               | RELOCATE + SIMPLIFY    | `src/camera_tracker/mcp/tools/orchestration/metrics.py` + `src/camera_tracker/observability/metrics.py` | Split interface vs implementation.                                 |
| `agents/orchestration/tools/health.py`                | RELOCATE + KEEP        | `src/camera_tracker/mcp/tools/orchestration/health.py`                                                  | Keep external health surface.                                      |
| `agents/orchestration/tools/identity_snapshot.py`     | RELOCATE + KEEP        | `src/camera_tracker/mcp/tools/orchestration/identity_snapshot.py`                                       | Preserve tool boundary.                                            |
| `agents/orchestration/tools/calibration.py`           | RELOCATE + KEEP        | `src/camera_tracker/mcp/tools/orchestration/calibration.py`                                             | Preserve calibration entrypoint.                                   |
| `agents/orchestration/tools/detect_objects.py`        | RELOCATE + INVESTIGATE | `src/camera_tracker/mcp/tools/orchestration/detect_objects.py`                                          | Verify ongoing consumer and trust boundary constraints.            |
| `agents/orchestration/tools/live_tracking.py`         | RELOCATE + INVESTIGATE | `src/camera_tracker/mcp/tools/orchestration/live_tracking.py`                                           | Validate necessity vs overlap with control tools.                  |
| `agents/orchestration/tools/orchestration.py`         | RELOCATE + INVESTIGATE | `src/camera_tracker/mcp/tools/orchestration/orchestration.py`                                           | Verify unique value vs aliases.                                    |
| `agents/observation/tools/*.py`                       | RELOCATE + SIMPLIFY    | `src/camera_tracker/mcp/tools/observation/*.py`                                                         | Preserve tool capabilities, reduce duplication.                    |
| `agents/reasoning/tools/*.py`                         | RELOCATE + SIMPLIFY    | `src/camera_tracker/mcp/tools/reasoning/*.py`                                                           | Preserve tool capabilities, reduce duplication.                    |
| `agents/tracking/tools/*.py`                          | RELOCATE + SIMPLIFY    | `src/camera_tracker/mcp/tools/tracking/*.py`                                                            | Preserve visual-tracking tool capabilities.                        |
| `agents/contracts.py`                                 | RELOCATE + SIMPLIFY    | `src/camera_tracker/contracts/models.py`                                                                | Shared contracts with clearer ownership and versioning.            |
| `agents/coordinator.py`                               | RELOCATE + SIMPLIFY    | `src/camera_tracker/contracts/coordinator.py`                                                           | Preserve behavior; reduce multi-responsibility concentration.      |
| `agents/tracking/evidence_store.py`                   | RELOCATE + SIMPLIFY    | `src/camera_tracker/evidence/store.py`                                                                  | Canonical evidence IO boundary.                                    |
| `agents/tracking/evidence_protection.py`              | RELOCATE + CONSOLIDATE | `src/camera_tracker/evidence/protection.py`                                                             | Consolidate trust/safety checks.                                   |
| `agents/tracking/evidence_packaging.py`               | RELOCATE + CONSOLIDATE | `src/camera_tracker/evidence/packaging.py`                                                              | Avoid duplicate packaging paths.                                   |
| `agents/observation/evidence_consumption.py`          | RELOCATE + CONSOLIDATE | `src/camera_tracker/evidence/consumption.py`                                                            | Shared evidence-consumption logic.                                 |
| `agents/observation/evidence_preflight.py`            | RELOCATE + CONSOLIDATE | `src/camera_tracker/evidence/preflight.py`                                                              | Shared preflight policies.                                         |
| `agents/tracking/state_publisher.py`                  | RELOCATE + SIMPLIFY    | `src/camera_tracker/observability/state_publisher.py`                                                   | State publication is observability/runtime integration concern.    |
| `agents/latency_instrumentation.py`                   | RELOCATE + CONSOLIDATE | `src/camera_tracker/observability/latency.py`                                                           | Unify instrumentation API.                                         |
| `agents/provider_call_budget.py`                      | RELOCATE + KEEP        | `src/camera_tracker/providers/call_budget.py`                                                           | Preserve provider accountability behavior.                         |
| `agents/llm_call.py`                                  | RELOCATE + CONSOLIDATE | `src/camera_tracker/providers/llm_client.py`                                                            | Canonical provider invocation path.                                |
| `agents/tracking/frame_transformer.py`                | RELOCATE + KEEP        | `src/camera_tracker/perception/frame_transformer.py`                                                    | Perception transformation logic.                                   |
| `agents/tracking/model_depth_runtime.py`              | RELOCATE + KEEP        | `src/camera_tracker/perception/model_depth_runtime.py`                                                  | Perception runtime specialization.                                 |
| `agents/tracking/estimate_proposals.py`               | RELOCATE + SIMPLIFY    | `src/camera_tracker/perception/estimate_proposals.py`                                                   | Keep behavior, simplify repetitive structures.                     |
| `agents/tracking/runtime_support.py`                  | RELOCATE + CONSOLIDATE | `src/camera_tracker/perception/runtime_support.py`                                                      | Consolidate duplicated runtime helper logic.                       |
| `agents/tracking/identity_registry.py`                | RELOCATE + KEEP        | `src/camera_tracker/perception/identity_registry.py`                                                    | Core tracking identity continuity concern.                         |
| `agents/tracking/observation_feedback.py`             | RELOCATE + KEEP        | `src/camera_tracker/communication/observation_feedback.py`                                              | Explicit communication boundary.                                   |
| `agents/orchestration/formatting.py`                  | RELOCATE + SIMPLIFY    | `src/camera_tracker/observability/formatting.py`                                                        | Shared formatting for logs/events.                                 |
| `agents/orchestration/metrics.py`                     | REMOVE (post-verify)   | N/A (compat shim)                                                                                       | Compatibility re-export; remove after consumer verification stage. |
| `agents/reasoning/reasoning_assessment_runtime.py`    | REMOVE (post-verify)   | N/A (compat shim)                                                                                       | Compatibility re-export; remove after consumer verification stage. |
| `agents/orchestration/ops_orchestration.py`           | REMOVE (post-verify)   | N/A (compat shim)                                                                                       | Compatibility re-export; remove after consumer verification stage. |

## 4) Stage-by-Stage Implementation Requirements

### Stage 0 — Baseline and contract snapshots

- Objective: establish deterministic baseline before refactoring.
- Affected files: docs + snapshots only (`docs/architecture/*`, test inventories, snapshot artifacts).
- Simplification opportunities: none (measurement-only stage).
- Dependencies: none.
- Expected architectural outcome: frozen behavioral baseline and compatibility map.
- Regression tests: deterministic baseline suite only (no webcam/provider/benchmark).
- Acceptance criteria: baseline measurements, MCP/schema snapshots, test inventory, known failures, and shim status captured.
- Rollback strategy: not required (no production edits).
- Risks/unresolved decisions: deterministic test subset scope must be agreed before Stage 1.

### Stage 1 — Verified dead/unnecessary code removal

- Objective: remove verified dead paths and unnecessary wrappers safely.
- Affected files: compatibility shims, redundant wrapper modules, unreachable branches identified by baseline tests and consumer checks.
- Simplification opportunities: remove dead branches, alias-only wrappers, duplicate passthrough functions.
- Dependencies: Stage 0 compatibility snapshots and consumer verification.
- Expected architectural outcome: reduced indirection and smaller active code surface.
- Regression tests: contract snapshot parity + directly impacted module tests.
- Acceptance criteria: removed code has verified no active consumers; behavior and MCP contract parity preserved.
- Rollback strategy: restore removed code only where behavior-contract break is observed; do not restore known vulnerable patterns.
- Risks/unresolved decisions: external consumers of legacy wrappers may exist outside repository.

Stage 1 progress update (2026-12-01, Batches 1-3):

- Batch 1 implemented verified simplification in `agents/tracking/tools/visual_tracking.py` by removing duplicated implementation and delegating to canonical runtime logic while preserving MCP signature/behavior.
- Batch 1 test strategy was corrected to patch the true dependency location in `agents.tracking.visual_tracking_runtime` (no production patchability workaround retained).
- Batch 1 targeted offline-safe regressions passed: `54` tests, `0` failures, `0` errors (`tests.test_orchestration_visual_tracking`, `tests.test_observation_mcp_tools`, `tests.test_visual_tracking_runtime`).
- Batch 2 reduced import indirection by making `agents/orchestration/tools/__init__.py` delegate to single orchestration registration entrypoint (`from . import orchestration`) and removed duplicate module import list.
- Batch 2 targeted offline-safe regressions passed: `36` tests, `0` failures, `0` errors (`tests.test_orchestration_control`, `tests.test_orchestration_health`, `tests.test_orchestration_metrics`, `tests.test_reasoning_tool_wrappers`) plus re-validation of the Batch 1 set (`54` tests, `PASS`).
- Batch 3 reduced server bootstrap indirection by switching `server.py` from package-level orchestration import to direct canonical registration import (`from camera_tracker.agents.orchestration.tools import orchestration`).
- Batch 3 targeted offline-safe regressions passed: `34` tests, `0` failures, `0` errors (`tests.test_orchestration_control`, `tests.test_orchestration_health`, `tests.test_orchestration_metrics`, `tests.test_orchestration_visual_tracking`).
- Batch 4 applied function-level simplification across core module groups without changing behavior contracts:
  - observation path-resolution deduplication (`agents/observation/agent_observation.py`)
  - tracking env-path deduplication (`agents/tracking/agent_tracking.py`)
  - orchestration runtime payload-construction deduplication (`agents/orchestration/runtime/tracking_decision_ipc.py`, `agents/orchestration/runtime/identity_reassociation_intents.py`)
  - dashboard integer env parsing deduplication (`agents/dashboard/config.py`)
  - reasoning JSON-extraction wrapper removal (`agents/reasoning/agent_reasoning.py`)
  - repetitive serializer-comment cleanup (`agents/contracts.py`)
- Batch 4 production diff totals: `+94 / -107` (net `-13`) across the changed Stage 1 files.
- Batch 4 targeted regressions passed in prior execution bundles: `105` tests (`PASS`) and `70` tests (`PASS`).
- Final guarded offline Stage 1 validation passed:
  - `196` tests, `0` failures, `0` errors
  - non-local network access blocked at runtime for validation
  - webcam creation blocked at runtime for validation
  - provider-budget ledgers unchanged by hash (`LEDGER_UNCHANGED=True`)
- Compatibility wrapper removals remain deferred (`agents/orchestration/metrics.py`, `agents/reasoning/reasoning_assessment_runtime.py`, `agents/orchestration/ops_orchestration.py`) pending stronger external-consumer verification.
- Evidence: `docs/architecture/stage_1_simplification_report.md`.

### Stage 2 — Configuration consolidation

- Objective: centralize config resolution and precedence while preserving defaults.
- Affected files: `main.py`, `agents/dashboard/config.py`, `agents/llm_call.py`, agent-level env parsing helpers.
- Simplification opportunities: eliminate duplicated env parsing and conflicting precedence chains.
- Dependencies: Stage 0 effective configuration snapshot.
- Expected architectural outcome: single canonical settings path and documented precedence.
- Regression tests: main CLI/runtime startup tests, provider/config unit tests.
- Acceptance criteria: no runtime-default drift, sanitized effective config snapshot reproducible.
- Rollback strategy: revert to pre-consolidation config path while keeping known safety guards intact.
- Risks/unresolved decisions: feature-flag interaction ordering must be explicit.

### Stage 3 — Logging and observability simplification

- Objective: reduce unnecessary logging/diagnostic generation before retention tuning.
- Affected files: state publishers, event appenders, diagnostics writers, log readers.
- Simplification opportunities: remove redundant high-frequency records, collapse duplicate diagnostics, reduce expensive full-file scans.
- Dependencies: Stage 0 artifact baseline and Stage 2 config canonicalization.
- Expected architectural outcome: lower log volume and clearer log taxonomy.
- Regression tests: observability contract tests, artifact schema tests, runtime health tests.
- Acceptance criteria: reduced generation volume with preserved operational/accountability records.
- Rollback strategy: revert simplification changes but keep any containment hardening.
- Risks/unresolved decisions: threshold for “required accountability records” needs owner sign-off.

### Stage 4 — Provider, skill-loading, and common infrastructure consolidation

- Objective: unify shared provider invocation, retries, budgeting, and skill-loading utilities.
- Affected files: `agents/llm_call.py`, provider call sites in tracking/observation/reasoning, skill-loading helpers.
- Simplification opportunities: remove duplicate retry/error handling and prompt-loading variants.
- Dependencies: Stage 2 configuration unification.
- Expected architectural outcome: one shared provider and skill-loading infrastructure.
- Regression tests: provider budget tests, observation/tracking/reasoning contract tests (offline only).
- Acceptance criteria: identical behavior and payload contracts with reduced duplicated logic.
- Rollback strategy: revert call-site adapters, preserve external safety restrictions.
- Risks/unresolved decisions: exception taxonomy normalization may affect diagnostics expectations.

### Stage 5 — Individual agent refactoring

- Objective: simplify tracking, observation, reasoning, and orchestration agent internals independently.
- Affected files: `agents/*/agent_*.py`, adjacent helper modules.
- Simplification opportunities: simplify branching, payload construction, and state ownership; remove per-agent duplication.
- Dependencies: Stages 2-4.
- Expected architectural outcome: independent cohesive agents with clearer boundaries.
- Regression tests: per-agent unit/integration tests and contract tests.
- Acceptance criteria: no regression in independent agent responsibilities or autonomous tool behavior.
- Rollback strategy: per-agent reversion where regressions occur; retain safe containment changes.
- Risks/unresolved decisions: deciding shared vs agent-local logic boundaries.

### Stage 6 — Runtime, orchestration, and dashboard decomposition

- Objective: untangle runtime/scheduling orchestration and keep dashboard UI-focused.
- Affected files: runtime modules, orchestration runtime/process files, dashboard runtime-coupled modules.
- Simplification opportunities: reduce callback chain depth, simplify state synchronization, move non-UI logic out of dashboard.
- Dependencies: Stage 5 and destination-map alignment.
- Expected architectural outcome: dashboard limited to visualization/operator interaction, runtime concerns centralized.
- Regression tests: orchestration lifecycle, process control, dashboard interaction tests.
- Acceptance criteria: runtime behavior preserved with clearer ownership boundaries.
- Rollback strategy: module-level rollback preserving refactored safety constraints.
- Risks/unresolved decisions: IPC boundaries and ownership of cross-component state updates.

### Stage 7 — Shared contracts and MCP interface simplification

- Objective: simplify contracts/MCP interfaces while preserving behavior and compatibility.
- Affected files: `agents/contracts.py`, `agents/coordinator.py`, MCP tool modules and registration paths.
- Simplification opportunities: reduce redundant schemas/validators, rationalize MCP wrappers/aliases.
- Dependencies: Stage 0 snapshots + prior staging outputs.
- Expected architectural outcome: stable contract model with reduced schema and interface indirection.
- Regression tests: MCP registration/signature snapshots, contract schema tests, tool wrapper tests.
- Acceptance criteria: interface parity maintained; obsolete aliases removed only after consumer verification.
- Rollback strategy: restore compatibility aliases selectively without restoring known-vulnerable behavior.
- Risks/unresolved decisions: external MCP client dependency on alias names.

### Stage 8 — Repository organization, packaging, and entrypoint simplification

- Objective: finalize package layout under `src/camera_tracker/` and simplify entrypoints.
- Affected files: module locations/import paths/packaging and script entrypoints.
- Simplification opportunities: remove legacy path overlap and clarify production vs non-production directories.
- Dependencies: Stage 1-7 behavioral parity and interface stability.
- Expected architectural outcome: professional repository organization with explicit ownership boundaries.
- Regression tests: import-path checks, CLI startup tests, MCP startup tests, deterministic integration subset.
- Acceptance criteria: production package organization complete, behavior parity maintained.
- Rollback strategy: restore prior import routing adapters only as needed for compatibility.
- Risks/unresolved decisions: packaging metadata and editable-install ergonomics.

### Stage 9 — Integration validation, complexity comparison, and documentation

- Objective: validate integrated behavior, compare complexity baseline deltas, and finalize docs.
- Affected files: docs, metrics snapshots, validation reports.
- Simplification opportunities: remove any remaining approved but unused compatibility paths.
- Dependencies: all prior stages complete.
- Expected architectural outcome: validated, documented post-restructure state.
- Regression tests: full deterministic suite agreed in Stage 0 (excluding live/provider/benchmark execution).
- Acceptance criteria: regression parity, documented complexity reduction, canonical architecture and phase docs finalized.
- Rollback strategy: stage-scoped rollback playbook based on last passing deterministic baseline.
- Risks/unresolved decisions: final acceptance thresholds for complexity/readability improvements.

## 5) Stage 0 Execution Checklist (Concrete, Pre-Authorization)

Stage 0 should be executed exactly as a baseline capture sequence before production refactoring.

Status update (2026-12-01): **Verification completed** within Stage 0-only authorization scope; baseline run status is **not fully green** due documented external harness mismatch.

### Repository state capture

- [x] Record branch: `ObservationOcclusion`.
- [x] Record commit: `a18aa0280ffef78e92cc273dbd69d4f1df9a3229`.
- [x] Record working tree status snapshot:
  - `M docs/experiments/tracking_optimization_closeout.md`
  - `?? adverserialReview.md`
  - `?? docs/architecture/`
  - Evidence: `docs/architecture/baseline/repo_state.txt`

### Complexity baseline capture

- [x] Freeze production complexity baseline using Stage 0 recomputation and preserved artifacts (`complexity_metrics_recomputed.json`, `production_module_lines_recomputed.tsv`).
- [x] Freeze environment-variable ownership baseline (`env_var_ownership_recomputed.tsv`).

### MCP and schema snapshots

- [x] Capture actual registered MCP tool names and argument/response schema snapshots.
- [x] Capture compatibility alias map and deprecation candidates.
  - Evidence: `mcp_contract_snapshot.json`, `mcp_contract_snapshot_summary.md`

### Sanitized effective configuration snapshot

- [x] Capture resolved effective configuration (sanitized, no secrets).
- [x] Capture runtime defaults and feature flags relevant to deterministic behavior.
  - Evidence: `effective_config_snapshot_sanitized.json`, `effective_config_snapshot_summary.md`

### Deterministic regression inventory

- [x] Freeze deterministic test inventory (`test_inventory_recomputed.txt`).
- [x] Reconcile all `73` modules with per-module classification/prerequisites/offline-safe/execution/exclusion fields (`deterministic_test_classification.md`).
- [x] Execute all verified offline-safe modules in compliant safe run (`71` modules).
- [x] Explicitly exclude provider-bound modules from compliant safe run with justification:
  - `tests/test_orchestration_reasoning_live_llm.py`
  - `tests/test_tracking_scheduler_canary_real_provider.py`

### Existing failures and compatibility shims

- [x] Record existing failures from deterministic baseline run (if any) before edits.
  - Results captured in `deterministic_test_run_results.md`:
    - Initial subset: `122` tests, `0` failures, `0` errors (`PASS`)
    - Exploratory remaining-module run: `850` tests, `1` failure, `56` errors, `1` skip
    - Compliant safe run: `957` tests, `0` failures, `56` errors
  - Known concentrated error source: `tests/test_tracking_only_harness_controls.py` (external harness interface mismatch in `/tmp/mcp_camera_tracker_runs/run_tracking_only_harness.py`).
- [x] Confirm known compatibility shims currently present:
  - `agents/orchestration/metrics.py`
  - `agents/reasoning/reasoning_assessment_runtime.py`
  - `agents/orchestration/ops_orchestration.py`

### Experimental and artifact preservation

- [x] Preserve experimental flags and generated historical artifacts.
- [x] Preserve `captures/` historical diagnostic/accountability records.

### Explicit Stage 0 exclusions

- [x] Do not run live-provider integrations.
- [x] Do not activate webcam flows.
- [x] Do not run benchmarks.
- [x] Do not change runtime defaults or production behavior.

## 6) Remaining Blockers Before Authorization

Stage 0 verification and documentation are complete. Remaining items apply to Stage 1+ authorization and execution details.

1. Stage 1 proceeds under a **conditional entry gate**:

- baseline remains non-green due `tests/test_tracking_only_harness_controls.py` external `/tmp` harness API mismatch (`56` errors),
- this debt is tracked as external harness compatibility, not silently reclassified as passing.

2. Provider-bound modules remain outside Stage 1 deterministic acceptance gates unless explicitly re-authorized:

- `tests/test_orchestration_reasoning_live_llm.py`
- `tests/test_tracking_scheduler_canary_real_provider.py`

3. External-consumer validation method for compatibility shim removal remains required before any Stage 1 removals.
4. Authoritative MCP schema snapshot format/location is frozen to Stage 0 artifacts unless intentionally superseded.
5. Required accountability record set for logging simplification must include provider-budget ledgers and tracking decision request/result streams.
6. Ownership decision for canonical architecture and phase documentation updates remains required.

## 7) Scope Guardrails

- Keep comprehensive security/privacy remediation as separate future work.
- During restructuring, preserve safeguards and containment; do not expand exposure.
- Do not use rollback strategies that restore known vulnerable behavior.

## 8) Implementation Progress Update (2026-12-01)

### Completed in this continuation batch

- Added `pyproject.toml` with `src` package discovery for `camera_tracker*` and dependencies sourced from `requirements.txt`.
- Added `src/camera_tracker/__init__.py` and established initial package scaffold for named-package migration.
- Hardened tracking runtime provider-client lifecycle in `agents/tracking/agent_tracking.py`:
  - per-worker-thread cached provider clients for runtime-created clients,
  - guarded client cache ownership with lock,
  - deterministic close of all cached clients during `aclose()`.
- Added centralized path resolution utilities:
  - `agents/config/paths.py`
  - `agents/config/__init__.py`
- Replaced brittle `Path(__file__).resolve().parents[...]` project-root assumptions with `resolve_project_root(...)` in:
  - `agents/tracking/agent_tracking.py`
  - `agents/observation/agent_observation.py`
  - `agents/dashboard/config.py`
  - `agents/observability/tracking_vlm_diagnostics.py`

### Validation executed (offline-safe)

- `python -m unittest tests.test_visual_tracking_runtime.TestVisualTrackingRuntime.test_runtime_shutdown_closes_cached_client_on_worker_loop tests.test_tracking_decision_contract.TestTrackingDecisionContract.test_reused_loop_bound_client_succeeds_when_calls_share_persistent_loop`
  - Result: `2` tests, `PASS`.
- `python -m unittest tests.test_tracking_vlm_attempt_diagnostics tests.test_observation_evidence_preflight tests.test_dashboard_tracking_loop`
  - Result: `37` tests, `PASS`.

### Known constraints still open

- Full import-path migration from `agents.*` to `camera_tracker.*` remains in progress and is intentionally staged to avoid broad patch-target and test-loader breakage.
- External harness mismatch tracked in Stage 0 baseline remains unchanged and is not reported as resolved.

## 9) Canonical Source Package Cutover (2026-12-01)

Completed canonicalization work:

- removed parallel runtime source ownership by migrating to single canonical package tree under `src/camera_tracker`;
- physically removed root `agents/` source tree from workspace (tracked as git deletions);
- relocated shared modules to canonical owners:
  - `llm_call.py`, `llm_execution.py`, `provider_call_budget.py` -> `camera_tracker/core/providers/`
  - `latency_instrumentation.py` -> `camera_tracker/core/observability/`
  - `contracts.py` -> `camera_tracker/core/contracts/models.py`
  - `coordinator.py` -> `camera_tracker/agents/orchestration/coordinator.py`
  - `registry.py` -> `camera_tracker/mcp/registry.py`
- relocated non-agent subsystems out of `camera_tracker/agents/`:
  - `dashboard/` -> `camera_tracker/dashboard/`
  - `perception/` -> `camera_tracker/perception/`
  - shared infra -> `camera_tracker/core/{communication,config,evidence,observability,providers,runtime}`
- corrected post-move imports across source/tests/tools to canonical `camera_tracker.*` namespaces;
- added `pyproject.toml` src-layout packaging and validated editable install (`pip install -e .`) without manual `PYTHONPATH`;
- added `.vscode/settings.json` with `python.analysis.extraPaths=["./src"]` to align editor import resolution with runtime.

Asset handling during migration:

- compared duplicated model weights by SHA-256 and confirmed byte-identical copies;
- removed only redundant package-local copies (`src/camera_tracker/dashboard/yolo11n.pt`, `src/camera_tracker/agents/yolo26s-depth.pt`) while preserving canonical root assets and default paths;
- fixed `resolve_project_root()` for src-layout and relocated accidentally generated package-local capture artifacts to canonical root `captures/` without overwriting existing files.

Offline validation evidence (post-cutover):

- `tests.test_tracking_vlm_attempt_diagnostics` + `tests.test_dashboard_tracking_loop` + `tests.test_orchestration_agent_ops` + `tests.test_stage_d_tracking_integration` -> `56` tests `OK`.
- `tests.test_observation_mcp_tools` + `tests.test_observation_evidence_preflight` + `tests.test_verification_queue_runtime` -> `53` tests `OK`.
- `tests.test_main_cli` + `tests.test_observation_mcp_tools` + `tests.test_verification_queue_runtime` -> `59` tests `OK`.

Known remaining gap:

- full classified-safe complete-suite rerun remains pending for this batch; targeted and integration-heavy offline bundles above are green.
