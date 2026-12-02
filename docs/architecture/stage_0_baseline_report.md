# Stage 0 Baseline Report (Authorized Scope Only)

Date: 2026-12-01
Scope: Stage 0 only (baseline capture and verification). No Stage 1+ work started.

## 1) Authorization and Safety Compliance

This Stage 0 execution stayed within approved constraints:

- no production implementation edits
- no intentional live-provider baseline execution
- no webcam activation
- no benchmark execution
- no compatibility-wrapper removal

All generated outputs are documentation/snapshot artifacts under `docs/architecture/baseline/` plus this report.

## 2) Repository and Environment Baseline (Live Capture)

Evidence files:

- `docs/architecture/baseline/repo_state.txt`
- `docs/architecture/baseline/python_environment.json`
- `docs/architecture/baseline/dependency_lockfile_checksums.txt`

Captured state:

- branch: `ObservationOcclusion`
- commit: `a18aa0280ffef78e92cc273dbd69d4f1df9a3229`
- working tree snapshot preserved (including pre-existing modified/untracked docs artifacts)
- Python environment: `venv`, Python `3.13.15`
- lock/checksum snapshot captured for:
  - `requirements.txt` (SHA256 recorded)
  - `uv.lock` (SHA256 recorded)

## 3) Complexity Baseline Reconciliation

Evidence files:

- `docs/architecture/baseline/complexity_metrics_recomputed.json`
- `docs/architecture/baseline/production_module_lines_recomputed.tsv`
- `docs/architecture/baseline/env_var_ownership_recomputed.tsv`
- `docs/architecture/baseline/test_inventory_recomputed.txt`

Measurement definitions frozen in snapshot:

- production scope = `main.py`, `server.py`, and `agents/**/*.py`
- LOC = physical lines (`splitlines()`)
- MCP metric = literal `@mcp.tool` occurrences in production scope
- test inventory = `tests/test_*.py`

Recomputed totals:

- production modules: `84`
- production LOC: `34,101`
- modules >= 500 LOC: `20`
- modules >= 1000 LOC: `8`
- MCP decorators: `46`
- test files: `73`
- `captures/` footprint: `234M`, `14,063` files (`13,307` json, `192` jsonl)

Reconciliation note:

- Env-var ownership counts from this recomputation (`39` pairs / `31` unique) are lower than previous broad inventories because this run used a narrower extraction method. This is a methodology distinction, not a behavioral change.

## 4) MCP Contract Snapshot (Actual Registration)

Evidence files:

- `docs/architecture/baseline/mcp_contract_snapshot.json`
- `docs/architecture/baseline/mcp_contract_snapshot_summary.md`

Stage 0 contract facts:

- registered MCP tools (actual runtime registry): `46`
- source: import-time registration via `server.py` and `agents.registry.mcp`
- execution policy: introspection only; no tool invocation performed
- ownership map captured by module/function
- argument schemas captured with required/optional/default fields
- output schema fields captured where exposed by the runtime metadata
- representative response-key contracts included where formal output schema is unavailable

Alias/compatibility status:

- no same-function multi-name aliases detected in current registration set
- known compatibility wrapper modules preserved and recorded:
  - `agents/orchestration/metrics.py`
  - `agents/reasoning/reasoning_assessment_runtime.py`
  - `agents/orchestration/ops_orchestration.py`

Contract availability caveat:

- The runtime MCP registration snapshot exposes argument schema metadata reliably.
- Formal output schema metadata is not uniformly available for all tools via the same registration surface; those cases are explicitly documented as unavailable rather than inferred.
- No alias-default remapping layer was observed beyond direct registered tool names in this snapshot.

## 5) Effective Configuration Snapshot (Sanitized)

Evidence files:

- `docs/architecture/baseline/effective_config_snapshot_sanitized.json`
- `docs/architecture/baseline/effective_config_snapshot_summary.md`

Captured domains include:

- model selections (tracking/observation/reasoning)
- provider endpoint settings and API-key configured state (secret values redacted)
- timeouts, retries, token limits
- IPC and queue/concurrency limits
- feature flags
- skill activation/path settings
- provider call budget controls and paths
- key artifact path defaults

Snapshot structure includes:

- effective value
- default value
- source metadata (env var present/not present)
- precedence rule

## 6) Deterministic Regression Baseline (Safe Offline Verification)

Evidence files:

- `docs/architecture/baseline/deterministic_test_classification.md`
- `docs/architecture/baseline/deterministic_test_run_results.md`

Classification and reconciliation policy applied:

- full 73-module inventory reconciled module-by-module (classification, prerequisites, execution status, offline-safe status, exclusion reason where applicable)
- offline-safe modules were executed via `unittest`
- live/provider-bound modules were explicitly excluded from the compliant safe run and documented

Execution summary:

- `pytest` unavailable in environment (`No module named pytest`), therefore all runs used `unittest`
- initial deterministic subset run: `122` tests, `PASS`
- exploratory remaining-module run: `850` tests, `1` failure, `56` errors, `1` skip
- compliant safe baseline run (71 modules): `957` tests, `0` failures, `56` errors
- concentrated error source in compliant safe run: `tests/test_tracking_only_harness_controls.py` (external harness interface mismatch in `/tmp/mcp_camera_tracker_runs/run_tracking_only_harness.py`)
- excluded from compliant safe run:
  - `tests/test_orchestration_reasoning_live_llm.py`
  - `tests/test_tracking_scheduler_canary_real_provider.py`
- final closeout forensic evidence captured in `deterministic_test_run_results.md` confirms provider-bound behavior and preserves non-green harness debt as explicit baseline risk

## 7) Compatibility Verification Policy (Stage 0 Freeze)

Policy for pre-Stage-1 compatibility assurance:

1. Keep all existing compatibility wrappers intact during Stage 0.
2. Record current wrapper files and current MCP registrations before any refactor.
3. For any future wrapper removal proposal (Stage 1+), require:
   - import-consumer evidence (internal usage scan + external risk statement)
   - MCP contract parity confirmation (name/signature/shape)
   - deterministic regression pass on impacted modules
4. If parity is uncertain, disposition remains `INVESTIGATE` and removal is deferred.

## 8) Logging Accountability Preservation Policy (Stage 0 Baseline)

Policy baseline for future logging simplification stages:

1. Preserve existing accountability artifacts and event logs in `captures/`.
2. Treat `agent_events.jsonl`, provider-budget events/state, and tracking decision request/result streams as accountability records.
3. Any future log-volume reduction must preserve:
   - event causality/correlation fields where present
   - timestamps and actor/action context needed for incident reconstruction
   - deterministic schema compatibility for existing readers/tools
4. Logging changes in later stages require before/after schema and retention impact evidence.

## 9) Stage 0 Acceptance Assessment

Acceptance result: **Stage 0 Verification Complete (Baseline Not Fully Green, Closeout Complete)**

Satisfied Stage 0 verification criteria:

- baseline measurements captured and reproducible
- MCP contract snapshot captured from actual runtime registration state with explicit metadata-availability notes
- sanitized effective configuration snapshot captured with precedence/source metadata
- full 73-module deterministic/offline reconciliation documented
- compliant safe baseline run executed across all verified offline-safe modules (`71` modules)
- exclusions are explicit and integrity-preserving (no silent filtering)
- compatibility shim status documented and preserved

Outstanding baseline health issue (documented, not masked):

- `tests/test_tracking_only_harness_controls.py` remains non-passing (`56` errors) due external harness API mismatch in `/tmp/mcp_camera_tracker_runs/run_tracking_only_harness.py`

Closeout-confirmed provider incident facts (evidence-only):

- Provider-canary evidence records show `provider_request_count: 1`, `actual_peak_concurrent_provider_requests: 1`, `provider_method_invoked: true`, `http_transmission_observed: true`, and `provider_response_received: true`.
- Reports include token telemetry and redacted image payload traces; however `http_status_code` is `null`, so transport status class cannot be reconstructed from available records.
- This validates exclusion of `tests/test_tracking_scheduler_canary_real_provider.py` from compliant offline baseline execution.

Scope guardrail confirmation:

- no production refactor/removal
- no test code edits to force passing
- no webcam activation
- no intentional live-provider baseline execution
- no benchmark execution

Stage 1 authorization recommendation (under current baseline):

- **Proceed conditionally** only for offline-safe, repository-owned refactor work.
- Keep provider-bound modules excluded from Stage 1 deterministic gates unless separately authorized.
- Treat `tests/test_tracking_only_harness_controls.py` as known external harness debt; do not mark as resolved without explicit `/tmp` harness contract alignment evidence.
- Preserve provider-budget/accountability artifacts (`captures/provider_call_budget_state.json`, `captures/provider_call_budget_events.jsonl`, decision request/result streams) during Stage 1 edits.
- Require no-runtime-default-drift checks and targeted deterministic regressions on touched modules before each Stage 1 increment is accepted.

## 10) Artifact Index (Stage 0)

- `docs/architecture/baseline/repo_state.txt`
- `docs/architecture/baseline/python_environment.json`
- `docs/architecture/baseline/dependency_lockfile_checksums.txt`
- `docs/architecture/baseline/complexity_metrics_recomputed.json`
- `docs/architecture/baseline/production_module_lines_recomputed.tsv`
- `docs/architecture/baseline/env_var_ownership_recomputed.tsv`
- `docs/architecture/baseline/test_inventory_recomputed.txt`
- `docs/architecture/baseline/mcp_contract_snapshot.json`
- `docs/architecture/baseline/mcp_contract_snapshot_summary.md`
- `docs/architecture/baseline/effective_config_snapshot_sanitized.json`
- `docs/architecture/baseline/effective_config_snapshot_summary.md`
- `docs/architecture/baseline/deterministic_test_classification.md`
- `docs/architecture/baseline/deterministic_test_run_results.md`
