# Tracking Agent Performance Optimization — Experimental Closeout (Corrected)

Date: 2026-12-01  
Repository: `/Users/jaaroncabsaban/Documents/GitHub/mcp-server-camera-tracker`

## 0) Scope and Guardrails (Preserved)

- The current optimization/evaluation phase remains closed.
- No additional external provider calls, benchmark runs, or production code changes were executed for this correction pass.
- This revision is documentation + artifact-preservation only.

## 1) Correction Summary

This revision corrects and extends the prior closeout in seven areas:

1. Replaced incorrect adversarial finding mappings with authoritative finding descriptions (F-07/F-10/F-14/F-17/F-19).
2. Completed IPC selected-configuration summary with verified mean discovery latency values and clarified experiment separation/config-propagation issue.
3. Completed hybrid scheduler summary (1/2/3/4-slot durations, speedups, mixed-workload metrics, acceptance by repetition, cancellation evidence).
4. Added complete available model/skill evaluation history (GPT-4.1 Nano + Qwen real-provider smoke artifacts).
5. Corrected interpretation boundaries (pending follow-up vs failure, stale proxy vs direct late rejection, mocked vs live throughput, etc.).
6. Expanded configuration/regression baseline with verifiable runtime flags, retry behavior, budget controls, and exact current git file inventory.
7. Created a sanitized archival copy of `/tmp` research artifacts with checksum manifest.

## 2) Corrected Adversarial Review Mapping

Authoritative finding descriptions (provided):

- **F-07**: Persistent identity and reassociation.
- **F-10**: External provider privacy and data handling.
- **F-14**: Camera and worker lifecycle reliability.
- **F-17**: Maintainability and module ownership.
- **F-19**: Concurrency, load, and real-time performance.

Status map (no full closure claims):

| Finding                                     | Current evidence alignment                                                                                                                                              | Status                                         |
| ------------------------------------------- | ----------------------------------------------------------------------------------------------------------------------------------------------------------------------- | ---------------------------------------------- |
| F-07 Persistent identity/reassociation      | Valid inconclusive and contract-failure paths are observed; no successful identity resolution in cited real-provider canaries (`successful_identity_resolution=false`). | Partially characterized, not closed            |
| F-10 Provider privacy/data handling         | This correction pass preserved artifacts with sanitization controls and no new provider calls; no new privacy penetration validation performed.                         | Open / requires dedicated privacy audit        |
| F-14 Camera/worker lifecycle reliability    | Scheduler preflight contains non-cooperative cancellation probe evidence (late response rejected, slot release, runtime idle at end), but limited scope.                | Partially validated, not closed                |
| F-17 Maintainability/module ownership       | Confirmed oversized modules and harness-interface drift remain; no architecture refactor executed in this phase.                                                        | Open technical debt                            |
| F-19 Concurrency/load/real-time performance | Mocked scheduler and IPC results provide directional performance; real-provider one-attempt canary remains safety-failed.                                               | Partially measured (mocked), unresolved (live) |

### Evidence-reference validation vs filesystem security (explicit distinction)

- **Semantic evidence-reference validation**: checks whether model outputs cite allowed references and satisfy decision/evidence contract constraints (e.g., `decision_evidence_references_invalid`, `decision_tool_request_required`).
- **Filesystem evidence-access security**: controls read/write paths, credentials, and data exposure at file/OS boundary.
- These are separate assurance domains; passing semantic evidence-reference checks does **not** prove filesystem security properties.

## 3) IPC Performance Summary (Completed)

### 3.1 Retained aggregate before/after comparison

Source: `/tmp/mcp_camera_tracker_runs/ipc_benchmark_before_after_comparison.json`

| Metric                      | Baseline |    Post |                    Delta |
| --------------------------- | -------: | ------: | -----------------------: |
| Completion rate             |   0.9358 |  0.9328 | -0.0030 (‑0.303 pct-pts) |
| Expiration rate             |   0.0642 |  0.0672 | +0.0030 (+0.303 pct-pts) |
| Creation→Discovery mean (s) |   1.7759 |  1.7397 |                   -2.04% |
| Creation→Discovery p95 (s)  |   5.9693 |  6.0482 |                   +1.32% |
| End-to-end mean (s)         |   2.0974 |  2.0650 |                   -1.55% |
| End-to-end p95 (s)          |   6.4621 |  6.4598 |                   -0.04% |
| Throughput mean (rps)       |   8.5365 |  8.5484 |                   +0.14% |
| Event-loop delay mean (s)   |   0.1743 |  0.1341 |                  -23.09% |
| Tracking cycle mean (ms)    |  23.8764 | 23.9042 |                   +0.12% |

### 3.2 Selected-configuration validation (verified)

Source: `/tmp/mcp_camera_tracker_runs/ipc_selected_config_validation_results.json`

Verified means (creation→discovery):

- Previous config `0.25s / cap 8` (`current_0.25_8`): `0.5029187681s` (~`502.9ms`)
- Selected config `0.50s / cap 32` (`selected_0.50_32`): `0.2609159678s` (~`260.9ms`)
- Fallback config `0.50s / cap 16` (`fallback_0.50_16`): `0.3858756795s` (~`385.9ms`)

These match the expected previously reported values.

### 3.3 Configuration-propagation issue and experiment separation

- Earlier IPC artifacts include mixed case files where configured test tuples appeared alongside runtime-specific effective intervals/caps; some rows remained effectively constrained to prior cadence/capacity assumptions.
- The selected-configuration validation artifact is a **separate, corrected experiment** that explicitly compares `current_0.25_8` vs `selected_0.50_32` vs `fallback_0.50_16` under shared TTL/tool-timeout constraints.
- Therefore, this report treats:
  - aggregate before/after comparison as directional historical evidence, and
  - selected-configuration validation as the authoritative source for the three requested discovery-latency means.

## 4) Hybrid Scheduler Summary (Completed)

Primary source: `captures/experiments/tracking_scheduler_benchmark_mocked_full_20261201_033723/full_benchmark_report.json`

### 4.1 Independent investigation batch durations and speedup

Workload profile: `independent_valid_only`, scheduler-enabled configurations.

| Slots | Config                 | Duration (s) | Speedup vs enabled 1-slot |
| ----: | ---------------------- | -----------: | ------------------------: |
|     1 | `scheduler_enabled_c1` |       3.0675 |                    1.000x |
|     2 | `scheduler_enabled_c2` |       1.5300 |                   2.0049x |
|     3 | `scheduler_enabled_c3` |       1.2411 |                   2.4716x |
|     4 | `scheduler_enabled_c4` |       0.8239 |                   3.7229x |

### 4.2 Mixed-workload quality/performance summary

Workload profile: `mixed_representative`, scheduler-enabled configurations.

| Slots | Valid completion rate | Throughput | Request efficiency | Queue wait coverage | Queue wait mean / p95 (s) | Freshness rate\* |
| ----: | --------------------: | ---------: | -----------------: | ------------------: | ------------------------: | ---------------: |
|     1 |                0.5833 |     1.6517 |             0.7368 |                 1.0 |           2.0763 / 2.9391 |              1.0 |
|     2 |                0.3333 |     1.3554 |             0.5714 |                 1.0 |           1.4701 / 2.7292 |              1.0 |
|     3 |                0.5833 |     1.6458 |             0.8235 |                 1.0 |           1.2496 / 2.8224 |              1.0 |
|     4 |                0.3750 |     1.1762 |             0.5000 |                 1.0 |           1.4947 / 2.8542 |              1.0 |

\* Freshness rate here is computed as `1 - actual_stale_result_rejection` in these rows.

### 4.3 Acceptance gates across repetitions (critical correction)

From `phase4_deadline_acceptance_evaluations`:

- `scheduler_enabled_c3 @ 8.0s`:
  - repeat 1: `passes_all=false`
  - repeat 2: `passes_all=true`

Therefore, `scheduler_enabled_c3 @ 8.0s` is documented as a **provisional experimental candidate**, not as consistently passing.

### 4.4 Cancellation and non-cooperative late-response rejection

- Mixed phase-2 rows show `late_response_rejection_count=0` and `non_cooperative_background_completion_count=0` for the listed mixed runs.
- Separate preflight non-cooperative probe (`phase1_preflight.noncooperative_cancellation_probe`) captured:
  - provider timeouts: 2,
  - stale-result rejection: 1,
  - late-response rejection event evidence present,
  - non-cooperative background completion count: 1,
  - `noncooperative_preflight_passed=true`.

This preflight evidence is valuable but narrow; it is not equivalent to broad live-provider proof.

## 5) Model and Skill Evaluation History (Completed)

### 5.1 GPT-4.1 Nano history (available artifacts)

Sources:

- `/tmp/mcp_camera_tracker_runs/gpt41nano_tracking_eval_report.json`
- `/tmp/mcp_camera_tracker_runs/gpt41nano_tracking_eval_report.md`

Available chronology from artifacts:

1. **Original response format context (documented in compatibility notes)**
   - Notes state the original experimental schema allowed open-ended object keys (`additionalProperties=true`) for proposal/decision objects.
2. **Initial strict schema context**
   - Strict mode is represented as provider-compatible schema constraints; local strict schema structural validation present.
3. **Corrected strict schema context**
   - Notes record narrowed strict schema with `additionalProperties=false` and explicit required nullable fields for optional semantics.
4. **Recorded GPT-4.1 Nano attempts (2 total)**
   - Attempt 1 (`fixture=default`): structural success (`json_parsing_success=true`, `schema_validation=true`) and functional success.
   - Attempt 2 (`fixture=mutated_short_history`): structural parse success but schema invalid (`error_code=vlm_invalid_decision_contract`), functional failure.

Structural vs semantic/functional split:

- Structural success was observed in both attempts at JSON parse level.
- Semantic/functional success was not universal (attempt 2 failed contract/functional checks).

Unavailable detail boundary:

- No separate preserved artifact with a distinct explicit label string for “initial strict schema” vs “corrected strict schema run ID” was found beyond the compatibility notes + attempt rows above; this report does not reconstruct missing lineage.

### 5.2 Final Qwen smoke experiments (verified)

#### Skill disabled (verified)

Source: `/tmp/mcp_camera_tracker_runs/final_evidence_ref_real_20261201_073538/tracking_scheduler_canary_real_provider_report.json`

- `input_tokens=831`
- `output_tokens=599`
- `provider_latency_seconds=5.4200608730`
- `finish_reason=stop`
- `json_parsing_success=true`, `schema_validation=true`
- `decision_contract_validation=false`
- `provider_error_code=vlm_invalid_decision_contract`
- terminal disposition: `incomplete_or_invalid`
- semantic decision failure reflected by `decision_contract_validation_errors=['decision_tool_request_required']`

#### Skill enabled (verified)

Source: `captures/experiments/tracking_scheduler_canary_real_provider_20261201_080338/tracking_scheduler_canary_real_provider_report.json`

- `input_tokens=1277`
- `output_tokens=768`
- `provider_latency_seconds=6.0468711853`
- `finish_reason=length`
- `provider_error_code=vlm_output_truncated`
- `json_parsing_success=false`, schema/contract unresolved due truncation

Interpretation constraint:

- No skill-effectiveness claim is made from the truncated skill-enabled response.

## 6) Corrected Interpretation Boundaries

The following boundaries are explicitly enforced in this closeout:

1. Pending follow-up investigations are not automatically failed investigations.
2. Timeout-based stale-rejection proxies are not equivalent to directly observed late-response rejection.
3. Mocked provider throughput is not live-provider throughput.
4. Valid inconclusive decisions are not successful identity resolutions.
5. Passing test-side compatibility shims does not establish correctness of missing canonical harness interfaces.

## 7) Configuration and Regression Baseline (Completed)

### 7.1 Verifiable configuration baseline

From `agents/dashboard/config.py`, `agents/tracking/agent_tracking.py`, `agents/provider_call_budget.py`, and experiment artifacts:

- **Tracking model default**: `qwen-3.8-27b` (`TRACKING_VLM_MODEL` default resolution).
- **Tracking timeout default**: `TRACKING_AGENT_REQUEST_TIMEOUT_SECONDS=1.0`.
- **Output cap default**: `DEFAULT_TRACKING_AGENT_MAX_OUTPUT_TOKENS=384`.
- **Scheduler default flags**:
  - `TRACKING_EXPERIMENTAL_SCHEDULER_ENABLED=false`
  - `TRACKING_EXPERIMENTAL_MAX_CONCURRENT_INVESTIGATIONS` default cap path = 1 (bounded 1..4)
  - `TRACKING_EXPERIMENTAL_QUEUE_CAPACITY=64`
  - `TRACKING_EXPERIMENTAL_QUEUE_TTL_SECONDS=8.0`
- **Decision IPC defaults**:
  - interval `0.5s`
  - max requests/cycle `32`
  - tool timeout `1.5s`
  - request TTL `45.0s`
- **Skill defaults**:
  - `TRACKING_SKILL_ENABLED=false` (effective default path in current experiments unless overridden)
  - `TRACKING_RESPONSE_CONTRACT_SKILL_ENABLED=false` (default)
- **Identity registry default**: `IDENTITY_REGISTRY_ENABLED=false`.

Provider-budget enforcement settings (verifiable controls):

- Enable switch: `PROVIDER_CALL_BUDGET_ENABLED`.
- Per-role limits:
  - `PROVIDER_CALL_BUDGET_TRACKING_VLM_LIMIT`
  - `PROVIDER_CALL_BUDGET_OBSERVATION_TEXT_LIMIT`
  - `PROVIDER_CALL_BUDGET_REASONING_TEXT_LIMIT`
  - `PROVIDER_CALL_BUDGET_OBSERVATION_VISUAL_LIMIT`
- Global limit: `PROVIDER_CALL_BUDGET_TOTAL_LIMIT`.
- State/log paths (override-capable):
  - `PROVIDER_CALL_BUDGET_STATE_PATH`
  - `PROVIDER_CALL_BUDGET_LOCK_PATH`
  - `PROVIDER_CALL_BUDGET_LOG_PATH`

Retry behavior (verifiable):

- GPT-4.1 Nano eval experiment config reports `retries_disabled=true`.
- Tracking experiment call paths in cited benchmark/canary artifacts show `retry_limit=0` in relevant branches.

### 7.2 Regression baseline and harness coverage status

Historical suites from preserved artifacts (do not sum overlapping suites):

- `tracking_scheduler_benchmark_mocked_20261201_024502/report.json`
  - preflight suite: `tests_run=233`, `failures=0`, `errors=0`, `skips=0`.
- `tracking_scheduler_benchmark_mocked_full_20261201_033723/full_benchmark_report.json`
  - regression suite: `tests_run=6`, `failures=0`, `errors=0`, `skips=0`.

Current-session status:

- No new regression run was executed in this correction pass.
- Harness compatibility remains compromised in historical evidence (`compatible=false` for expected scheduler-runtime interface paths in `/tmp/.../run_tracking_only_harness.py`).

### 7.3 Exact current modified/untracked inventory

From `git status --porcelain` at correction time:

Modified:

- `agents/llm_call.py`
- `agents/tracking/agent_tracking.py`
- `agents/tracking/skill/response_contract.md`
- `tests/test_tracking_decision_contract.py`
- `tests/test_tracking_only_harness_controls.py`
- `tests/test_tracking_scheduler_benchmark_accounting.py`
- `tests/test_tracking_scheduler_benchmark_deadlock_regression.py`
- `scripts/tracking_scheduler_benchmark_mocked.py`

Untracked:

- `docs/experiments/`
- `tests/test_tracking_runtime_exception_sanitization.py`
- `tests/test_tracking_scheduler_canary_auth_resolution.py`
- `tests/test_tracking_scheduler_canary_real_provider.py`
- `scripts/tracking_scheduler_canary_real_provider.py`

## 8) Temporary Research Artifact Preservation

### 8.1 Archive output

Dedicated archive directory:

- `docs/experiments/research_artifacts/tmp_runs_closeout_20261201/`

Manifest files:

- `docs/experiments/research_artifacts/tmp_runs_closeout_20261201/manifest.json`
- `docs/experiments/research_artifacts/tmp_runs_closeout_20261201/manifest.md`

Manifest summary:

- archived files: `19`
- excluded files: `0`
- missing files: `0`

### 8.2 Sanitization/exclusion policy applied

- Preserved originals in `/tmp` unchanged.
- Archived copy screened for credentials/auth headers/image payload markers.
- No credential-bearing values were detected in archived corpus (`redactions_applied=0` across entries).
- Unrelated large temporary run directories and evidence-image payload trees were not copied.

## 9) Remaining Uncertainties

1. Real-provider reliability remains unresolved under bounded one-attempt constraints.
2. Full canonical lineage for “initial strict schema” vs “corrected strict schema” run labeling is partially implicit in compatibility notes; explicit standalone lineage artifact was not found.
3. Scheduler candidate stability across repetitions is incomplete (notably `c3@8s` mixed pass/fail at gate level).
4. Harness interface parity with canonical scheduler/runtime integration remains incomplete.

## 10) Readiness Recommendation for Subsequent Architecture Audit

- Proceed with the next **read-only architecture audit** phase.
- Treat this closeout as a corrected evidence baseline, not a production-readiness sign-off.
- Keep `F-07`, `F-10`, `F-14`, `F-17`, and `F-19` open with the corrected mapping above and require targeted remediation plans before closure.
