# Stage 0 Deterministic Regression Run Results (Complete Verification Ledger)

## Runner

- Command runner: `/Users/jaaroncabsaban/Documents/GitHub/mcp-server-camera-tracker/.venv/bin/python -m unittest`
- Working directory: `/Users/jaaroncabsaban/Documents/GitHub/mcp-server-camera-tracker`
- Framework note: `pytest` unavailable in environment (`No module named pytest`), so all Stage 0 verification runs used `unittest`.

## Run 1 — Initial deterministic baseline subset

Command:

```bash
/Users/jaaroncabsaban/Documents/GitHub/mcp-server-camera-tracker/.venv/bin/python -m unittest \
  tests.test_calibration \
  tests.test_geometry \
  tests.test_latency_instrumentation \
  tests.test_main_cli \
  tests.test_orchestration_control \
  tests.test_provider_call_budget \
  tests.test_tracking_decision_contract \
  tests.test_tracking_estimate_validation \
  tests.test_tracking_runtime_exception_sanitization \
  tests.test_visual_verification_contracts
```

Outcome:

- Result: `PASS`
- Total tests run: `122`
- Failures: `0`
- Errors: `0`
- Skips: `0`
- Duration: `0.402s`

Terminal tail:

```text
Ran 122 tests in 0.402s

OK
```

## Run 2 — Exploratory remaining-module execution (inventory completion)

Purpose:

- Execute all remaining modules not in Run 1 to reconcile full inventory behavior.
- Identify real behavior for borderline `live/provider/benchmark/harness/video` modules.

Outcome:

- Result: `NON-PASS`
- Total tests run: `850`
- Failures: `1`
- Errors: `56`
- Skips: `1`
- Duration: `47.067s`

Primary findings:

- `56` errors concentrated in `tests/test_tracking_only_harness_controls.py` due external harness interface mismatch with `/tmp/mcp_camera_tracker_runs/run_tracking_only_harness.py`.
- `1` skip from live-provider-gated path (`tests/test_orchestration_reasoning_live_llm.py`, prereq gated).
- Outbound provider HTTP activity was observed from canary-provider flow (`tests/test_tracking_scheduler_canary_real_provider.py`), making it non-compliant for Stage 0 safe baseline inclusion.

## Run 3 — Compliant Stage 0 safe baseline execution

Purpose:

- Execute all verified offline-safe modules while explicitly excluding known provider-bound modules.
- Produce authoritative Stage 0 safe-run outcome.

Excluded modules:

- `tests/test_orchestration_reasoning_live_llm.py` (live-provider prereq path)
- `tests/test_tracking_scheduler_canary_real_provider.py` (provider-canary behavior)

Outcome:

- Result: `NON-PASS`
- Total tests run: `957`
- Failures: `0`
- Errors: `56`
- Skips: `0`
- Duration: `38.210s`

Failure/error concentration:

- `tests/test_tracking_only_harness_controls.py`: `56` errors
- Root cause category: external harness API drift/mismatch in `/tmp/mcp_camera_tracker_runs/run_tracking_only_harness.py` (expected symbols/call-shape unavailable)

Terminal tail:

```text
Ran 957 tests in 38.210s

FAILED (errors=56)
```

## Inventory Reconciliation Status

- Total discovered modules: `73`
- Modules executed at least once during verification: `73`
- Modules included in compliant safe run: `71`
- Explicitly excluded from compliant safe run: `2`
- Offline-safe modules with non-passing outcome: `1` (`tests/test_tracking_only_harness_controls.py`)

## Integrity Notes

- No production code edits were made as part of these runs.
- No test code edits were made to force pass outcomes.
- Exclusions were explicit and documented in `deterministic_test_classification.md`.

## Stage 0 Final Closeout (Evidence-Only Forensics)

### A) Provider execution incident (`tests/test_tracking_scheduler_canary_real_provider.py`)

Evidence sources:

- `docs/experiments/research_artifacts/tmp_runs_closeout_20261201/final_evidence_ref_preflight_20261201_073447/tracking_scheduler_canary_real_provider_report.json`
- `docs/experiments/research_artifacts/tmp_runs_closeout_20261201/final_evidence_ref_invalid_20261201_073520/tracking_scheduler_canary_real_provider_report.json`
- `docs/experiments/research_artifacts/tmp_runs_closeout_20261201/final_evidence_ref_real_20261201_073538/tracking_scheduler_canary_real_provider_report.json`

Confirmed from records:

- Provider request count: `1` per run (`provider_request_count: 1`)
- Observed peak provider concurrency: `1` (`actual_peak_concurrent_provider_requests: 1`)
- Provider invocation path executed: `provider_method_invoked: true`
- HTTP transmission observed: `http_transmission_observed: true`
- Provider response received: `provider_response_received: true`
- Token telemetry present:
  - preflight/invalid: `input_tokens: 240`, `output_tokens: 90`
  - real: `input_tokens: 831`, `output_tokens: 599`
- Image payload traces present as redacted base64 URL content (`data:image/jpeg;base64,[REDACTED]`)
- Budget reservation instrumentation recorded (`budget_reservation_recorded: true`)
- Report-level ledger flag indicates no destructive global budget rewrite (`global_budget_ledger_unchanged: true`)

Confirmed limitations from records:

- HTTP status code is not available in these reports (`http_status_code: null`), so response transport status class cannot be reconstructed from this evidence alone.
- Explicit endpoint host reachability quality beyond "request sent + response object observed" is not further attributable in these artifacts.

Interpretation for Stage 0:

- This module is provider-bound by observed behavior and remains correctly excluded from compliant offline-safe baseline execution.

### B) Harness error cluster (`tests/test_tracking_only_harness_controls.py`)

Evidence sources:

- `tests/test_tracking_only_harness_controls.py`
- `/tmp/mcp_camera_tracker_runs/run_tracking_only_harness.py`

Confirmed from records:

- `56` errors in compliant safe run are concentrated in this single module.
- The test module dynamically imports an external harness script from `/tmp/mcp_camera_tracker_runs/run_tracking_only_harness.py` and asserts a broad expected API surface (`_build_paths`, `_build_env`, `_validate_controlled_isolation`, `_milestone_state`, `run_harness`, `main`, and related helpers/constants).
- The current `/tmp` harness implementation exposes a different API shape (top-level defs: `_build_transports`, `_compute_metrics`, `_decision`, `_main`, `_parse_jsonl`, `_seed_stale_backlog_file`; classes `RuntimeConfig`, `InstrumentedSession`), which does not satisfy the expected control-plane contract.

Root-cause classification:

- Category: external harness API drift / interface mismatch.
- Scope: isolated to harness compatibility tests; this is not evidence of a core production runtime regression in repository-owned modules.
- Stage impact: known non-green baseline dependency remains documented and must be treated as an explicit Stage 1 entry decision item.

### C) Corrected regression accounting (from recorded executions only)

- Total discovered test modules: `73`
- Modules executed at least once during verification: `73`
- Modules in compliant safe run: `71`
- Explicit compliant safe-run exclusions: `2`
  - `tests/test_orchestration_reasoning_live_llm.py`
  - `tests/test_tracking_scheduler_canary_real_provider.py`
- Initial deterministic subset: `122` tests, `0` failures, `0` errors, `0` skips (`PASS`)
- Exploratory remaining-module run: `850` tests, `1` failure, `56` errors, `1` skip (`NON-PASS`)
- Compliant safe run (authoritative Stage 0 baseline run): `957` tests, `0` failures, `56` errors, `0` skips (`NON-PASS`)

Accounting caveats (explicit):

- Run totals are not additive because modules/tests overlap across runs.
- No per-test-case pass ledger was persisted for all runs; recorded aggregates above are sourced from execution outputs already captured in Stage 0 artifacts.
