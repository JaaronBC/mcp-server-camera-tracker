# Integrated Research Demonstration Baseline (Offline, Reproducible)

- **Repository:** `mcp-server-camera-tracker`
- **Branch context:** `ObservationOcclusion`
- **Mode:** Controlled offline demonstration using existing synthetic fixtures/harnesses
- **Date:** 2026-12-06

## Scope

This baseline demonstrates current integrated behavior without external providers, live operational input, or production configuration changes. It reuses existing scripts/tests and reports only measured, reproducible outcomes.

---

## 1) Demonstration Instructions

Run from repo root:

```bash
/usr/bin/time -l ./.venv/bin/python scripts/tracking_prediction_accuracy_eval.py
/usr/bin/time -l ./.venv/bin/python scripts/run_scheduler_minimal_validation.py
/usr/bin/time -l ./.venv/bin/python -m pytest -q \
  tests/test_dashboard_rendering.py \
  tests/test_dashboard_tracking_loop.py \
  tests/test_tracking_prediction_evidence_runtime.py \
  tests/test_tracking_prediction_detection_advisories.py \
  tests/test_tracking_estimate_validation.py
```

Expected artifacts:

- `data/captures/experiments/prediction_accuracy_eval_20261206T224938Z/prediction_accuracy_eval.json`
- `experiments/tracking_scheduler_minimal_validation_20261206_124941/minimal_validation_report.json`

---

## 2) Effective Configuration (Demo-Relevant)

Resolved from current environment/module defaults:

- Feature gates:
  - `TRACKING_DECISION_IPC_ENABLED=False`
  - `TRACKING_EXPERIMENTAL_SCHEDULER_ENABLED=False`
  - `IDENTITY_REGISTRY_ENABLED=False`
  - `IDENTITY_SNAPSHOT_BRIDGE_ENABLED=False`
  - `TRACKING_MODEL_DEPTH_ENABLED=False`
- Prediction horizon guard:
  - `TRACKING_MAX_EFFECTIVE_HORIZON_SECONDS=0.5`
- IPC controls:
  - verification timeout `8.0s`
  - poll interval `0.5s`
  - tool timeout `1.5s`
  - max requests/cycle `32`
  - allowlist: `get_identity_snapshot`, `get_track_evidence_history`
- Model defaults:
  - tracking: `qwen-3.8-27b`
  - observation text: `gpt-oss-120b`
  - observation visual: `qwen-3.8-27b`
  - reasoning: `gpt-oss-120b`

---

## 3) Components Exercised in This Demonstration

### A) Deterministic synthetic prediction path

Via `scripts/tracking_prediction_accuracy_eval.py`:

- `TrackingEstimateProposalEngine`
- `AgentCoordinator` proposal validation
- `TrackingEvidenceEnvelope` + verification-linked acceptance/rejection checks
- Contract guards: timestamp, coordinate mode/unit consistency, uncertainty presence, history validity

### B) Integrated mocked scheduler path

Via `scripts/run_scheduler_minimal_validation.py`:

- Scheduler lifecycle dispatch/queue/accounting
- Concurrency behavior (1 vs 2 worker capacity)
- Follow-up/invalid/timeout scenario infrastructure
- Runtime completion/idle accounting and synthetic camera-loop timing

### C) Dashboard/state fidelity + prediction separation checks

Via focused tests:

- `tests/test_dashboard_rendering.py`
- `tests/test_dashboard_tracking_loop.py`
- `tests/test_tracking_prediction_evidence_runtime.py`
- `tests/test_tracking_prediction_detection_advisories.py`
- `tests/test_tracking_estimate_validation.py`

---

## 4) Measured System Performance

## 4.1 Synthetic prediction evaluation (`tracking_prediction_accuracy_eval.py`)

- Command runtime/resources (`/usr/bin/time -l`):
  - wall time: `0.09s`
  - max RSS: `25,477,120` bytes
  - peak memory footprint: `15,843,808` bytes
- Reported numerical summary (`prediction_accuracy_eval.json`):
  - accepted fixtures: `4`
  - max L2 error: `2.660920893224749`
  - mean L2 error: `0.6652302233061872`

Interpretation:

- Linear fixtures match expected continuation exactly (`0` error in listed linear cases).
- Accelerating fixture shows non-zero bias, consistent with constant-velocity extrapolation limitations.

## 4.2 Minimal scheduler validation (`run_scheduler_minimal_validation.py`)

- Command runtime/resources (`/usr/bin/time -l`):
  - wall time: `48.03s`
  - max RSS: `315,621,376` bytes
  - peak memory footprint: `230,278,224` bytes
- Harness report summary (`minimal_validation_report.json`):
  - executed scenarios before stop: `6`
  - measured-complete scenarios: `01`–`05`
  - two-worker overlap observed: `true` (peak concurrency reached `2`)
  - scenario `06_follow_up_handoff`: `timed_out_incomplete`

Selected measured scenario durations:

- `01_one_investigation_one_worker`: `0.109s`
- `02_two_independent_one_worker`: `0.531s`
- `03_two_independent_two_workers`: `0.279s`
- `04_repeated_trigger_coalescing`: `0.268s`
- `05_related_track_batching`: `0.268s`
- `06_follow_up_handoff`: `23.0s` (timeout/incomplete)

## 4.3 Focused integration tests (dashboard + prediction-state semantics)

- Command result: `60 passed in 1.12s`
- Command runtime/resources (`/usr/bin/time -l`):
  - wall time: `1.65s`
  - max RSS: `304,971,776` bytes
  - peak memory footprint: `217,482,440` bytes

---

## 5) Existing Visualization Behavior (Verified Surface)

- Rendering/state consistency tests passed, including:
  - dashboard snapshot mapping mode alignment with published coordinate system,
  - radar title/mode/unit consistency behavior,
  - simulation-fallback labeling behavior.
- Prediction evidence semantics are preserved as non-confirmed advisory classes (`occlusion_candidate` / advisory pathways) in tested runtime behavior, separate from confirmed observations.

Note: current demonstration validates representation and state semantics through deterministic and mocked integrations; it does not claim live-operator semantic quality in uncontrolled scenes.

---

## 6) Deterministic vs Mocked Decision Boundary

- **Deterministic processing demonstrated:**
  - synthetic prediction fixtures,
  - coordinator contract validation/rejection safeguards,
  - dashboard metadata/state consistency logic,
  - scheduler accounting and control-flow behavior.
- **Mocked decision behavior demonstrated:**
  - scheduler minimal validation provider fixtures (terminal/follow-up/invalid/timeout patterns).
- **Not demonstrated here:**
  - uncontrolled external-provider autonomous quality,
  - live camera operational behavior,
  - field false-positive/false-negative reliability.

---

## 7) Disabled, Disconnected, or Missing Functionality (Current Baseline)

- **Disabled by configuration (effective now):**
  - tracking decision IPC loop,
  - experimental scheduler in production runtime,
  - persistent identity registry + snapshot bridge,
  - model-depth runtime in main loop.
- **Observed incomplete behavior in demo harness:**
  - `06_follow_up_handoff` scenario timed out/incomplete in minimal scheduler validation run.
- **Missing for operational readiness claims:**
  - live-scene validated identity continuity/error-rate evidence,
  - deployment-grade depth/altitude trust calibration with quantified error budgets,
  - complete operator-zone/risk workflow validation.

---

## 8) Baseline Conclusion

This run establishes a reproducible offline integrated demonstration baseline using existing synthetic fixtures and mocked scheduling infrastructure. It confirms deterministic contract/state behavior and captures measurable runtime/resource characteristics without expanding capabilities or changing production configuration.

Use this baseline as the starting point for future controlled demonstrations and staged validation gates, not as evidence of live operational autonomy readiness.
