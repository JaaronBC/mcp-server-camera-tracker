# Depth + Synthetic Prediction Milestone Closeout (2026-12-06)

## Scope

This closeout summarizes completed **standalone depth** and **synthetic deterministic prediction** evaluations using existing artifacts only. No production config changes or capability expansions were made.

## Linked Artifacts

### Prediction (Synthetic, Deterministic)

- `data/captures/experiments/prediction_accuracy_eval_20261206T212759Z/prediction_accuracy_eval.json`
- `data/captures/experiments/prediction_accuracy_eval_20261206T212759Z/prediction_accuracy_eval.md`

### Depth (Standalone YOLO26n-depth MPS)

- `data/captures/diagnostics/depth_probe_20261206_110909/depth_probe_report.json`

### Depth (Public Indoor Accuracy)

- `data/captures/experiments/depth_public_benchmark_20261206_111841/depth_public_benchmark_results.json`
- `data/captures/experiments/depth_public_benchmark_20261206_111841/depth_public_benchmark_summary.md`

### Additional Depth Performance Context

- `data/captures/experiments/depth_three_model_comparison_20261203_223240/three_model_comparison_summary.md`

---

## 1) Prediction Accuracy Report Correction (Unit Compatibility)

The existing prediction artifact was corrected so aggregate errors are **unit-separated** and no longer mix incompatible spaces.

- Pixel-space aggregate (`pixels`): count=`3`, max_l2=`2.660920893224749`, mean_l2=`0.8869736310749164`
- Metric-space aggregate (`meters`): count=`1`, max_l2=`0.0`, mean_l2=`0.0`
- Cross-space aggregate: omitted by design (`omitted_by_design_to_avoid_unit_mixing`)

Fixture-level expected/predicted values were preserved unchanged.

## 2) Completed YOLO26n-depth Standalone MPS Results

From `depth_probe_20261206_110909`:

- Requested/resolved/actual inference device: `mps` / `mps` / `mps`
- CPU fallback applied: `false`
- MPS latency (ms): mean=`23.345`, p50=`23.257`, p95=`23.835`
- MPS throughput (fps): mean-based=`42.836`
- Physical depth accuracy status in this probe: `UNVERIFIED`

## 3) Completed Public Indoor Accuracy Results (YOLO26n-depth)

From `depth_public_benchmark_20261206_111841`:

### depth8

- Device used for validation: `mps` (fallback: `false`)
- Coverage: eligible=`4/4`
- Official metrics: delta1=`0.8535003662109375`, abs_rel=`0.09825363755226135`, rmse=`0.20472681522369385`, silog=`11.407335996627808`

### nyu_depth_v2

- Device used for validation: `mps` (fallback: `false`)
- Coverage: eligible=`654/654`
- Official metrics: delta1=`0.7834190117588283`, abs_rel=`0.15628454982892637`, rmse=`0.570074043028763`, silog=`20.541519034528587`
- Published single-scale delta1 comparison: diff=`+0.00041901175882830266`

## 4) Standalone Validation vs Main Application Activation

Depth validation and main-app activation are distinct:

- Standalone validation status: completed (`depth_probe`, `depth_public_benchmark` artifacts above).
- Main application depth runtime activation: **configuration-gated**.
- Current default config behavior:
  - `TRACKING_MODEL_DEPTH_ENABLED` default: `False`
  - `TRACKING_MODEL_DEPTH_MODEL_PATH` default: `models/depth/yolo26s-depth.pt`

Therefore, YOLO26n-depth standalone validation is complete, but main app does not enable depth by default and defaults to an older checkpoint unless explicitly overridden.

## 5) Prediction Assumptions, Safeguards, and Limits (Current Behavior)

- Horizon used in runtime wiring: `0.5s` prediction horizon.
- Method: two-point constant-velocity extrapolation.
- Uncertainty requirement: proposal must include uncertainty (missing uncertainty is rejected).
- Validation safeguards: timestamp consistency, coordinate/ground-mode consistency, stale checks, and insufficient-history/invalid-history rejection.
- Operational limits were preserved; no horizon expansion or capability changes were introduced.

## 6) Contract Correctness vs Numerical Accuracy vs Real-World Effectiveness

- **Contract correctness (pass/fail):** deterministic validation checks passed for expected-valid cases and rejected expected-invalid cases (timestamp mismatch, coordinate-mode mismatch, missing uncertainty, insufficient/invalid history).
- **Numerical accuracy (synthetic):** exact under linear fixtures; non-zero bias under acceleration (as expected from constant-velocity assumption).
- **Real-world effectiveness:** still unverified in crowded/occlusion-heavy operational scenes; synthetic and indoor-public benchmarks do not alone establish mission effectiveness.

## 7) Existing Offline Tests/Artifacts for Upcoming Occlusion + Crowding Checkpoint

### Relevant offline tests

- `tests/test_tracking_estimate_proposals.py`
- `tests/test_tracking_estimate_validation.py`
- `tests/test_tracking_prediction_evidence_runtime.py`
- `tests/test_tracking_prediction_detection_advisories.py`
- `tests/test_observation_autonomy_cycle.py` (predict-bounded decision paths)

### Relevant offline artifacts

- `data/captures/experiments/prediction_accuracy_eval_20261206T212759Z/`
- `data/captures/diagnostics/depth_probe_20261206_110909/`
- `data/captures/experiments/depth_public_benchmark_20261206_111841/`

## Remaining Unverified Capabilities (Explicit)

- Occlusion recovery effectiveness under dense crowding / rapid interactions.
- Identity continuity quality through prolonged overlap and re-emergence.
- End-to-end operational effectiveness in deployment camera geometry and airborne-object scenarios.
- Acceptance thresholds for prediction error by risk tier in real deployments.

---

Checkpoint closed for this milestone with existing evaluations and corrected reporting artifacts.
