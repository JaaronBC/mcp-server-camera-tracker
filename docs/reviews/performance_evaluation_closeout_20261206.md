# Performance Evaluation Closeout (Offline, Bounded)

- **Repository:** `mcp-server-camera-tracker`
- **Branch:** `ObservationOcclusion`
- **Date:** 2026-12-06
- **Scope constraints honored:** no operational tracking/prediction/occlusion/identity/threat refactors; no external model downloads; no repeated decode/render/depth benchmark reruns.

## 1) Measurement Methodology

- Reused existing artifacts:
  - `data/captures/diagnostics/bounded_perf_eval_20261206_203708/component_perf_metrics.json`
  - `data/captures/diagnostics/depth_probe_20261206_203545/depth_probe_report.json`
- Added one new **isolated synthetic storage-only** benchmark (temporary directories for workload data):
  - `data/captures/diagnostics/evidence_storage_closeout_20261206_210115/evidence_storage_outcome_metrics.json`
- Warmup and measured windows are separated in all referenced artifacts.
- Throughput normalization rule for closeout: `throughput_fps_est = 1000 / mean_latency_ms`.
- Latency summaries reported as: average, median, P95, P99, max.

## 2) Verification of Reported ~673 ms Mixed-Workload Storage Spike

From `component_perf_metrics.json`:

- `evidence_store.register_frame_latency_ms.max_ms = 672.7029999892693`
- `evidence_store.register_to_available_latency_ms.max_ms = 672.9973329929635`

Conclusion:

- The previously reported ~673 ms mixed-workload storage spike is **verified** from existing artifact values.

## 3) Synthetic Storage Outcomes (Success vs Failure vs Timeout)

From `evidence_storage_outcome_metrics.json` (storage-only, temp-dir workload):

- Measured operations: `1200`
- Success: `1140` (`95.0%`)
- Failure: `60` (`5.0%`)
- Timeout: `0` (`0.0%`)
- Failure statuses:
  - `frame_unavailable`: `60`

This explicitly separates outcome classes that were not separated in the prior mixed artifact.

## 4) Registration Latency vs Successful Completion Latency

### A) Mixed-workload artifact (existing)

- Registration latency (`register_frame_latency_ms`):
  - avg `18.385 ms`, median `14.727 ms`, P95 `40.375 ms`, P99 `84.461 ms`, max `672.703 ms`
- Register→available latency (`register_to_available_latency_ms`):
  - avg `19.813 ms`, median `16.115 ms`, P95 `42.022 ms`, P99 `86.856 ms`, max `672.997 ms`

Note: this artifact did not classify each event as success/failure/timeout.

### B) Storage-only artifact with outcome separation (new)

- Registration latency (all measured ops):
  - avg `30.370 ms`, median `26.644 ms`, P95 `53.405 ms`, P99 `156.742 ms`, max `303.401 ms`
- Successful completion latency (`register -> valid resolve`, successes only):
  - avg `28.317 ms`, median `27.928 ms`, P95 `49.310 ms`, P99 `59.919 ms`, max `228.904 ms`
- Failure completion latency (failures only):
  - avg `106.102 ms`, median `104.499 ms`, P95 `190.863 ms`, P99 `257.980 ms`, max `303.669 ms`
- Timeout completion latency:
  - count `0` (no timeout latency distribution)

## 5) Corrected Throughput Comparisons (Consistent Formula)

Using `throughput_fps_est = 1000 / mean_latency_ms` and cadence reference `2.68 FPS`:

- Decode throughput estimate: `317.660 FPS` (`118.530x` vs `2.68 FPS`)
- Render throughput estimate: `173.164 FPS` (`64.613x`)
- Depth MPS throughput estimate: `34.990 FPS` (`13.056x`)
- Depth CPU throughput estimate: `9.049 FPS` (`3.377x`)
- Evidence mixed registration throughput estimate: `54.392 FPS` (`20.295x`)
- Evidence mixed register→available throughput estimate: `50.472 FPS` (`18.833x`)
- Evidence storage-only registration throughput estimate: `32.927 FPS` (`12.286x`)
- Evidence storage-only successful completion throughput estimate: `35.315 FPS` (`13.177x`)

Clarification:

- These are **component-level throughput estimates** from isolated means; they are not integrated end-to-end application FPS.

## 6) Resource Utilization Reporting (Process Memory vs GPU Memory)

### Process memory (measured)

- Mixed component harness (`bounded_perf_eval` run, `/usr/bin/time -l`):
  - max RSS: `205,307,904` bytes
  - peak memory footprint: `200,000,472` bytes
- Depth probe run (`/usr/bin/time -l`):
  - max RSS: `981,057,536` bytes
  - peak memory footprint: `2,238,548,032` bytes
- Storage-only closeout run (`/usr/bin/time -l`):
  - max RSS: `67,862,528` bytes
  - peak memory footprint: `36,389,680` bytes

### GPU memory (not measured)

- GPU memory usage was **not collected** in this closeout.
- No GPU-memory counters were captured in artifacts.

## 7) Confirmed Bottlenecks and Unresolved Causes

### Confirmed

- Mixed-workload storage artifact contains a verified long-tail spike (~`673 ms`).
- Storage-only benchmark shows measurable failure tail (`5%`, `frame_unavailable`) without timeouts.
- Registration and completion paths have distinct latency distributions; failure path is significantly slower than success path.

### Unresolved

- The precise integrated-loop cause of observed low frame-record cadence remains unresolved in this closeout.
- Mixed-workload artifact does not include per-event outcome labels for direct attribution of the ~`673 ms` event to success/failure.

## 8) Explicitly Unmeasured in This Closeout

- GPU utilization percentage over time.
- Integrated application FPS under full tracking-loop operation.

These remain open measurement items and are intentionally not inferred from component-level estimates.

## 9) Comparison Against Previous Measurements

- Depth MPS mean latency comparison:
  - previous: `23.345 ms`
  - current artifact: `28.580 ms`
  - delta: `+5.235 ms` (`+22.426%`)
- Evidence storage spike comparison:
  - prior report of ~`673 ms` spike is now explicitly validated from existing mixed-workload artifact values.

## 10) Evaluation Limitations

- Cross-component throughput comparisons are analytical estimates, not integrated FPS measurements.
- Mixed-workload storage artifact lacks outcome-class labels at event granularity.
- GPU telemetry and integrated-frame cadence telemetry were out of scope for this constrained closeout.
