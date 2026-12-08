# FPS Performance — Minimal Timing Trace Findings (2026-12-07)

## Scope

- Storage milestone treated as closed.
- One bounded timing trace collected.
- No standalone storage/depth/playback benchmark suite reruns.
- No external provider calls during trace run.

## Trace Method

- Enabled lightweight in-memory monotonic timing trace instrumentation.
- Bounded sampling: `160` produced frames max.
- No per-frame diagnostic file writes (single artifact emitted on shutdown).
- Trace run used `data/samples/19319669-hd_1920_1080_30fps.mp4`.
- To avoid external provider traffic, tracking-runtime submission entrypoint was monkeypatched to no-op for this diagnostic run only.

Artifact:

- `data/captures/diagnostics/fps_minimal_timing_trace_20261207_001300.json`

## Required Metrics

### Cadence intervals (ms)

- Frame production interval:
  - median `63.687`, p95 `152.141`, p99 `192.176`, max `239.180`
- GUI refresh interval:
  - median `63.725`, p95 `72.064`, p99 `150.343`, max `215.874`
- Unique-frame presentation interval:
  - median `65.332`, p95 `187.292`, p99 `287.822`, max `1811.360`

### Stall frequency and duration

- Frame production interval stalls:
  - `>100 ms`: `25`
  - `>200 ms`: `2`
  - max stalled interval: `239.180 ms`
- GUI refresh interval stalls:
  - `>100 ms`: `3`
  - `>200 ms`: `1`
  - max stalled interval: `215.874 ms`
- Unique-frame presentation stalls:
  - `>100 ms`: `36`
  - `>200 ms`: `4`
  - max stalled interval: `1811.360 ms`

### Stage durations (ms)

- Aggregate per-frame processing:
  - median `63.808`, p95 `155.467`, p99 `211.813`, max `2696.826`
- Ordinary GUI render work (`panel build + imshow`):
  - median `11.355`, p95 `14.258`, p99 `16.114`, max `155.317`
- GUI synchronization wait (`waitKey`):
  - median `51.701`, p95 `60.935`, p99 `63.010`, max `163.498`
- Frame publish I/O (`latest_tracking_frame.json` write + UDP publish section):
  - median `1.993`, p95 `4.629`, p99 `6.106`, max `26.253`
- Dashboard event-log load:
  - median `0.034`, p95 `0.131`, p99 `0.235`, max `0.331`
- Dashboard state lock-wait:
  - median `0.00025`, p95 `0.00117`, p99 `0.00125`, max `0.00146`

## Sustained vs Intermittent

From bounded trace classification:

- Frame production slowdown: **intermittent**.
- GUI refresh slowdown: **intermittent**.
- Unique-frame presentation slowdown: **sustained** within this sample window.

Interpretation:

- GUI loop cadence itself is comparatively stable for most samples.
- The larger sustained impact appears at unique-frame presentation cadence, indicating producer-side frame availability jitter/lulls (application processing path), not primarily GUI refresh scheduling.

## Event-Log Tail Reader Semantics Verification

Validated via focused tests:

- `tests/test_dashboard_rendering.py::test_load_latest_agent_event_tail_reader_preserves_latest_payload`
- `tests/test_dashboard_rendering.py::test_tail_reader_keeps_latest_by_track_for_selected_track`

Combined focused suite:

- `./.venv/bin/python -m pytest -q tests/test_dashboard_rendering.py tests/test_live_tracking_display.py`
- Result: `40 passed`

Conclusion:

- Bounded tail reader preserves intended dashboard display semantics for latest global event and selected-track latest event while avoiding full-file reload cost.

## Confirmed Generic Bottlenecks vs Aggregate Workload Limits

Confirmed generic software bottleneck (remediated):

- Full-file `agent_events.jsonl` reload/parse on update in dashboard rendering path.
- Now replaced with bounded-tail read and validated.

Remaining aggregate workload limitation (not fully resolved in this scope):

- Intermittent producer-side processing spikes still create substantial unique-frame presentation delays, including occasional long-tail pauses.
- This limitation remains after storage closeout and event-log parse remediation, indicating additional non-storage aggregate per-frame workload effects remain in the full runtime path.
