# FPS Remediation — Playback Verification Checkpoint (2026-12-06)

## Scope

- Playback checkpoint only.
- No storage-only reruns, no depth reruns, no architecture audit, no reasoning evaluation.
- Storage remediation remains preserved as previously validated.

## Methods Used

### 1) Independent viewer verification (ordinary playback)

- Method: OpenCV independent viewer loop (`VideoCapture` + source-FPS pacing + `imshow`/`waitKey`).
- Artifact: `data/captures/diagnostics/playback_checkpoint_20261206/independent_viewer_metrics.json`

### 2) Existing corrected playback timing probe

- Method: `scripts/recorded_video_playback_timing_probe.py` (existing corrected pacing/timing probe).
- Artifact: `data/captures/diagnostics/playback_checkpoint_20261206/corrected_playback_probe_metrics.json`

## Playback Verification Results

Video used: `data/samples/test1.mov`

### Independent viewer (GUI presentation behavior)

- Source FPS: `30.0`
- Source frame count: `705`
- Presented frames: `705`
- Playback wall duration: `23.483 s`
- GUI presentation FPS (wall-clock): `30.021 fps`
- Visible stalls >100 ms: `0`
- EOF behavior:
  - ended on `read=False`: `true`
  - last position frames: `705.0`
  - EOF inferred: `true`

### Corrected playback timing probe

- Source FPS: `30.0`
- Source frame count: `705`
- Timestamp samples: `705`
- Successful frames: `705`
- Read failures: `1` (EOF transition)
- Wall-clock playback duration: `23.473 s`
- Presentation FPS (wall-clock): `30.034 fps`
- Processing throughput (active processing only): `228.248 fps`
- Stalls over threshold (`100 ms`): `0`

## GUI FPS vs Processing Throughput Distinction

- **Actual GUI presentation FPS** is represented by wall-clock presented frame cadence (independent viewer and probe presentation FPS): ~`30 fps`.
- **Instrumented processing throughput** is the active-processing-only rate from the corrected probe (`228.248 fps`), which is not the same metric as displayed playback FPS.

## Recovered 5,000-Operation Storage Artifact Counts (No Rerun)

Recovered from existing artifact:

- `data/captures/diagnostics/evidence_store_probe_20261206/storage_latency_metrics_sustained_after.json`

Counts:

- Success: `4993`
- Failure: `5`
- Timeout: `2`

## Remaining Playback Limitations

- This checkpoint validates ordinary recorded-video presentation behavior and EOF handling for the tested sample only.
- It does not evaluate full operational tracking-path throughput or imply end-to-end application FPS improvement from storage registration gains alone.
- GUI presentation quality can still vary by host display scheduling/compositor behavior and runtime load outside this isolated playback scope.
