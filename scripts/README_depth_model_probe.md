# Depth Model Probe (Isolated)

This probe validates and benchmarks `yolo26n-depth.pt` in isolation from the production tracking pipeline.

## What it does

- Loads local checkpoints only (`yolo26n-depth.pt` and `yolo11n.pt`) with no model downloads.
- Reuses `ModelDepthRuntime` for all depth inference execution.
- Verifies requested vs actual inference device and reports explicit CPU fallback when needed.
- Verifies `results[0].depth` structure and value range.
- Benchmarks latency with 5 warmup and 30 measured runs (CPU and MPS if available).
- Saves artifacts:
  - sample image copy
  - raw depth map (`.npy`)
  - single in-place spatial depth graph (`.jpg`) with bbox annotations and model-only depth coordinates
  - full JSON report
- Tests repeated identical-frame consistency.
- Tests short consecutive-frame temporal stability (without per-frame normalization).
- Samples median depth from interior YOLO person boxes and reports native unverified model depth values.
- Uses model inference as the sole depth measurement pipeline in the spatial visualization.

## Depth semantics

- The probe reports `model_depth.value` in model-native, unverified units.
- The probe does not synthesize or backfill legacy normalized `relative_depth` values.
- Missing model values are explicitly reported as unavailable with reason metadata.
- Stale and out-of-range values are explicitly represented in serialized measurement metadata.

## Run

```bash
/Users/jaaroncabsaban/Documents/GitHub/mcp-server-camera-tracker/.venv/bin/python \
  /Users/jaaroncabsaban/Documents/GitHub/mcp-server-camera-tracker/scripts/depth_model_probe.py
```

Optional flags:

```bash
--warmup-runs 5
--measured-runs 30
--repeat-runs 10
--sequence-length 8
--scan-limit 120
--det-conf 0.25
--device auto
--display-max-depth 8.0
--max-freshness-seconds 2.0
--synthetic-fixtures-json '[{"label":"fixture-a"},{"label":"fixture-b","value":6.2,"freshness_seconds":0.2}]'
```

Output is written under `captures/diagnostics/depth_probe_<timestamp>/` unless `--output-dir` is provided.
