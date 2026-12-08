# Focused Jitter Isolation Experiment (Deterministic A–F)

Run directory: `/Users/jaaroncabsaban/Documents/GitHub/mcp-server-camera-tracker/docs/experiments/focused_jitter_isolation_20261207_223237`
Generated at: `2026-12-07T22:32:37.921868`

## Methodology Corrections Applied
- Uses within-interval residual metrics (not pooled absolute positions).
- Computes consecutive displacement only inside contiguous intervals.
- Reports per-track, per-interval metrics with weighted aggregates.
- Emits explicit timestamp fields for detection/depth/radar/render/wall domains.

## Scenario Set
- A: pixel->ground projection only.
- B: A + raw depth override (no hold, no EMA).
- C: B + sample-and-hold.
- D: B + EMA on fresh samples only.
- E: production `_apply_per_track_model_depth_sample_and_hold` path.
- F: E + production ground->radar mapping surface.

## Key Readout
- `ground_z` RMS (B raw depth): `0.014645716610975135`
- `ground_z` RMS (E production hold+EMA): `0.0`
- Relative reduction B->E (%): `100.0`

## Minimal Recommended Evaluation Fix
- Keep this interval-residual methodology as canonical for jitter claims.
- Reject pooled absolute-position variance for stationary jitter comparisons.
- Keep timestamp-domain separation in diagnostics and analysis payloads.

## Artifacts
- Summary JSON: `/Users/jaaroncabsaban/Documents/GitHub/mcp-server-camera-tracker/docs/experiments/focused_jitter_isolation_20261207_223237/summary.json`
- Detailed traces: `/Users/jaaroncabsaban/Documents/GitHub/mcp-server-camera-tracker/docs/experiments/focused_jitter_isolation_20261207_223237/scenario_traces.jsonl`
- Report: `/Users/jaaroncabsaban/Documents/GitHub/mcp-server-camera-tracker/docs/experiments/focused_jitter_isolation_20261207_223237/report.md`
