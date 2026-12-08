# EMA Depth Stabilization Read-Only Forensics

## Confirmed Methodology Defects
- Harness stores sample `frame_timestamp` from depth metadata (`model_depth.frame_timestamp`), not detection/frame output time; this causes repeated/non-uniform timestamps for motion metrics.
- Original stationary metrics pooled all tracks and all times, mixing multiple targets, lifecycle changes, and true movement.
- Original transition displacement used globally pooled sequences and included state-transition shocks rather than stationary-only noise.
- Cross-run alpha comparisons were not identity-matched and are sensitive to async depth availability differences.
- Scheduler monotonicity check uses sampled snapshots with `or 0` fallback, allowing apparent counter regressions from missing/partial samples.

## alpha_1_0
- samples raw/deduped: 8670/8670 (duplicates or repeats=0)
- stationary intervals found (wall-time + low bbox motion): 15
- stationary ground_z var/rms/maxΔ/ptp: 5.641251677242297/2.3751319283867787/7.403855621814728/7.403855621814728
- alpha inferred median/mean: 1.0/1.0
- alpha expected-from-dt median/mean: 1.0/1.0
- repeated-key fresh pairs / resmooth violations: 0 / 0
- transition count and |Δz| p95: 4018 / 2.9221630096435547

## alpha_0_2
- samples raw/deduped: 8961/8961 (duplicates or repeats=0)
- stationary intervals found (wall-time + low bbox motion): 12
- stationary ground_z var/rms/maxΔ/ptp: 11.280642499679105/3.358666774135104/8.032434475038105/10.861356266035138
- alpha inferred median/mean: 0.10567259626316308/0.14501969620534072
- alpha expected-from-dt median/mean: 0.10567259626316716/0.14294616945745273
- repeated-key fresh pairs / resmooth violations: 0 / 0
- transition count and |Δz| p95: 4665 / 0.5218883441898914

## Matched Cross-Run Comparison (Spatiotemporal Nearest Match)
- matched pairs: 587 (mean pixel mismatch=26.72469651190946)
- ground_z RMS alpha1/alpha0.2: 2.4190850556597057 / 2.5649533524696535
- ground_x RMS alpha1/alpha0.2: 4.565765895405039 / 4.553132590592732

## Offline Replay on Identical Raw Inputs
- tracks replayed: 95
- depth RMS raw/alpha1/alpha0.2: 1.065983196500481 / 1.065983196500481 / 1.045255606959121
- projected ground_z RMS raw/alpha1/alpha0.2: 2.6440020028617592 / 2.6440020028617592 / 2.5753435862876026
- RMS reduction (alpha0.2 vs alpha1): depth=0.01944457436984612, ground_z=0.025967611408706785

## Remaining Jitter Sources
- horizontal jitter (ground_x RMS alpha1/alpha0.2): 4.565765895405039 / 4.553132590592732
- depth-axis jitter (ground_z RMS alpha1/alpha0.2): 2.4190850556597057 / 2.5649533524696535
- radar-ground residual RMS alpha1 x/y: {'x': 0.062403499187212066, 'y': 1.1005448558796245}
- radar-ground residual RMS alpha0.2 x/y: {'x': 0.05546017562894208, 'y': 0.8712591746459505}
- interpretation: ground_x jitter is dominated by bbox/projection changes; depth EMA only affects z-path and does not materially alter x jitter.

## Scheduler Findings
- existing artifacts show `vlm_timeout` in status summaries
- no persisted per-sample scheduler counter trace was captured for definitive reset/failure attribution
- likely explanation for non-monotonic flag: asynchronous snapshot sampling artifact and missing-value fallback in monotonic check

## Limitations
- Track IDs are not stable across independent runs; matched comparison uses spatiotemporal nearest-neighbor rather than ID equality.
- No manual stationary ground-truth annotations exist in this artifact set; stationary intervals are motion-proxy intervals from pixel movement on wall-clock sequences.
- Rendered radar screen-space pixel coordinates are not persisted; radar metrics use serialized ground-space equivalents (`radar_x`,`radar_z`).

## Recommended Next Steps
- Persist both detection-frame timestamp and depth-measurement timestamp in diagnostics to avoid timeline ambiguity.
- Persist scheduler counters per sample to disambiguate true regressions vs read artifacts.
- Add a deterministic offline evaluator that replays a fixed raw-depth + bbox sequence through alpha settings for apples-to-apples jitter measurements.
