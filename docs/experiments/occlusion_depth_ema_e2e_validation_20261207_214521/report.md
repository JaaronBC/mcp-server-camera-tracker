# Occlusion Depth Caching + EMA End-to-End Validation

Run directory: `/Users/jaaroncabsaban/Documents/GitHub/mcp-server-camera-tracker/docs/experiments/occlusion_depth_ema_e2e_validation_20261207_214521`
Generated at: `2026-12-07T21:51:16.653560`

## Test Configuration
- Video: `data/samples/OcclusionTest.mp4`
- Video fps: `29.9700`
- Video frame_count: `2699`
- Video duration_seconds: `90.056633`
- Depth settings preserved: `TRACKING_MODEL_DEPTH_ENABLED=1`, `TRACKING_MODEL_DEPTH_TARGET_HZ=5`, `TRACKING_MODEL_DEPTH_DISPLAY_MAX=8.0`
- Comparative EMA settings: `TRACKING_MODEL_DEPTH_EMA_ALPHA=1.0` and `TRACKING_MODEL_DEPTH_EMA_ALPHA=0.2`

## Full Video Completion Status
- alpha_1_0: return_code=-15, reached_expected_video_end=True, observed_final_frame_timestamp=89.95653333333334
- alpha_0_2: return_code=-15, reached_expected_video_end=True, observed_final_frame_timestamp=89.9899

## EMA Runtime Confirmation
- alpha_1_0: configured_alpha=1.0, inferred_alpha_median=1.0, inferred_alpha_mean=1.0, samples=1888
- alpha_0_2: configured_alpha=0.2, inferred_alpha_median=0.10567259626316523, inferred_alpha_mean=0.1415806919773255, samples=2210

## Before vs After Metrics
- ground_x_variance_stationary: before=20.055147453888043 after=20.108781032654903 delta=0.05363357876685981 relative_delta=0.0026743048830818743
- ground_z_variance_stationary: before=9.355810880151857 after=9.198468255291067 delta=-0.15734262486079054 relative_delta=-0.016817636319967667
- ground_x_rms_jitter_stationary: before=4.478297383368822 after=4.484281551447779 delta=0.005984168078956742 relative_delta=0.001336259646619341
- ground_z_rms_jitter_stationary: before=3.0587270032076836 after=3.032897666471961 delta=-0.02582933673572274 relative_delta=-0.008444472719741103
- ground_x_max_consecutive_displacement: before=18.881241480509438 after=18.881241480509438 delta=0.0 relative_delta=0.0
- ground_z_max_consecutive_displacement: before=19.86327220775463 after=19.88094753689236 delta=0.017675329137730955 relative_delta=0.0008898498169314972
- depth_update_frequency_hz: before=22.533104877318525 after=26.191828194052885 delta=3.65872331673436 relative_delta=0.16237102417328977
- effective_fps_wall_clock: before=4.057517827613673 after=3.9929714888533208 delta=-0.06454633876035265 relative_delta=-0.0159078386103639

## Occlusion / Recovery Validation
- alpha_1_0: cache_not_overwritten=True (violations=0), held_no_resmooth=True (violations=0), recovery_preserves_smoothing_ratio=1.0, recovery_events=1892, multi_track_independence=True
- alpha_0_2: cache_not_overwritten=True (violations=0), held_no_resmooth=True (violations=0), recovery_preserves_smoothing_ratio=1.0, recovery_events=2215, multi_track_independence=True

## Concurrent Scheduling Health
- alpha_1_0: samples=3115, completions_monotonic_non_decreasing=False, last_error_values=['vlm_timeout']
- alpha_0_2: samples=3405, completions_monotonic_non_decreasing=False, last_error_values=['vlm_timeout']

## Remaining Jitter Sources
- Horizontal-axis jitter (`ground_x`) can remain influenced by detector bounding-box movement; depth-axis (`ground_z`) mostly reflects depth fluctuations and EMA response.
- This report separates horizontal/depth metrics and does not compare raw depth units directly against projected ground coordinates, avoiding cross-scale step-response errors.
- Visual jitter resolution is not claimed here; quantitative diagnostics are reported without asserting visual elimination.

## Artifacts
- Consolidated summary JSON: `/Users/jaaroncabsaban/Documents/GitHub/mcp-server-camera-tracker/docs/experiments/occlusion_depth_ema_e2e_validation_20261207_214521/summary.json`
- Consolidated report: `/Users/jaaroncabsaban/Documents/GitHub/mcp-server-camera-tracker/docs/experiments/occlusion_depth_ema_e2e_validation_20261207_214521/report.md`
- alpha_1_0 stdout log: `/Users/jaaroncabsaban/Documents/GitHub/mcp-server-camera-tracker/docs/experiments/occlusion_depth_ema_e2e_validation_20261207_214521/alpha_1_0/runtime_stdout.log`
- alpha_1_0 per-track diagnostics: `/Users/jaaroncabsaban/Documents/GitHub/mcp-server-camera-tracker/docs/experiments/occlusion_depth_ema_e2e_validation_20261207_214521/alpha_1_0/per_track_diagnostics.jsonl`
- alpha_1_0 YOLO-frame snapshots: `/Users/jaaroncabsaban/Documents/GitHub/mcp-server-camera-tracker/docs/experiments/occlusion_depth_ema_e2e_validation_20261207_214521/alpha_1_0/yolo_frames.jsonl`
- alpha_1_0 metrics JSON: `/Users/jaaroncabsaban/Documents/GitHub/mcp-server-camera-tracker/docs/experiments/occlusion_depth_ema_e2e_validation_20261207_214521/alpha_1_0/metrics.json`
- alpha_0_2 stdout log: `/Users/jaaroncabsaban/Documents/GitHub/mcp-server-camera-tracker/docs/experiments/occlusion_depth_ema_e2e_validation_20261207_214521/alpha_0_2/runtime_stdout.log`
- alpha_0_2 per-track diagnostics: `/Users/jaaroncabsaban/Documents/GitHub/mcp-server-camera-tracker/docs/experiments/occlusion_depth_ema_e2e_validation_20261207_214521/alpha_0_2/per_track_diagnostics.jsonl`
- alpha_0_2 YOLO-frame snapshots: `/Users/jaaroncabsaban/Documents/GitHub/mcp-server-camera-tracker/docs/experiments/occlusion_depth_ema_e2e_validation_20261207_214521/alpha_0_2/yolo_frames.jsonl`
- alpha_0_2 metrics JSON: `/Users/jaaroncabsaban/Documents/GitHub/mcp-server-camera-tracker/docs/experiments/occlusion_depth_ema_e2e_validation_20261207_214521/alpha_0_2/metrics.json`
