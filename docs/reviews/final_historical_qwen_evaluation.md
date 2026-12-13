# Historical Qwen Comparison — Floor-Effect Correction (Matched 16-Call Diagnostic, 2026-12-13)

## Scope and guardrails

- Evaluation-only diagnostic added (`scripts/historical_qwen_matched_16call_diagnostic.py`); no production behavior changes.
- No Reasoning Agent changes.
- No full OcclusionTest run.
- Existing scheduler/depth/radar/EMA/prediction behavior unchanged.

## Design executed

- Implementations:
  - Historical: `/private/tmp/mcp-camera-tracker-abdce73` @ `abdce73`
  - Current: workspace root @ current HEAD/working tree
- Matched settings for both implementations:
  - Model: `qwen-3.8-27b`
  - Endpoint: `https://128.171.10.83:9443/v1`
  - Max output tokens: `768`
  - Timeout: `8.0s`
  - Response format: `None`
  - Retry limit/backoff: `0 / 0.0`
  - Temperature/top_p: unset
  - Reasoning effort: unset for both (historical path does not support forwarding)
- Trial matrix: `2 implementations × 4 shared scenarios × 2 trials = 16 calls`.
- Interleaving: by scenario and trial, alternating historical/current in schedule.
- Budget constraint honored: prior run used `64`; this run used `16`; cumulative `80/80`.

Artifacts:

- `docs/experiments/historical_vs_current_matrix_20261213/matched_16call_20261213/run_manifest.json`
- `docs/experiments/historical_vs_current_matrix_20261213/matched_16call_20261213/trial_rows.json`
- `docs/experiments/historical_vs_current_matrix_20261213/matched_16call_20261213/execution_status.json`

## Parameter parity verification

From `trial_rows.json` (`provider_parameters_forwarded`), all rows (historical + current) match:

- `model = qwen-3.8-27b`
- `timeout_seconds = 8.0`
- `max_output_tokens = 768`
- `response_format = null`
- `extra_request_kwargs = null`

No asymmetric requested provider kwargs were observed in this run.

## Results (matched comparison)

### Aggregate by implementation

| Metric                         | Historical (H, n=8) | Current (C, n=8) |
| ------------------------------ | ------------------: | ---------------: |
| Provider completion            |              100.0% |           100.0% |
| Application decision available |               12.5% |            62.5% |
| Native contract valid          |               12.5% |            62.5% |
| Common semantic correct        |               12.5% |            62.5% |
| Tool argument valid            |               12.5% |            62.5% |
| Truncation rate                |               75.0% |            12.5% |
| Timeout rate                   |                0.0% |             0.0% |
| Fallback-like rate             |               87.5% |            37.5% |

Latency (ms):

- Historical: mean `5060.9`, median `5213.9`
- Current: mean `4652.9`, median `4726.0`

Token means:

- Historical: prompt `804.5`, completion `755.8`, reasoning `656.8`
- Current: prompt `882.4`, completion `639.1`, reasoning `542.0`

### Error distribution

- Historical: `vlm_output_truncated` = 6, `vlm_invalid_decision_contract` = 1, success (`error=null`) = 1
- Current: success (`error=null`) = 5, `vlm_invalid_decision_contract` = 2, `vlm_output_truncated` = 1

### Scenario breakdown (native contract valid / 2)

- Historical:
  - `clear_detection`: 0/2
  - `overlapping_detections`: 0/2
  - `insufficient_evidence`: 1/2
  - `follow_up_evidence_resolution`: 0/2
- Current:
  - `clear_detection`: 0/2
  - `overlapping_detections`: 1/2
  - `insufficient_evidence`: 2/2
  - `follow_up_evidence_resolution`: 2/2

## Selector/normalization notes

- Historical rows show no normalization fields populated (expected for that implementation path).
- Current rows show normalization activity and several `normalization_made_contract_valid=true` recoveries.
- In this 16-call run, dominant historical failure mode is truncation; dominant current residual failure mode is contract invalidity on a minority of rows.

## Interpretation (floor-effect correction)

The prior 60-trial matrix had floor effects (uniform zero completion/validity under profile extremes), which limited implementation-level inference. This matched 16-call diagnostic removes that confound by enforcing identical settings and interleaving under remaining budget.

Within this constrained sample, results favor the **current** implementation over **historical** on decision availability, contract validity, and semantic correctness (all `62.5%` vs `12.5%`), with much lower truncation (`12.5%` vs `75.0%`).

This is evidence consistent with an implementation improvement (especially normalization-assisted recoveries), not just profile differences.

## Limitations

1. Small sample (`n=8` per implementation) and no additional budget remain under the approved cap.
2. Diagnostic uses synthetic scenario payloads, not full production traffic distribution.
3. Current workspace includes uncommitted changes by design for “current” comparison; interpretation is tied to that state.

## Decision guidance

- Do **not** treat historical and current as equivalent after this floor-effect correction.
- Treat current behavior as materially better under matched settings, while still below high reliability due to remaining invalid/truncated outputs.
- If further confidence is needed, run an expanded matched diagnostic on a fresh authorized budget with the same parity instrumentation.
