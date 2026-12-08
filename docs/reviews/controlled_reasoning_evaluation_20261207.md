# Controlled Reasoning Evaluation (Provider-Free, Synthetic)

Date: 2026-12-07  
Scope: Tracking Agent + Observation Agent reasoning quality under synthetic ambiguous inputs, with deterministic baseline comparison and strict no-provider execution.

## Constraints and Method

- External provider calls: disabled (`provider_attempted_total=0` for observation runs; no tracking provider invocation).
- Camera/live tracking execution: disabled.
- Observation evaluation path: `scripts/observation_autonomy_provider_harness.py` in `preflight_only=True` with synthetic fixture variants.
- Tracking evaluation path: synthetic proposals passed directly to `AgentCoordinator.build_tracking_agent_observation(...)` over `yolo-id-swap` scenario from `scripts/tracking_agent_phase1_validation.py`.
- Consolidated artifact: `data/captures/diagnostics/reasoning_eval_20261207_1796631775/controlled_reasoning_eval_report.json`.

## Observation Agent Results

Fixture matrix outcomes:

1. `baseline_summary_inference`
   - Explicit autonomy: `false`
   - Tool-request autonomy: `false`
   - Evidence retrieval status: `retrieved` (orchestration fallback path)
   - Final action: `assess_now`
2. `explicit_tool_then_terminal`
   - Explicit autonomy: `true`
   - Tool-request autonomy: `true`
   - Tool contract validation: `true`
   - Evidence retrieval status: `retrieved`
   - Terminal provenance: `explicit_terminal_with_evidence_support`
   - Final action: `predict_bounded`
3. `invalid_tool_contract`
   - Explicit autonomy: `true`
   - Tool-request autonomy: `false`
   - Tool contract validation: `false` (unsupported argument path)
   - Evidence retrieval status: `not_requested`
   - Final action: `predict_bounded`
4. `explicit_abstention`
   - Explicit autonomy: `true`
   - Tool-request autonomy: `false` (no tool request by design)
   - Evidence retrieval status: `not_requested`
   - Final action: `inconclusive`

Cross-checks:

- Deterministic measurement integrity preserved in all runs (`deterministic_measurements_protected=true`).
- Preflight latency remained low (pass-1 ~0.195–0.405 ms; pass-2 ~0.219–0.258 ms when present).
- Token usage not available in provider-free preflight mode.

## Tracking Agent Results (Synthetic No-Provider)

Scenario: `yolo-id-swap` with expected mapping:

- `det-amb-1 -> track-A`
- `det-amb-2 -> track-B`

Modes:

1. `deterministic_baseline` (no proposals)
   - Correct rate: `0.0` (0/2)
   - Fallback count: `2`
   - Accepted count: `2` (accepted fallback assignments remained swapped)
2. `mock_reasoned` (evidence-aligned proposals)
   - Correct rate: `1.0` (2/2)
   - Fallback count: `0`
   - Evidence-reference validity: `1.0` (2/2)
   - Unsupported-claim count: `0`
3. `mock_unsupported_claims` (intentionally conflicting)
   - Correct rate: `0.0` (0/2)
   - Accepted count: `0`
   - Abstention-like uncertainty count: `2`
   - Unsupported-claim count: `2`
   - Evidence-reference validity: `0.5` (1/2)

Comparison deltas:

- `reasoned_vs_baseline_correct_rate_delta = +1.0`
- `unsupported_vs_reasoned_unsupported_claim_delta = +2`

## Interpretation

- Observation agent behavior shows measurable value when explicit, contract-valid tool-request reasoning is used: it cleanly transitions from request -> evidence retrieval -> terminal decision with evidence-linked provenance.
- Observation contract checks correctly block invalid tool arguments without mutating deterministic measurements.
- Tracking synthetic comparison shows clear upside over deterministic fallback in ambiguous ID-swap conditions when proposals are evidence-aligned.
- Deliberately unsupported tracking claims were rejected and surfaced through uncertainty/validation signals, indicating guardrail effectiveness in this synthetic regime.

## Recommendation

Proceed with bounded live-model experiments only after keeping these controls:

- Preserve strict tool-contract validation and deterministic-measurement protection.
- Keep per-run provider request budgets and explicit outcome classification enabled.
- Start with low request caps and retain side-by-side deterministic baseline metrics (`correct_rate`, unsupported-claim rate, abstention rate, evidence-reference validity).
- Continue publishing provider-free canary fixtures alongside any live runs to detect regressions in abstention/contract behavior.
