# Nano Hybrid Experiment Final Closeout (2026-12-13)

## Final decision

- Recommendation accepted: **C** (do not promote hybrid architecture).
- Production default remains **Qwen-only** (`TRACKING_EXPERIMENTAL_HYBRID_ENABLED` unset/false).
- Additional live provider calls executed for this closeout: **0**.

## Scope and constraints compliance

- Zero additional provider calls: **satisfied** (offline artifact analysis only).
- No production model replacement: **satisfied**.
- No Reasoning Agent changes: **satisfied**.
- No broad prompt optimization/model adaptation project: **satisfied**.
- Existing scheduler/radar/depth/EMA/prediction math workstreams: **unchanged**.

---

## Phase 1 — Final offline analysis

### Artifacts analyzed

- Corrected Stage A run:
  - `docs/experiments/corrected_hybrid_stage_a_live_20261213_043858/raw/attempt_rows.jsonl`
  - `docs/experiments/corrected_hybrid_stage_a_live_20261213_043858/raw/tracking_vlm_attempt_diagnostics.jsonl`
- Previous Stage A canary artifacts:
  - `docs/experiments/nano_hybrid_bounded_canary_20261213_024209/raw/stage_call_rows.jsonl`
  - `docs/experiments/nano_hybrid_bounded_canary_20261213_024426/raw/stage_call_rows.jsonl`
- Prior forensic context:
  - `docs/reviews/nano_hybrid_stage_a_failure_investigation_20261213.md`
  - `docs/experiments/nano_hybrid_bounded_canary_failure_investigation_compare_20261213.json`

### Comparison summary (corrected Stage A vs previous Stage A canary)

| Metric | Corrected Stage A (4 attempts) | Previous Stage A Canary (10 attempts) |
|---|---:|---:|
| Provider completion rate | 100.0% (4/4) | 90.0% (9/10) |
| Canonical validation rate | 100.0% (4/4) | 90.0% (9/10) |
| Semantic correctness rate | 100.0% (4/4) | 70.0% (7/10) |
| Visual evidence eligibility | 0.0% (0/4) | 0.0% (0/10) |
| Truncation rate | 0.0% (0/4) | 10.0% (1/10) |
| Timeout rate | 0.0% (0/4) | 0.0% (0/10) |
| Retry rate | 0.0% (0/4) | 0.0% (0/10) |
| Fallback rate | 0.0% (0/4) | 10.0% (1/10) |
| Provider latency mean / median / p95 / max (ms) | 1236.005 / 878.789 / 2118.042 / 2333.663 | 2075.299 / 1644.691 / 3563.289 / 3793.701 |
| Investigation end-to-end mean / median / p95 / max (ms) | 1251.498 / 886.433 / 2154.333 / 2374.736 | 2090.468 / 1651.515 / 3609.956 / 3840.707 |
| Input tokens total (mean/attempt) | 4300 (1075.0) | 9385 (938.5) |
| Output tokens total (mean/attempt) | 247 (61.75) | 1138 (113.8) |

### Actual model-selected actions

- Corrected Stage A (`ambiguous_identity_candidates` only):
  - `request_identity_snapshot`: 2
  - `request_additional_tracking_evidence`: 2
- Previous Stage A canary (mixed scenarios):
  - `request_identity_snapshot`: 7
  - `request_additional_tracking_evidence`: 2
  - no usable action (truncated/non-usable): 1

### Expected actions and semantic appropriateness

Expected action sets were scenario-dependent (e.g., `clear_detection` expects `propose_identity_association` or `inconclusive`; ambiguity/insufficient-evidence scenarios allow evidence requests).

- Corrected Stage A expected-action match: **100.0% (4/4)**.
- Previous Stage A expected-action match: **70.0% (7/10)**.

Interpretation:

- The four corrected attempts were semantically appropriate for `ambiguous_identity_candidates`; they requested additional evidence conservatively and correctly.
- Non-visual outcomes were **not** treated as blanket failures; in this scenario, non-visual evidence requests are valid and expected.

### Why none of the four corrected attempts qualified for visual handoff

Visual handoff requires explicit eligibility (`visual_request_recognized=true`) via strict marker semantics (`explicit_visual_evidence_request`, including structured-marker compatibility).

Observed in all 4 corrected attempts:

- The model chose ordinary evidence actions (`request_identity_snapshot` or `request_additional_tracking_evidence`).
- No explicit visual-handoff marker was emitted in the decision payload/reason/provenance.
- Therefore `visual_request_recognized=false` and `hybrid_visual_route_selected=false` for all attempts.

This is a **model decision behavior outcome**, not a contract/runtime dispatch failure in corrected Stage A.

### Cost estimates

Pricing basis in repo artifacts covers `gpt-4.1-nano` only (input `$0.10/M`, output `$0.40/M`); Qwen unit pricing is not declared in analyzed artifacts.

- Corrected Stage A known estimated cost total: **$0.0005288**.
- Previous Stage A known estimated cost total: **$0.0008894** (lower bound; Qwen pricing not included).
- Combined known estimated cost (these 14 attempts): **$0.0014182** (lower bound).

Derived unit costs:

- Corrected Stage A known estimate per attempt: **$0.0001322**.
- Corrected Stage A known estimate per valid decision: **$0.0001322**.
- Previous Stage A known estimate per attempt: **$0.00008894** (lower bound).
- Previous Stage A known estimate per valid decision: **$0.00009882** (lower bound).

---

## Phase 2 — Preserve experimental work

### Retained assets (verified present)

- Experimental hybrid feature flag/routing path (`TRACKING_EXPERIMENTAL_HYBRID_ENABLED` + decision/visual model routing).
- Nano compact adapter and canonicalization path.
- Mocked lifecycle/runtime tests (`tests/test_visual_tracking_runtime.py`, `tests/test_tracking_decision_followup.py`).
- Provider compatibility and bounded canary harnesses (`scripts/corrected_hybrid_stage_a_live_validation.py`, prior canary scripts/reports).
- Raw evaluation artifacts under `docs/experiments/...`.
- Investigation reports under `docs/reviews/...`.

### Default safety behavior (Qwen-only) remains intact

Evidence:

- `src/camera_tracker/agents/tracking/agent_tracking.py`:
  - `_tracking_experimental_hybrid_enabled()` returns true only when `TRACKING_EXPERIMENTAL_HYBRID_ENABLED` is truthy.
  - Without the flag, tracking uses `TRACKING_AGENT_MODEL` default (`qwen-3.8-27b`).
- Guard test coverage:
  - `tests/test_visual_tracking_runtime.py::test_experimental_hybrid_disabled_uses_agent_model` validates hybrid-disabled route uses Qwen model.

Conclusion: experimental additions are preserved and remain opt-in; production default behavior is unchanged.

---

## Phase 3 — Reliability status audit by inference path

### 1) Qwen Tracking Agent path

- Current model: `qwen-3.8-27b` (`TRACKING_AGENT_MODEL` default).
- Output-token config: code default `TRACKING_AGENT_MAX_OUTPUT_TOKENS=384`; historical reliability evals also tested `768`.
- Timeout config: `TRACKING_AGENT_REQUEST_TIMEOUT_SECONDS=6.0` in dashboard config.
- Prompt config: strict JSON contract + tracking skill prompt (`load_tracking_agent_skill()`), optional argument/evidence guidance flags.

Known reliability evidence:

- Historical (2026-12-11, cap 768): `tracking_output_reliability_report.json`
  - schema-validation failure rate: **100%** (6/6 invalid decision contract)
  - truncation: **0%**, timeout: **0%**
  - semantic correctness: **0%**
- Latest mixed Stage A canary evidence (2026-12-13, 10 attempts):
  - overall canonical validation: **90%**, semantic correctness: **70%**, truncation: **10%**
  - no visual-handoff eligibility observed

Unresolved issues (tracking):

- Qwen-only contract reliability remains inconsistent across evaluation contexts.
- `clear_detection` semantics remain weak in recent bounded evidence.
- Hybrid path still lacks demonstrated autonomous visual-handoff initiation.

### 2) Observation Agent text inference path

- Current model: `gpt-oss-120b` (`DEFAULT_OBSERVATION_AGENT_MODEL`).
- Output-token config: `OBSERVATION_AGENT_MAX_OUTPUT_TOKENS` default `1536`.
- Timeout config: default `8.0s` (`DEFAULT_LLM_TIMEOUT_SECONDS`).
- Prompt config: strict Observation JSON contract (`DEFAULT_OBSERVATION_SYSTEM_PROMPT`) plus optional skill extension.

Latest reliability evidence (2026-12-11, cap 1536):

- JSON parse success: **100%**
- Structured validation success: **100%**
- Semantic correctness: **100%**
- Truncation: **0%** (`finish_reason=stop` in all trials)
- Timeout: **0%**
- Fallback frequency: **0%**

Unresolved issues (observation text):

- Reliability is strong in bounded evidence; remaining concern is operational latency distribution (mean ~4.37s, p95 ~5.34s) under broader runtime load.

### 3) Observation Agent visual inference path

- Current model: `qwen-3.8-27b` (`DEFAULT_OBSERVATION_VISUAL_MODEL`).
- Output-token config: default `OBSERVATION_VISUAL_MAX_OUTPUT_TOKENS=896`.
- Timeout config: default `8.0s` (`OBSERVATION_VISUAL_VERIFICATION_TIMEOUT_SECONDS`).
- Prompt config: strict visual verification JSON contract (`DEFAULT_OBSERVATION_VISUAL_SYSTEM_PROMPT`) with optional skill/rubric prompts.

Historical vs latest configuration evidence:

- Historical cap 768:
  - truncation: **26.7%**
  - timeout: **0%**
  - semantic correctness: **60.0%** overall (81.8% on successful calls)
- Latest recommended cap 896:
  - truncation: **0%**
  - timeout: **13.3%**
  - semantic correctness: **66.7%** overall (76.9% on successful calls)
  - parse/schema failures: **0%**

Unresolved issues (observation visual):

- Timeout risk at 896 under current 8s bound.
- Verification-status semantic drift remains (e.g., contradiction/inconclusive boundary behavior).

### Smallest remaining reliability experiments (before deterministic prediction)

1. **Tracking Qwen-only stability check (bounded, production-default settings only)**
   - Fixed defaults (`qwen-3.8-27b`, `TRACKING_AGENT_MAX_OUTPUT_TOKENS=384`, timeout 6s).
   - Small scenario-balanced sample focused on `clear_detection`, `follow_up_resolution`, and ambiguity paths.
   - Goal: quantify current contract-validity and semantic rates at actual default settings.

2. **Observation visual timeout-semantics check (bounded, no model change)**
   - Keep model/prompt family unchanged; evaluate only timeout/semantic stability at current default cap 896.
   - Goal: separate transport-timeout risk from semantic rubric drift.

3. **Cross-path reliability gate replay (offline first, then bounded live if needed)**
   - Re-apply existing reliability gates on retained artifacts and only run minimal live confirmations when an unresolved gate remains.

These are reliability-gate experiments, not a new model-adaptation project.

---

## Phase 4 — Consolidated closeout

### Why Nano was investigated

- To test whether a compact decision route could reduce cost/latency and autonomously trigger visual collaboration only when needed, while preserving strict canonical validation and safety invariants.

### Compatibility issues resolved

- Compact decision interface parity and structured marker compatibility for visual-intent extraction were restored.
- Hybrid lifecycle ownership and follow-up gating were tightened (Nano → Qwen → Nano sequencing constraints).
- Raw per-attempt instrumentation and budget accounting were strengthened.

### Improvements demonstrated

- Corrected Stage A achieved clean bounded execution quality (4/4 completion, 4/4 canonical-valid, 4/4 semantically correct, zero truncation/timeout/fallback).
- No safety invariant regressions were observed in corrected bounded run.

### Why hybrid is not promoted

- Core promotion criterion (autonomous visual evidence collaboration) was not demonstrated.
- Visual handoff eligibility remained 0% across previous and corrected Stage A slices.
- Without demonstrated model-selected visual collaboration, hybrid provides no validated lifecycle advantage over default Qwen-only production routing.

### Remaining limitations

- Qwen Tracking path remains reliability-sensitive by scenario/config context.
- Observation visual path remains bounded by timeout vs semantic consistency tradeoff.
- Qwen pricing detail is unavailable in artifacts, so total cross-model dollar accounting is a lower bound.

### Provider-call consumption and cost

- Original authorization cap: **36** attempts.
- Consumed before corrected run: **10**.
- Corrected Stage A consumed: **4**.
- Total consumed to date: **14**.
- Remaining authorization: **22**.
- Known estimated cost (lower bound, available pricing only): **$0.0014182**.

### Preserved experimental functionality

- Hybrid feature flag, Nano compact adapter, hybrid routing, lifecycle tests, compatibility tests/harnesses, and artifact/review corpus are retained.
- Experimental behavior remains disabled by default unless explicitly enabled.

### Recommended next steps

- Keep production tracking default Qwen-only.
- Execute only the smallest bounded reliability checks listed above for Tracking and Observation paths.
- Reassess deterministic prediction readiness only after those gate metrics are stable.
- Do not initiate another model adaptation track until current reliability gates are satisfied.
