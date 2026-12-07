# Comprehensive System Evaluation (Code + Guarded Offline Validation)

- **Repository:** `mcp-server-camera-tracker`
- **Branch context:** `ObservationOcclusion`
- **Evaluation mode:** Existing code inspection + bounded offline tests only
- **Date:** 2026-12-06

## 1) Executive Summary

This system is a **research/prototype multi-agent tracking stack** with strong contract scaffolding and deterministic guardrails, but not yet fully substantiated as an operationally validated autonomous counter-UAS decision system.

### High-level status

- **Core runtime wiring:** `VERIFIED`
- **MCP tool lifecycle and contract routing:** `VERIFIED`
- **Scheduler/identity/depth advanced paths:** `DISABLED BY CONFIGURATION` by default
- **Depth + prediction numerical evidence:** `PARTIALLY IMPLEMENTED` (standalone/synthetic validated; live integrated mission validation missing)
- **Security and governance posture:** `PRESENT BUT UNVERIFIED` overall, with previously documented high-severity concerns requiring closure

### Bottom line readiness

- **Ready for controlled engineering demos and guarded offline experimentation.**
- **Not ready to claim live operational identity certainty, metric depth/altitude certainty, or autonomous risk assessment reliability in real crowded/occluded field conditions.**

---

## 2) Architecture and Runtime Scope Evaluated

### Runtime entrypoints and orchestration

- `main.py` runtime bootstrap and control loop wiring
- `server.py` MCP server execution entrypoint and tool registration imports
- `src/camera_tracker/agents/orchestration/runtime/{app.py,core.py,config.py}` lifecycle + callbacks

### Agent and contract layers

- Tracking agent: `src/camera_tracker/agents/tracking/agent_tracking.py`
- Observation agent: `src/camera_tracker/agents/observation/agent_observation.py`
- Reasoning agent: `src/camera_tracker/agents/reasoning/agent_reasoning.py`
- Shared provider execution/resolvers: `src/camera_tracker/core/providers/{llm_call.py,llm_execution.py,provider_call_budget.py}`

### Dashboard/perception/publishing slices

- Dashboard config + loop + rendering + prediction runtime
- State publication and coordinate metadata consistency path
- Model-depth runtime activation boundaries (`model_depth_runtime.py`)

---

## 3) Effective Runtime Configuration (Resolved in Current Environment)

The following values were obtained via direct module imports in this workspace environment (no configuration edits).

### 3.1 Feature gates and scheduler/depth/prediction controls

| Setting                                               |                 Effective value | Source                |
| ----------------------------------------------------- | ------------------------------: | --------------------- |
| `TRACKING_DECISION_IPC_ENABLED`                       |                         `False` | `dashboard/config.py` |
| `TRACKING_EXPERIMENTAL_SCHEDULER_ENABLED`             |                         `False` | `dashboard/config.py` |
| `IDENTITY_REGISTRY_ENABLED`                           |                         `False` | `dashboard/config.py` |
| `IDENTITY_SNAPSHOT_BRIDGE_ENABLED`                    |                         `False` | `dashboard/config.py` |
| `TRACKING_MODEL_DEPTH_ENABLED`                        |                         `False` | `dashboard/config.py` |
| `TRACKING_MAX_EFFECTIVE_HORIZON_SECONDS`              |                           `0.5` | `dashboard/config.py` |
| `TRACKING_EXPERIMENTAL_MAX_CONCURRENT_INVESTIGATIONS` |                             `1` | `dashboard/config.py` |
| `TRACKING_EXPERIMENTAL_QUEUE_CAPACITY`                |                            `64` | `dashboard/config.py` |
| `TRACKING_EXPERIMENTAL_QUEUE_TTL_SECONDS`             |                           `8.0` | `dashboard/config.py` |
| `TRACKING_MODEL_DEPTH_TARGET_HZ`                      |                           `5.0` | `dashboard/config.py` |
| `TRACKING_MODEL_DEPTH_DEVICE`                         |                        `"auto"` | `dashboard/config.py` |
| `TRACKING_MODEL_DEPTH_MODEL_PATH`                     | `models/depth/yolo26s-depth.pt` | `dashboard/config.py` |

### 3.2 IPC and timeout controls (main runtime)

| Setting                      |                                       Effective value | Source                                             |
| ---------------------------- | ----------------------------------------------------: | -------------------------------------------------- |
| Verification request timeout |                                                `8.0s` | `main.py` (`VERIFICATION_REQUEST_TIMEOUT_SECONDS`) |
| IPC max requests per cycle   |                                                  `32` | `main.py` resolver                                 |
| IPC tool timeout             |                                                `1.5s` | `main.py` resolver                                 |
| IPC poll interval            |                                                `0.5s` | `main.py` resolver                                 |
| Tool allowlist               | `get_identity_snapshot`, `get_track_evidence_history` | `main.py`                                          |

### 3.3 Agent model and output-limit defaults

| Agent                | Effective model |       Max output tokens | Timeout/Retry defaults            |
| -------------------- | --------------- | ----------------------: | --------------------------------- |
| Tracking             | `qwen-3.8-27b`  |                   `384` | shared resolver path              |
| Observation (text)   | `gpt-oss-120b`  |                   `448` | `8.0s`, retry `1`, backoff `0.1s` |
| Observation (visual) | `qwen-3.8-27b`  | N/A (verification mode) | max verification age `5.0s`       |
| Reasoning            | `gpt-oss-120b`  |                   `512` | `8.0s`, retry `1`, backoff `0.1s` |

---

## 4) Bounded Integrated Evaluation Results (This Run)

### 4.1 Command

```bash
./.venv/bin/python -m pytest -q \
  tests/test_main_cli.py \
  tests/test_observation_mcp_tools.py \
  tests/test_observation_scheduler_integration.py \
  tests/test_observation_evidence_preflight.py \
  tests/test_dashboard_tracking_loop.py \
  tests/test_dashboard_rendering.py \
  tests/test_detect_objects_shutdown.py \
  tests/test_orchestration_control.py
```

### 4.2 Result

- **82 passed, 6 subtests passed** in **17.18s**
- No failures in the selected integrated lifecycle/contract/rendering/shutdown surface.

### 4.3 Coverage interpretation

These runs provide confidence in:

- initialization/CLI/runtime path integrity,
- MCP observation tool routing and scheduler integration behavior,
- evidence preflight enforcement,
- dashboard loop + rendering consistency,
- shutdown/cleanup behavior in tested paths.

They **do not** by themselves establish live-provider reliability, real-scene tracking quality, or field-operational false-positive/false-negative rates.

---

## 5) Consolidated Performance and Validation Evidence (Existing Artifacts)

## 5.1 Standalone depth evidence (completed)

From `docs/reviews/depth_prediction_milestone_closeout_20261206.md` and linked artifacts:

- YOLO26n-depth MPS probe reports mean latency ~`23.345ms` (~`42.836 FPS`) in standalone probe context.
- Public indoor benchmarks reported (depth8 / nyu_depth_v2) with published metric summaries.
- Main runtime still defaults to depth disabled + different default checkpoint path unless overridden.

## 5.2 Synthetic prediction evidence (completed but bounded)

- Aggregate metrics corrected to avoid unit mixing (pixel vs meter aggregates separated).
- Deterministic fixtures support contract correctness and expected behavior under linear assumptions.
- Real-scene crowded/occluded performance and mission thresholds remain unverified.

## 5.3 Mocked scheduler/IPC performance evidence (directional)

From `docs/experiments/tracking_optimization_closeout.md`:

- Historical mocked IPC and scheduler benchmark summaries exist with measured throughput/latency trends.
- Some candidate scheduler acceptance gates are provisional (repeat variability documented).
- Live-provider evidence remains constrained/partial and not sufficient for operational claims.
- Scenario `06_follow_up_handoff` remains **unresolved** for lifecycle semantics: successful MCP tool execution can be observed before investigation-level follow-up completion criteria are satisfied.

## 5.4 Integrated deterministic evidence (current checkpoint)

- Current bounded integration run: **82 passing tests** across runtime lifecycle + rendering + orchestration slices.
- Prior focused occlusion/crowding checkpoint documented **63 passing tests** in targeted suites.

---

## 6) Research Objectives Matrix (Status Taxonomy)

Status vocabulary used: `VERIFIED`, `PARTIALLY IMPLEMENTED`, `DISABLED BY CONFIGURATION`, `PRESENT BUT UNVERIFIED`, `MISSING`, `BASELINE UNKNOWN`, `REGRESSED`.

| Objective                                                    | Status                             | Evidence basis                                                                                                  |
| ------------------------------------------------------------ | ---------------------------------- | --------------------------------------------------------------------------------------------------------------- |
| Independent async agent execution + IPC control plane        | `VERIFIED`                         | Runtime wiring in `main.py` + passing integrated lifecycle tests                                                |
| Autonomous tool selection/execution across agents            | `PARTIALLY IMPLEMENTED`            | Contracted tool-request paths exist; quality of autonomous decisions remains scenario-dependent/unverified live |
| Tracking/Observation collaboration for occlusion and overlap | `VERIFIED` (deterministic/mocked)  | Prior occlusion/crowding targeted test checkpoint + current integration passes                                  |
| Short-horizon prediction integration in runtime              | `PARTIALLY IMPLEMENTED`            | Runtime horizon active (`0.5s`), validation guards present; real-scene effectiveness unverified                 |
| Long-horizon prediction goal (e.g., 30s objective)           | `MISSING` (current runtime target) | Effective config/hardwired defaults remain short-horizon                                                        |
| Depth-informed tracking in main runtime                      | `DISABLED BY CONFIGURATION`        | `TRACKING_MODEL_DEPTH_ENABLED=False` currently                                                                  |
| Persistent identity registry + stable presentation           | `DISABLED BY CONFIGURATION`        | `IDENTITY_REGISTRY_ENABLED=False`, related bridge disabled                                                      |
| MCP registration and server startup viability                | `VERIFIED`                         | `server.py` registration path + prior parity audits                                                             |
| Operator-zone/airspace risk policy integration               | `MISSING`                          | No complete production-validated zone policy workflow in current evaluated paths                                |
| End-to-end autonomous live-provider reliability              | `PRESENT BUT UNVERIFIED`           | Existing artifacts indicate partial canaries and unresolved live robustness                                     |

### Mocked vs demonstrated autonomy boundary

- **Demonstrated now:** deterministic contracts, lifecycle routing, fallback/rejection safeguards, bounded scheduler behavior.
- **Not demonstrated sufficiently:** uncontrolled live-provider autonomy quality in real camera occlusion/crowding conditions with operational acceptance thresholds.

---

## 7) Defects, Security Findings, and Gaps

## 7.1 Newly observed in this checkpoint

- **Unresolved lifecycle defect (semantic):** successful MCP tool execution (`status: ok`) is not sufficient evidence that the full investigation is resolved.
- **Distinction required by contract surfaces:**
  - Tool execution status: tool call outcome (`ok`, `timeout`, `unavailable`, etc.).
  - Tool budget consumption: whether the per-investigation tool-call budget is exhausted.
  - Investigation completion: terminal follow-up decision outcome (`completed` / `inconclusive` / `rejected` / `expired`, etc.) after follow-up handling.
- **Current risk:** IPC-level terminal assignment of `resolved` on `ok` can represent still-incomplete investigations as resolved.
- **Scenario status:** `06_follow_up_handoff` remains **unresolved** and must not be interpreted as lifecycle-fixed by the recent correction pass.

## 7.1.1 Affected code locations (current behavior)

- `main.py` → `_run_tracking_decision_ipc_mcp_cycle(...)`:
  - Successful published tool result (`status == "ok"`) now calls `mark_terminal_investigation(..., state="resolved")`.
  - Non-`ok` published result calls `mark_tool_budget_exhausted_investigation(...)`.
- `src/camera_tracker/agents/orchestration/runtime/tracking_decision_ipc.py`:
  - `TERMINAL_INVESTIGATION_STATES = {"resolved", "closed"}`.
  - `orchestration_poll_pending_requests(...)` rejects new requests for terminal investigations with `status="terminal"`.
  - Result index persistence surface includes `terminal_investigations` and `tool_budget_exhausted_investigations`.
- `src/camera_tracker/dashboard/tracking_loop.py`:
  - Investigation completion is modeled separately via `_transition_investigation_terminal_locked(...)` after follow-up handling and decision normalization.
  - `_consume_tracking_decision_results_if_enabled(...)` treats MCP result ingestion as intermediate and performs additional follow-up/validation before terminal completion.

## 7.1.2 Tests with incorrect lifecycle assumption introduced in correction pass

- `tests/test_tracking_decision_ipc_execution.py::test_enforces_one_mcp_call_per_investigation_across_cycles_and_restart`
  - Assumes first successful MCP result is sufficient to classify the investigation as terminal (`terminal_investigation` rejection for second submit).
  - This over-approximates investigation completion semantics relative to dashboard follow-up completion criteria.

## 7.1.3 Reporting surfaces that can misrepresent incomplete investigations as resolved

- `latest_tracking_decision_result_index.json` (`terminal_investigations`) can record `investigation_state: resolved` immediately after tool success.
- IPC request rejection path (`terminal_investigation`) can externally imply fully completed investigation when follow-up completion has not yet been established.
- Any summary/audit view consuming only IPC terminal markers (without dashboard lifecycle/follow-up state) can overstate completion.

## 7.1.4 Existing safeguards that remain in place

- Per-investigation tool-call budget enforcement (`tool_budget_exhausted_investigations`) and one-call gating remain enforced.
- Terminal-state gating and duplicate result handling remain fail-closed in IPC transport.
- Dashboard follow-up safeguards remain active (snapshot/version checks, unsuccessful status rejection path, follow-up timeout to `expired`, terminal decision normalization).
- No changes were made to tool authorization allowlist, scheduler capability, or operational progression limits in this closeout.

## 7.2 Carry-forward high-priority risks from existing reviews

From `docs/reviews/adversarial_review.md` and follow-on audits:

- Model provenance/selection confidence and operational evaluation evidence gaps.
- Evidence-reference/file-boundary hardening concerns (path traversal class of risk documented historically).
- Simulation fallback/operator confusion risk if live provenance boundaries are not strictly enforced in operational modes.
- Log retention/atomicity/reliability concerns documented for long-running conditions.

## 7.3 Validation gaps (explicitly missing evidence)

- Real-scene false-positive/false-negative rates in crowded/occluded environments.
- Field ID continuity metrics (e.g., ID switches/fragmentation under real motion/occlusion).
- Deployment-calibrated depth/altitude trust claims with quantified error budgets.
- End-to-end operator workflow validation with acknowledge/escalate/audit outcomes.

---

## 8) Prioritized Next Actions

1. **Close file-boundary and provenance security findings** with dedicated regression tests and fail-closed behavior checks.
2. **Resolve lifecycle semantics defect** by aligning IPC terminal classification with investigation-level completion criteria (tool success vs follow-up completion) and add regression coverage at both IPC and dashboard lifecycle layers.
3. **Enable and validate advanced paths intentionally** (identity registry/depth/scheduler) in controlled staged profiles, not by implicit defaults.
4. **Run a falsification-focused real-scene evaluation campaign** (crowding, occlusion, hard negatives, low light, distractors) with explicit acceptance thresholds.
5. **Separate demo simulation from live readiness contracts** at UI/API/readiness gates with persistent provenance indicators.
6. **Add integrated prediction visualization evidence** (currently advisory/state-layer capability exists; dashboard predictive rendering remains limited).

---

## 9) Final Readiness Verdict

- **Engineering readiness:** `VERIFIED` for guarded development/demo iteration and deterministic contract testing.
- **Operational readiness claim for autonomous counter-UAS decisions:** **NOT YET SUBSTANTIATED** by currently available integrated live-validation evidence.

This evaluation should be used as a baseline for staged closure of security, live-validation, and operational-risk evidence gates.
