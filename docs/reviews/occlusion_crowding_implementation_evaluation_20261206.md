# Existing Occlusion and Crowding Implementation Evaluation (2026-12-06)

## Scope and Method

- Reused prior depth/prediction milestone context from `docs/reviews/depth_prediction_milestone_closeout_20261206.md`.
- Performed focused offline evaluation only (deterministic/mocked tests, synthetic fixtures).
- No production configuration changes, no live camera testing, no model/dataset downloads, no capability expansion.

## Focused Offline Test Runs (This Checkpoint)

- `tests/test_tracking_estimate_proposals.py` → **17 passed**
- `tests/test_tracking_prediction_evidence_runtime.py` → **6 passed**
- `tests/test_tracking_prediction_detection_advisories.py` → **7 passed**
- `tests/test_observation_autonomy_cycle.py` → **27 passed**
- `tests/test_tracking_scheduler_lifecycle_integration.py::TestTrackingSchedulerLifecycleIntegration::test_scheduler_enabled_allows_independent_submission_while_waiting_for_evidence` → **1 passed**
- `tests/test_tracking_scheduler_lifecycle_integration.py::TestTrackingSchedulerLifecycleIntegration::test_scheduler_queue_expiration_and_late_completion_rejection` → **1 passed**
- `tests/test_observation_scheduler_integration.py::TestObservationSchedulerIntegration::test_scheduler_integrates_observation_ipc_lifecycle` → **1 passed**
- `tests/test_live_tracking_display.py::TestLiveTrackingDisplayMessage::test_apply_tracking_agent_updates_blends_ground_estimate_with_resolved_trail` → **1 passed**
- `tests/test_tracking_agent_phase1_observation_collaboration.py::TestTrackingAgentPhase1ObservationCollaboration::test_recovery_five_target_competing_candidates_group_safe` → **1 passed**
- `tests/test_tracking_agent_phase1_observation_collaboration.py::TestTrackingAgentPhase1ObservationCollaboration::test_reappearance_ambiguous_identity_remains_unresolved` → **1 passed**

**Total passed in this checkpoint run set:** **63**

---

## Capability-to-Evidence Matrix

| Capability                                                   | Relevant implementation                                                                                                            | Existing test coverage                                                                                                                                                                                                                                            | Test results | Configuration requirements                                                                                          | Known limitations                                                                    | Remaining unverified behavior                                           |
| ------------------------------------------------------------ | ---------------------------------------------------------------------------------------------------------------------------------- | ----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | ------------ | ------------------------------------------------------------------------------------------------------------------- | ------------------------------------------------------------------------------------ | ----------------------------------------------------------------------- |
| Temporary occlusion handling                                 | `TrackingEstimateProposalEngine` proposal gating + `tracking_prediction_runtime` promotion as `occlusion_candidate`                | `test_short_occlusion_generates_valid_pixel_prediction`, `test_valid_promotion_during_temporary_loss_and_no_observed_track_mutation`                                                                                                                              | Pass         | Prediction path active in tracking loop; short-horizon defaults                                                     | Short-horizon constant-velocity only; abstains on stale/insufficient evidence        | Real camera occlusion re-identification reliability under heavy clutter |
| Background blending                                          | `apply_tracking_agent_updates_to_tracks` ground-anchor blending on resolved trail                                                  | `test_apply_tracking_agent_updates_blends_ground_estimate_with_resolved_trail`                                                                                                                                                                                    | Pass         | Display/update pipeline active when tracking observation updates are present                                        | Visual blending is state update behavior, not independent identity proof             | Stability/quality under noisy long sequences                            |
| Crowded/overlapping observations                             | Advisory ambiguity handling in `tracking_prediction_runtime`; phase1 collaboration keeps ambiguous identities unresolved           | `test_competing_candidates_are_marked_ambiguous`, `test_competing_identities_for_single_track_are_ambiguous`, `test_recovery_five_target_competing_candidates_group_safe`, `test_reappearance_ambiguous_identity_remains_unresolved`                              | Pass         | Identity registry/advisory pipeline required for advisory outputs                                                   | Ambiguity is surfaced, not automatically resolved                                    | Dense crowd throughput + precision/recall trade-offs                    |
| Tracking ↔ Observation agent communication                   | Deterministic orchestration via `ops._evaluate_track_for_cycle` + IPC transport + follow-up tool routing                           | `test_scheduler_integrates_observation_ipc_lifecycle`, multiple `test_observation_autonomy_cycle` request/follow-up contract tests                                                                                                                                | Pass         | `OBSERVATION_TOOL_REQUESTS_ENABLED`, decision IPC flags for IPC lifecycle flows                                     | Tool request follows strict contract; malformed decisions are conservatively handled | Autonomous model quality when not mocked                                |
| Concurrent investigation scheduling                          | Scheduler queue/dispatch + capped concurrency + TTL/late result rejection in tracking loop scheduler lifecycle                     | `test_scheduler_enabled_allows_independent_submission_while_waiting_for_evidence`, `test_scheduler_queue_expiration_and_late_completion_rejection`                                                                                                                | Pass         | `TRACKING_EXPERIMENTAL_SCHEDULER_ENABLED`, concurrency caps (`TRACKING_EXPERIMENTAL_MAX_CONCURRENT_INVESTIGATIONS`) | Bounded queue/capacity semantics by design                                           | Performance and fairness under prolonged production-scale load          |
| Missing/contradictory evidence handling                      | Proposal eligibility rejects contradictory refs; stale/missing history and invalid coordinates abstain/reject                      | `test_contradictory_findings_abstain`, `test_insufficient_history_abstains`, `test_invalid_coordinates_abstain`, `test_stale_evidence_abstains`                                                                                                                   | Pass         | None beyond baseline pipeline wiring                                                                                | Conservative rejection may reduce recall in borderline cases                         | Real-world miss vs false-reject balance                                 |
| Uncertainty and abstention behavior                          | Contract requires uncertainty and allows `inconclusive`; observation flow can fallback to `predict_bounded` or `inconclusive`      | `test_missing_uncertainty_is_rejected` (in validation suite context), `test_timeout_or_unavailable_evidence_can_end_inconclusive`, `test_inconclusive_when_prediction_not_supported_and_needs_more_observations`, `test_valid_explicit_inconclusive_is_preferred` | Pass         | Contract validation enabled in coordinator/decision contract path                                                   | Inconclusive outcomes are expected and intentionally preserved                       | Decision quality under adversarial visual ambiguity                     |
| Safeguards: stale/ambiguous/invalid/insufficient rejection   | Coordinator + proposal engine + advisory runtime reject stale/invalid and mark ambiguity                                           | `test_stale_verification_is_rejected` (validation context), `test_stale_or_invalid_prediction_is_not_matched`, `test_effective_horizon_boundary_accepts_at_threshold_and_rejects_after`, ambiguity tests above                                                    | Pass         | Time-bound settings and effective horizon gates                                                                     | Bounded by configured thresholds                                                     | Field calibration drift / temporal jitter effects                       |
| Estimated observations not treated as confirmed observations | Prediction evidence stored separately (`classification: occlusion_candidate`) and does not mutate identity state as confirmed fact | `test_no_identity_mutation_side_effects`, `test_valid_promotion_during_temporary_loss_and_no_observed_track_mutation`                                                                                                                                             | Pass         | Identity registry/advisory path for full semantics                                                                  | Prediction remains advisory; requires further corroboration                          | End-to-end user/operator interpretation consistency                     |

---

## Agent Collaboration Boundaries (Current Implementation)

### Deterministic Orchestration responsibilities

- Builds deterministic observation summary and resolves action contract (`assess_now`, `predict_bounded`, `request_additional_tracking_evidence`, `inconclusive`).
- Performs strict validation and conservative fallbacks on malformed/invalid payloads.
- Manages IPC/request lifecycle and scheduler state transitions.

### Observation Agent responsibilities

- Produces visual-verification-oriented interpretation payloads and explicit decisions under contract.
- Supplies uncertainty/limitations/supporting/conflicting evidence fields.
- In this checkpoint’s tests, behavior is largely **mocked/stubbed** to verify contracts and lifecycle handling.

### Tracking Agent responsibilities

- Produces tracking decisions and proposals under decision contracts.
- Uses deterministic proposal engine for bounded prediction evidence generation.
- Does not directly bypass orchestration safeguards.

### Reasoning Agent separation note

- Reasoning pipeline remains a separate component; occlusion recovery safeguards in this checkpoint are validated via deterministic contracts/scheduler/evidence paths, not by conflating reasoning with recovery mechanics.

---

## Mocked Decisions vs Demonstrated Autonomous Behavior

- Demonstrated in this checkpoint: contract correctness, state transitions, fallback/rejection behavior, and deterministic synthetic outcomes.
- Not demonstrated here: end-to-end autonomous model quality in live uncontrolled scenes (occlusion/crowding real-world effectiveness).

---

## Demonstrated Defects vs Missing Validation

### Demonstrated defects (this checkpoint)

- **None observed** in the executed offline run set (all selected tests passed).

### Missing validation (still required)

- Real-world crowded/overlap robustness under deployment camera conditions.
- Long-duration throughput and stability under sustained concurrent investigations.
- Calibration drift and temporal jitter impact on ambiguity/staleness thresholds.
- Operator-facing false-positive/false-negative trade-off acceptance criteria.

---

Checkpoint concluded with existing implementation evidence and focused offline validation only.
