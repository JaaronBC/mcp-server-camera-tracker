# Tracking Response-Contract Skill

Return JSON only with keys: `proposals`, `uncertainty_flags`, `supporting_evidence`, and required `decision`.

If `decision` exists, `decision.action` must be one of:
`request_identity_snapshot`, `request_additional_tracking_evidence`, `propose_identity_association`, `inconclusive`.

Required consistency:

1. If action is `request_identity_snapshot`, `request_additional_tracking_evidence`, or `inconclusive`, do not emit actionable proposals.
   - Actionable = non-empty `proposed_track_id` or `proposed_app_identity_id`.
   - This directly avoids the observed failure (`inconclusive` + actionable `proposed_track_id`).
2. Request actions require `decision.investigation_id` and exactly one `tool_requests` item.
3. Tool mapping is strict:
   - `request_identity_snapshot` -> `get_identity_snapshot`
   - `request_additional_tracking_evidence` -> `get_track_evidence_history`
   - Required arguments for `get_identity_snapshot`: exactly one selector (`app_identity_id` or `detection_reference`).
   - Required arguments for `get_track_evidence_history`: `track_id`.
4. `inconclusive` requires non-empty `decision.reason`.
5. If `decision.evidence_references` is present, only trusted non-empty strings are allowed (`frame_reference`, `detection_reference`, `tracking_message_id`). Never invent references.
6. For `request_additional_tracking_evidence`, `arguments.track_id` must come from request context track identifiers (for example detection `yolo_track_id`). Never synthesize a new track id.
   - If more than one candidate track is plausible and no explicit trusted selector resolves it, do not pick one arbitrarily.
   - In that case prefer `request_identity_snapshot` (if exactly one valid selector exists) or `inconclusive`.
7. For `request_identity_snapshot`, selector rules are strict:
   - Provide exactly one of `app_identity_id` or `detection_reference`.
   - Use only selectors that appear in request context.
   - If no valid selector is available, choose `request_additional_tracking_evidence` or `inconclusive` instead.
8. If no trusted evidence references are present in request context, omit `decision.evidence_references` entirely.
9. A successful follow-up tool result can increase confidence but is not proof by itself. Use `propose_identity_association` only when continuity evidence is concrete; otherwise request more evidence or return `inconclusive`.
10. Action selection guidance (conservative, autonomous):

- Use `request_additional_tracking_evidence` when history/context is missing for a concrete continuity decision.
- Use `request_identity_snapshot` only when exactly one trusted selector is available and identity context is the blocker.
- Use `propose_identity_association` only when evidence supports a specific, non-ambiguous association and conflicts are low.
- Use `inconclusive` when evidence remains insufficient or conflicting after available context is considered.

Valid minimal:
`{"proposals":[],"uncertainty_flags":["insufficient_evidence"],"supporting_evidence":["limited_history"],"decision":{"action":"inconclusive","investigation_id":"inv-1","reason":"insufficient_evidence"}}`

Invalid minimal:

- `{"decision":{"action":null}}` (`decision_action_invalid`)
- `{"proposals":[{"proposed_track_id":"track-1"}],"decision":{"action":"inconclusive","reason":"conflicting_evidence"}}` (`vlm_decision_proposal_conflict`)
