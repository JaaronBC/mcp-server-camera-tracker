# Tracking Response-Contract Skill

Return JSON only with keys: `proposals`, `uncertainty_flags`, `supporting_evidence`, optional `decision`.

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

Valid minimal:
`{"proposals":[],"uncertainty_flags":["insufficient_evidence"],"supporting_evidence":["limited_history"],"decision":{"action":"inconclusive","investigation_id":"inv-1","reason":"insufficient_evidence"}}`

Invalid minimal:

- `{"decision":{"action":null}}` (`decision_action_invalid`)
- `{"proposals":[{"proposed_track_id":"track-1"}],"decision":{"action":"inconclusive","reason":"conflicting_evidence"}}` (`vlm_decision_proposal_conflict`)
