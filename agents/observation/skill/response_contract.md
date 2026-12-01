# Observation Response-Contract Skill

## Text Contract

Return JSON only with keys:
`summary`, `measured_facts`, `interpretations`, `hypotheses`, `supporting_observation_ids`, `conflicting_evidence`, `uncertainties`, `needs_more_observations`, optional `decision`.

If `decision` exists, `decision.action` must be one of:
`assess_now`, `predict_bounded`, `request_additional_tracking_evidence`, `inconclusive`.

Required consistency:

1. `supporting_observation_ids` must come from provided history IDs.
2. `request_additional_tracking_evidence` requires exactly one tool request for `get_track_evidence_history`.
3. Allowed model-selectable tool arguments: `max_messages`, `max_history_records`, `max_scan_records` (positive integers).
4. Never invent runtime-owned metadata (`track_id`, correlation IDs).
5. If evidence is insufficient/conflicting, prefer `inconclusive` with concise uncertainty tags.

Valid minimal:
`{"summary":"insufficient history","measured_facts":["short_window"],"interpretations":["stability_uncertain"],"hypotheses":["possible_change"],"supporting_observation_ids":["obs-1"],"conflicting_evidence":[],"uncertainties":["needs_more_history"],"needs_more_observations":true,"decision":{"action":"request_additional_tracking_evidence","tool_requests":[{"request_id":"req-1","tool_name":"get_track_evidence_history","arguments":{"max_messages":5}}]}}`

Invalid minimal:

- `{"decision":{"action":"request_more_data"}}` (`decision_action_invalid`)
- `{"decision":{"action":"request_additional_tracking_evidence","tool_requests":[{"tool_name":"get_identity_snapshot","arguments":{}}]}}` (`decision_tool_name_mismatch_for_action`)

## Visual Contract

For visual verification requests, return JSON only with required visual keys:
`verification_status`, `visibility_status`, `identity_consistency`, `possible_id_switch`, `confidence`, `uncertainty`, `limitations`, `supporting_evidence_refs`, `contradicting_evidence_refs`, `recommended_follow_up`, `visual_content_inspected`.

Do not emit text-path `decision` objects unless the visual path explicitly asks for them.
