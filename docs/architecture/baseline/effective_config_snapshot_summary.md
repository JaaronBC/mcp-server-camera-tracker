# Effective Configuration Snapshot (Sanitized)

## agent_models

- `tracking.agent_model`: effective=`qwen-3.8-27b` default=`qwen-3.8-27b` env=TRACKING_AGENT_MODEL present=True
- `observation.text_model`: effective=`gpt-oss-120b` default=`gpt-oss-120b` env=OBSERVATION_AGENT_MODEL present=True
- `observation.visual_model`: effective=`qwen-3.8-27b` default=`qwen-3.8-27b` env=OBSERVATION_VISUAL_AGENT_MODEL present=False
- `reasoning.model`: effective=`gpt-oss-120b` default=`gpt-oss-120b` env=REASONING_AGENT_MODEL present=True

## provider_configuration

- `provider.openai_base_url_tracking`: effective=`https://128.171.10.83:9443/v1` default=`https://128.171.10.83:9443/v1` env=OPENAI_BASE_URL present=False
- `provider.openai_base_url_observation`: effective=`https://128.171.10.83:9443/v1` default=`https://128.171.10.83:9443/v1` env=OPENAI_BASE_URL present=False
- `provider.openai_base_url_reasoning`: effective=`https://128.171.10.83:9443/v1` default=`https://128.171.10.83:9443/v1` env=OPENAI_BASE_URL present=False
- `provider.api_key_configured`: effective=`True` default=`False` env=OPENROUTER_API_KEY present=True

## timeouts

- `tracking.request_timeout_seconds`: effective=`1.0` default=`1.0` env=TRACKING_AGENT_REQUEST_TIMEOUT_SECONDS present=False
- `observation.llm_timeout_seconds`: effective=`8.0` default=`8.0` env=DASHBOARD_AGENT_LLM_TIMEOUT_SECONDS present=False
- `reasoning.llm_timeout_seconds`: effective=`8.0` default=`8.0` env=DASHBOARD_AGENT_LLM_TIMEOUT_SECONDS present=False
- `verification.request_timeout_seconds`: effective=`8.0` default=`8.0` env=VERIFICATION_REQUEST_TIMEOUT_SECONDS present=False
- `tracking_decision.ipc_tool_timeout_seconds`: effective=`1.5` default=`1.5` env=PHASE2D_TRACKING_DECISION_IPC_TOOL_TIMEOUT_SECONDS present=False

## output_token_limits

- `tracking.max_output_tokens`: effective=`384` default=`384` env=TRACKING_AGENT_MAX_OUTPUT_TOKENS present=False
- `observation.max_output_tokens`: effective=`448` default=`448` env=OBSERVATION_AGENT_MAX_OUTPUT_TOKENS present=False
- `reasoning.max_output_tokens`: effective=`512` default=`512` env=REASONING_AGENT_MAX_OUTPUT_TOKENS present=False

## retry_policies

- `observation.retry_limit`: effective=`1` default=`1` env=DASHBOARD_AGENT_LLM_RETRY_LIMIT present=False
- `observation.retry_backoff_seconds`: effective=`0.1` default=`0.1` env=DASHBOARD_AGENT_LLM_RETRY_BACKOFF_SECONDS present=False
- `reasoning.retry_limit`: effective=`1` default=`1` env=DASHBOARD_AGENT_LLM_RETRY_LIMIT present=False
- `reasoning.retry_backoff_seconds`: effective=`0.1` default=`0.1` env=DASHBOARD_AGENT_LLM_RETRY_BACKOFF_SECONDS present=False

## ipc_and_batch_limits

- `tracking_decision.ipc_enabled_main_gate`: effective=`False` default=`False` env=PHASE2D_TRACKING_DECISION_IPC_ENABLED present=False
- `tracking_decision.ipc_interval_seconds`: effective=`0.5` default=`0.5` env=PHASE2D_TRACKING_DECISION_IPC_INTERVAL_SECONDS present=False
- `tracking_decision.ipc_max_requests_per_cycle`: effective=`32` default=`32` env=PHASE2D_TRACKING_DECISION_IPC_MAX_REQUESTS_PER_CYCLE present=False
- `tracking_decision.ipc_max_results_per_poll`: effective=`8` default=`8` env=PHASE2D_TRACKING_DECISION_IPC_MAX_RESULTS_PER_POLL present=False

## queue_and_concurrency_limits

- `verification.queue_capacity`: effective=`32` default=`32`
- `verification.max_concurrency`: effective=`2` default=`2`
- `verification.results_capacity`: effective=`512` default=`512`
- `scheduler.max_concurrent_investigations`: effective=`1` default=`1` env=TRACKING_EXPERIMENTAL_MAX_CONCURRENT_INVESTIGATIONS present=False
- `scheduler.queue_capacity`: effective=`64` default=`64` env=TRACKING_EXPERIMENTAL_QUEUE_CAPACITY present=False
- `scheduler.queue_ttl_seconds`: effective=`8.0` default=`8.0` env=TRACKING_EXPERIMENTAL_QUEUE_TTL_SECONDS present=False
- `scheduler.max_nonterminal_investigations`: effective=`256` default=`256` env=TRACKING_EXPERIMENTAL_MAX_NONTERMINAL_INVESTIGATIONS present=False
- `scheduler.max_follow_up_pending`: effective=`128` default=`128` env=TRACKING_EXPERIMENTAL_MAX_FOLLOW_UP_PENDING present=False

## feature_flags

- `tracking.experimental_scheduler_enabled`: effective=`False` default=`False` env=TRACKING_EXPERIMENTAL_SCHEDULER_ENABLED present=False
- `tracking.identity_registry_enabled`: effective=`False` default=`False` env=IDENTITY_REGISTRY_ENABLED present=False
- `tracking.identity_reassociation_enabled`: effective=`False` default=`False` env=PHASE2D_IDENTITY_REASSOCIATION_ENABLED present=False
- `tracking.stable_identity_visualization_enabled`: effective=`False` default=`False` env=PHASE2E_STABLE_IDENTITY_VISUALIZATION_ENABLED present=False
- `tracking.model_depth_enabled`: effective=`False` default=`False` env=TRACKING_MODEL_DEPTH_ENABLED present=False
- `observation.identity_claim_verification_enabled`: effective=`False` default=`False` env=OBSERVATION_IDENTITY_CLAIM_VERIFICATION_ENABLED present=False
- `tracking.identity_evidence_enabled_tracking`: effective=`False` default=`False` env=TRACKING_IDENTITY_EVIDENCE_ENABLED present=False
- `tracking.identity_evidence_enabled_observation`: effective=`False` default=`False` env=TRACKING_IDENTITY_EVIDENCE_ENABLED present=False

## skill_activation

- `tracking.skill_enabled`: effective=`False` default=`False` env=TRACKING_SKILL_ENABLED present=False
- `tracking.response_contract_skill_enabled`: effective=`False` default=`False` env=TRACKING_RESPONSE_CONTRACT_SKILL_ENABLED present=False
- `observation.text_skill_enabled`: effective=`False` default=`False` env=OBSERVATION_TEXT_SKILL_ENABLED present=False
- `observation.visual_response_contract_skill_enabled`: effective=`False` default=`False` env=OBSERVATION_VISUAL_RESPONSE_CONTRACT_SKILL_ENABLED present=False

## provider_budget

- `provider_budget.enabled`: effective=`False` default=`False` env=PROVIDER_CALL_BUDGET_ENABLED present=False
- `provider_budget.total_limit`: effective=`0` default=`0` env=PROVIDER_CALL_BUDGET_TOTAL_LIMIT present=False
- `provider_budget.per_role_limits`: effective=`{'tracking_vlm': 0, 'observation_text': 0, 'reasoning_text': 0, 'observation_visual': 0}` default=`{'tracking_vlm': 0, 'observation_text': 0, 'reasoning_text': 0, 'observation_visual': 0}`
- `provider_budget.state_path`: effective=`/Users/jaaroncabsaban/Documents/GitHub/mcp-server-camera-tracker/captures/provider_call_budget_state.json` default=`/Users/jaaroncabsaban/Documents/GitHub/mcp-server-camera-tracker/captures/provider_call_budget_state.json` env=PROVIDER_CALL_BUDGET_STATE_PATH present=False
- `provider_budget.lock_path`: effective=`/Users/jaaroncabsaban/Documents/GitHub/mcp-server-camera-tracker/captures/provider_call_budget_state.lock` default=`/Users/jaaroncabsaban/Documents/GitHub/mcp-server-camera-tracker/captures/provider_call_budget_state.lock` env=PROVIDER_CALL_BUDGET_LOCK_PATH present=False
- `provider_budget.log_path`: effective=`/Users/jaaroncabsaban/Documents/GitHub/mcp-server-camera-tracker/captures/provider_call_budget_events.jsonl` default=`/Users/jaaroncabsaban/Documents/GitHub/mcp-server-camera-tracker/captures/provider_call_budget_events.jsonl` env=PROVIDER_CALL_BUDGET_LOG_PATH present=False

## artifact_paths

- `tracking.identity_snapshot_path`: effective=`/Users/jaaroncabsaban/Documents/GitHub/mcp-server-camera-tracker/captures/latest_tracking_identity_snapshot.json` default=`/Users/jaaroncabsaban/Documents/GitHub/mcp-server-camera-tracker/captures/latest_tracking_identity_snapshot.json` env=TRACKING_IDENTITY_SNAPSHOT_PATH present=False
- `tracking.identity_evidence_root_dir`: effective=`/Users/jaaroncabsaban/Documents/GitHub/mcp-server-camera-tracker/captures/tracking_evidence` default=`/Users/jaaroncabsaban/Documents/GitHub/mcp-server-camera-tracker/captures/tracking_evidence` env=TRACKING_IDENTITY_EVIDENCE_ROOT_DIR present=False
- `tracking.vlm_diagnostics_path`: effective=`/Users/jaaroncabsaban/Documents/GitHub/mcp-server-camera-tracker/captures/diagnostics/tracking_vlm_attempt_diagnostics.jsonl` default=`/Users/jaaroncabsaban/Documents/GitHub/mcp-server-camera-tracker/captures/diagnostics/tracking_vlm_attempt_diagnostics.jsonl` env=TRACKING_VLM_ATTEMPT_DIAGNOSTICS_PATH present=False
- `observation.text_skill_path`: effective=`/Users/jaaroncabsaban/Documents/GitHub/mcp-server-camera-tracker/agents/observation/skill/response_contract.md` default=`/Users/jaaroncabsaban/Documents/GitHub/mcp-server-camera-tracker/agents/observation/skill/response_contract.md` env=OBSERVATION_TEXT_SKILL_PATH present=False
- `observation.visual_skill_path`: effective=`/Users/jaaroncabsaban/Documents/GitHub/mcp-server-camera-tracker/skills/independent-track-verification/runtime.md` default=`/Users/jaaroncabsaban/Documents/GitHub/mcp-server-camera-tracker/skills/independent-track-verification/runtime.md` env=OBSERVATION_VISUAL_SKILL_PATH present=False
- `observation.visual_response_contract_skill_path`: effective=`/Users/jaaroncabsaban/Documents/GitHub/mcp-server-camera-tracker/agents/observation/skill/response_contract.md` default=`/Users/jaaroncabsaban/Documents/GitHub/mcp-server-camera-tracker/agents/observation/skill/response_contract.md` env=OBSERVATION_VISUAL_RESPONSE_CONTRACT_SKILL_PATH present=False
- `dashboard.latest_tracking_frame_path`: effective=`/Users/jaaroncabsaban/Documents/GitHub/mcp-server-camera-tracker/captures/latest_tracking_frame.json` default=`/Users/jaaroncabsaban/Documents/GitHub/mcp-server-camera-tracker/captures/latest_tracking_frame.json`
- `dashboard.latest_radar_state_path`: effective=`/Users/jaaroncabsaban/Documents/GitHub/mcp-server-camera-tracker/captures/latest_radar_state.json` default=`/Users/jaaroncabsaban/Documents/GitHub/mcp-server-camera-tracker/captures/latest_radar_state.json`

## experimental_scheduler

- `scheduler.enabled`: effective=`False` default=`False` env=TRACKING_EXPERIMENTAL_SCHEDULER_ENABLED present=False
- `scheduler.max_concurrent_investigations`: effective=`1` default=`1` env=TRACKING_EXPERIMENTAL_MAX_CONCURRENT_INVESTIGATIONS present=False
- `scheduler.queue_capacity`: effective=`64` default=`64` env=TRACKING_EXPERIMENTAL_QUEUE_CAPACITY present=False
- `scheduler.queue_ttl_seconds`: effective=`8.0` default=`8.0` env=TRACKING_EXPERIMENTAL_QUEUE_TTL_SECONDS present=False
