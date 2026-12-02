# Module Inventory and Disposition Plan

Date: 2026-12-01  
Source inventory: `docs/architecture/_generated_prod_module_lines.tsv`

## Disposition Rules (applied to every production module)

- `>= 1000 LOC`: `Priority-Split` (high-risk hotspot, staged decomposition required)
- `600-999 LOC`: `Split-On-Touch` (decompose when related behavior changes)
- `250-599 LOC`: `Extract-Pure-Logic` (separate pure functions/contracts from orchestration glue)
- `60-249 LOC`: `Keep-Scoped` (retain, tighten ownership, avoid cross-layer drift)
- `< 60 LOC`: `Keep-Thin` (retain as leaf or facade unless compatibility-only)
- Compatibility-only shims with no internal consumers: `Deprecate-Then-Remove`

## Explicit Overrides

- `agents/orchestration/metrics.py`: `Deprecate-Then-Remove` (compatibility re-export)
- `agents/reasoning/reasoning_assessment_runtime.py`: `Deprecate-Then-Remove` (compatibility re-export)
- `agents/orchestration/ops_orchestration.py`: `Deprecate-Then-Remove` (compatibility re-export)
- `server.py`: `Keep-Thin` (entrypoint side-effect registration; preserve until canonical registry is in place)

## Full Production Inventory (Complete)

Each line is `LOC<TAB>MODULE` from `docs/architecture/_generated_prod_module_lines.tsv`; disposition is determined by the rules above.

```text
4133	agents/dashboard/tracking_loop.py
3108	agents/tracking/agent_tracking.py
1824	agents/orchestration/tools/ops.py
1697	agents/orchestration/runtime/verification_queue.py
1619	agents/orchestration/runtime/tracking_decision_ipc.py
1480	agents/observation/agent_observation.py
1124	agents/orchestration/runtime/identity_reassociation_intents.py
1030	agents/contracts.py
992	main.py
941	agents/coordinator.py
904	agents/tracking/evidence_store.py
761	agents/tracking/identity_registry.py
702	agents/dashboard/identity_reassociation_consumer.py
668	agents/dashboard/rendering.py
637	agents/orchestration/agent_orchestration.py
609	agents/orchestration/runtime/identity_snapshot_service.py
567	agents/observation/tools/track_evidence_history.py
559	agents/reasoning/tools/_shared.py
536	agents/orchestration/tools/control.py
523	agents/tracking/model_depth_runtime.py
493	agents/orchestration/runtime/verification_feedback.py
492	agents/tracking/estimate_proposals.py
489	agents/orchestration/tools/metrics.py
433	agents/provider_call_budget.py
415	agents/orchestration/formatting.py
405	agents/tracking/evidence_protection.py
377	agents/tracking/runtime_support.py
360	agents/reasoning/agent_reasoning.py
359	agents/orchestration/runtime/flow.py
357	agents/tracking/evidence_packaging.py
352	agents/tracking/frame_transformer.py
339	agents/orchestration/tools/health.py
303	agents/orchestration/runtime/callbacks.py
299	agents/observation/evidence_consumption.py
297	agents/orchestration/runtime/core.py
224	agents/tracking/observation_feedback.py
224	agents/observation/tools/evidence.py
221	agents/orchestration/tools/identity_snapshot.py
217	agents/dashboard/config.py
216	agents/llm_call.py
207	agents/orchestration/runtime/config.py
187	agents/tracking/state_publisher.py
180	agents/latency_instrumentation.py
178	agents/observation/evidence_preflight.py
171	agents/orchestration/runtime/app.py
156	agents/dashboard/radar_loop.py
154	agents/tracking/tracking_runtime.py
126	agents/observation/tools/capabilities.py
125	agents/dashboard/state.py
123	agents/orchestration/process.py
120	agents/orchestration/tools/calibration.py
113	agents/dashboard/identity_snapshot_bridge.py
107	agents/tracking/tools/visual_tracking.py
106	agents/tracking/visual_tracking_runtime.py
101	agents/observation/tools/track_evidence_history_contract.py
91	agents/dashboard/live_tracking_display.py
83	agents/tracking/status_runtime.py
75	agents/tracking/calibration.py
69	agents/tracking/geometry.py
55	agents/orchestration/tools/detect_objects.py
54	agents/tracking/tracking_types.py
49	agents/observation/observation_types.py
48	agents/tracking/tools/capabilities.py
19	agents/reasoning/tools/reasoning_assessment.py
16	agents/observation/tools/__init__.py
15	agents/orchestration/tools/live_tracking.py
13	agents/reasoning/tools/observation_summary.py
12	server.py
11	agents/reasoning/tools/evidence_request.py
10	agents/orchestration/tools/orchestration.py
8	agents/reasoning/tools/__init__.py
7	agents/reasoning/reasoning_assessment_runtime.py
7	agents/orchestration/metrics.py
4	agents/registry.py
4	agents/orchestration/__init__.py
3	agents/tracking/tools/__init__.py
3	agents/orchestration/tools/__init__.py
3	agents/orchestration/ops_orchestration.py
1	agents/orchestration/runtime/__init__.py
1	agents/dashboard/__init__.py
0	agents/tracking/__init__.py
0	agents/reasoning/__init__.py
0	agents/observation/__init__.py
0	agents/__init__.py
```

## Prioritized Split Queue (Execution Order)

1. `agents/dashboard/tracking_loop.py`
2. `agents/tracking/agent_tracking.py`
3. `agents/orchestration/tools/ops.py`
4. `agents/orchestration/runtime/verification_queue.py`
5. `agents/orchestration/runtime/tracking_decision_ipc.py`
6. `agents/observation/agent_observation.py`
7. `agents/contracts.py`
8. `main.py`
