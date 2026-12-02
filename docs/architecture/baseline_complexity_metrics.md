# Baseline Complexity Metrics

Date: 2026-12-01

## Production Code Metrics

Source: `docs/architecture/_audit_module_scan.json`, `docs/architecture/_generated_prod_module_lines.tsv`

- Production modules scanned: 84
- Production LOC: 34,101
- Modules >=500 LOC: 20
- Modules >=1000 LOC: 8
- Largest module: `agents/dashboard/tracking_loop.py` (4,133 LOC)

Top 10 largest modules:

1. `agents/dashboard/tracking_loop.py` (4,133)
2. `agents/tracking/agent_tracking.py` (3,108)
3. `agents/orchestration/tools/ops.py` (1,824)
4. `agents/orchestration/runtime/verification_queue.py` (1,697)
5. `agents/orchestration/runtime/tracking_decision_ipc.py` (1,619)
6. `agents/observation/agent_observation.py` (1,480)
7. `agents/orchestration/runtime/identity_reassociation_intents.py` (1,124)
8. `agents/contracts.py` (1,030)
9. `main.py` (992)
10. `agents/coordinator.py` (941)

## MCP and Tool-Surface Metrics

- `@mcp.tool()` registrations: 46
- Server registration model: import side-effects from `server.py`

## Configuration Metrics

Source: `docs/architecture/_generated_prod_env_var_to_module.tsv`

- Env-var references in production code: 96
- Unique env vars: 86
- Multi-owner vars requiring canonicalization: present

## Observability Storage Metrics

- `captures/` approximate size: 234 MB
- `captures/` files: 14,063
- JSON files: 13,307
- JSONL files: 192

## Test Inventory Baseline

Source: `docs/architecture/_generated_test_files.txt`

- Test files (`tests/test_*.py`): 73
- Separation recommendation:
  - Contract and unit tests as default gates
  - Live/provider/benchmark flows explicit opt-in only
