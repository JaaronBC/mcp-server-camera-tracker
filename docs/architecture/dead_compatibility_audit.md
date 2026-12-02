# Dead Code and Compatibility Wrapper Audit

Date: 2026-12-01

## Scope

- Compatibility-export modules and pass-through indirection likely to obscure canonical ownership.
- Workspace-level consumer verification for likely legacy import paths.

## Compatibility Wrappers Identified

1. `agents/orchestration/metrics.py`
   - Content: `from .tools.metrics import *`
   - Type: pure compatibility re-export.

2. `agents/reasoning/reasoning_assessment_runtime.py`
   - Content: `from .tools._shared import *`
   - Type: pure compatibility re-export.

3. `agents/orchestration/ops_orchestration.py`
   - Content: `from camera_tracker.agents.orchestration.runtime.core import *`
   - Type: pure compatibility re-export.

## Consumer Verification (Current Workspace)

Search patterns used across `**/*.py`:

- `orchestration.metrics`
- `reasoning_assessment_runtime`
- `ops_orchestration`

Result: no matches for direct imports/usages in current workspace Python files.

## Disposition

- Mark wrappers as `Deprecated` in Stage 0 compatibility matrix.
- Keep wrappers through Stage 4 to preserve unknown external MCP/automation clients.
- Remove only after:
  - canonical import paths are documented,
  - snapshot tests cover tool registration and response contracts,
  - one release cycle passes without observed external dependency.

## Additional Indirection Risks

- `server.py` relies on import side-effects for tool registration.
- `main.py` + `agents/orchestration/runtime/*` include overlapping lifecycle responsibilities.
- `agents/orchestration/tools/control.py` contains multiple near-duplicate lifecycle wrappers.

These are not dead code, but they are simplification targets because they increase change-surface confusion.
