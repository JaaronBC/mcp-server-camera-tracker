# Repository Architecture Audit — Finalized Restructuring Implementation Plan

Date: 2026-12-01  
Repository: `mcp-server-camera-tracker`  
Mode: Planning-only (no production code changes)

## 1) Objective and Scope

This document finalizes the restructuring implementation plan for reducing complexity, removing unnecessary implementations, improving readability, and establishing professional repository organization while preserving existing behavior, independent agent responsibilities, autonomous tool capabilities, and runtime defaults.

This is not a new repository audit. Existing evidence and baselines remain authoritative.

## 2) Retained Evidence Baseline (Unchanged)

The following baseline artifacts remain in force and are not re-audited here:

- `docs/architecture/_audit_module_scan.json`
- `docs/architecture/_generated_prod_module_lines.tsv`
- `docs/architecture/_generated_prod_env_var_to_module.tsv`
- `docs/architecture/_generated_test_files.txt`
- `docs/architecture/baseline_complexity_metrics.md`

Key measurements retained:

- 84 production modules, 34,101 LOC.
- 46 `@mcp.tool()` registrations.
- 96 env-var references (86 unique names).
- `captures/` footprint and artifact counts as previously captured.

## 3) Corrected Module Disposition Criteria

Line count is an investigation-priority signal, not a disposition decision.

Dispositions used for implementation planning:

- `KEEP`: cohesive module with active runtime role and acceptable complexity.
- `SIMPLIFY`: necessary module with excessive logic complexity, branching, or repetitive construction.
- `CONSOLIDATE`: duplicated or parallel implementations should be merged into one canonical path.
- `RELOCATE`: module behavior remains necessary but package location should change for clearer architecture ownership.
- `REMOVE`: verified dead code or obsolete behavior with no active consumers and no required compatibility obligations.
- `ARCHIVE`: retain for historical reference/testing artifacts but remove from active production path.
- `INVESTIGATE`: insufficient consumer/behavior evidence; defer disposition until stage-specific verification.

Disposition decisions must evaluate:

- responsibility and cohesion,
- actual runtime consumers,
- dependency relationships,
- duplication,
- unnecessary abstraction/callback indirection,
- implementation complexity,
- whether functionality remains necessary.

Additional removal opportunities are required during each stage; no additional exhaustive pre-audit is required.

## 4) Corrected Target Repository Structure

Production package root remains `src/camera_tracker/`.

```text
src/camera_tracker/
  config/                 # typed settings, defaults, feature gates
  app/                    # entrypoint composition and lifecycle wiring
  perception/             # detection/tracking model runtime and transforms
  agents/
    tracking/
    observation/
    reasoning/
    orchestration/
  runtime/                # process/runtime control and scheduling orchestration
  mcp/                    # MCP server/registration/interfaces
  communication/          # IPC/transports and process coordination
  contracts/              # shared domain contracts and validation
  evidence/               # evidence resolution, protection, packaging, storage
  providers/              # provider clients, budgeting, retry/policy helpers
  skills/                 # shared skill-loading and prompt contract helpers
  observability/          # operational logs/events/metrics/state snapshots
  dashboard/              # visualization and operator interaction only
```

Outside production package:

- `tests/` deterministic and integration tests.
- `experiments/` and `captures/` for research/diagnostics/generated artifacts.
- `docs/` architecture/operations/specification.
- `scripts/` utility scripts.
- `third_party/` vendored external dependencies.
- model assets in dedicated top-level model locations (`YoloModels/`, top-level model files) until explicitly repackaged.

Avoid unnecessary empty packages or abstraction-only wrappers.

## 5) Simplification Priorities (Implementation-Focused)

Each implementation stage must actively seek simplification beyond file splitting:

- remove verified dead code,
- remove unnecessary wrappers and callback hops,
- consolidate duplicated implementations,
- simplify conditional branching and state ownership,
- reduce repetitive result/payload assembly,
- remove obsolete compatibility interfaces after verified consumer checks,
- consolidate shared infrastructure (config, provider, skill-loading, telemetry).

No arbitrary line-count targets are imposed.

## 6) Logging and Diagnostics Simplification Directive

Logging/diagnostics is a dedicated stage and must classify outputs by purpose:

- operational logs,
- debug logs,
- runtime state snapshots,
- research diagnostics,
- security/accountability audit records,
- provider budget records.

Priority order:

1. reduce unnecessary data generation and redundancy,
2. remove inefficient read/scan patterns and duplicate diagnostic paths,
3. only then apply retention/rotation refinements.

Historical experiment artifacts and required accountability records must be preserved.

## 7) Security Scope for This Restructuring Phase

Comprehensive security remediation is out of scope for this behavior-preserving restructuring phase.

During restructuring:

- preserve existing safeguards,
- do not expand network exposure,
- do not introduce new vulnerabilities,
- keep restrictions on unsafe evidence access and unauthorized external image transmission,
- treat immediate containment gaps as blockers,
- track broader adversarial/privacy findings in a separate remediation backlog.

Rollback strategies must not restore known vulnerable behavior.

## 8) Stage Framework and Governance

The authoritative staged roadmap is defined in `docs/architecture/migration_plan_matrix.md` and follows Stages 0-9 as requested, with per-stage objective, affected files, simplification opportunities, dependencies, expected outcomes, regression tests, acceptance criteria, rollback strategy, and risks/unresolved decisions.

## 9) Stop Point

Planning finalization is complete. No production code, defaults, provider behavior, live webcam flow, benchmarks, or historical artifacts were changed.
