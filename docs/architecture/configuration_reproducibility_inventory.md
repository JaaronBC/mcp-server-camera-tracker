# Configuration and Reproducibility Inventory

Date: 2026-12-01  
Source map: `docs/architecture/_generated_prod_env_var_to_module.tsv`

## Inventory Summary

- Production env-var references: 96.
- Unique env vars: 86.
- Multi-owner vars indicate precedence ambiguity.

Examples of multi-owner variables:

- `OPENAI_BASE_URL` (`agents/llm_call.py`, `agents/tracking/agent_tracking.py`)
- `OPENROUTER_API_KEY` (`agents/llm_call.py`, `agents/tracking/agent_tracking.py`)
- `PHASE16E_RUN_ID` (`main.py`, `agents/dashboard/tracking_loop.py`, orchestration runtime/tools)
- `PHASE2D_TRACKING_DECISION_IPC_ENABLED` (`main.py`, `agents/dashboard/config.py`)
- `TRACKING_IDENTITY_EVIDENCE_ENABLED` (`agents/tracking/agent_tracking.py`, `agents/observation/agent_observation.py`)

## F-15 Reproducibility Gaps (Adversarial Alignment)

- Canonical dependency resolution workflow is not clearly enforced in one place.
- Model/inference provenance and deterministic run metadata are not centralized as a required artifact.
- Duplicate or parallel model asset paths increase provenance ambiguity.

## F-16 Documentation Consistency Gaps

- Architecture and phase semantics differ between `README.md`, `phase2SKILL.md`, and historical architecture docs.
- New contributors cannot rely on one canonical source for active runtime boundaries and phase gates.

## Proposed Canonical Ownership Model

Under `src/camera_tracker/app/settings.py`:

- Single typed settings schema.
- Explicit defaults + validation + source precedence.
- Structured settings groups:
  - runtime/lifecycle
  - provider and privacy policy
  - evidence and retention
  - orchestration IPC controls
  - diagnostics and experimental features

## Reproducibility Artifacts Required Per Run

- Runtime config snapshot (sanitized): resolved model paths, key feature flags, provider endpoint class.
- Dependency snapshot: Python version + critical package versions.
- Model provenance: file path + hash + metadata card reference.
- Run metadata: `run_id`, mode (`live`/`simulated`), and policy profile.

## Acceptance Gates

- Every env var used in production code appears in canonical settings schema.
- Every run emits a reproducibility manifest artifact.
- Canonical architecture/phase docs are declared and stale docs are marked historical.
