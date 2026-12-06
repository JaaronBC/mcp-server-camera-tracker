---
name: code-simplification
description: Simplify, consolidate, organize, and remove unnecessary production code while preserving application behavior, external contracts, agent responsibilities, and runtime safeguards. Use when refactoring oversized modules, reducing duplication, improving readability, simplifying internal interfaces, or removing obsolete implementations.
---

# Code Simplification and Architectural Consolidation

## 1. Purpose

Improve the maintainability, readability, and organization of the application through meaningful implementation simplification.

The objective is not merely to reduce the size of individual files. The objective is to reduce unnecessary complexity throughout the affected subsystem and the overall production codebase.

Prioritize:

- Code removal.
- Duplicate implementation consolidation.
- Clear subsystem ownership.
- Readable application workflows.
- Simpler internal interfaces.
- Reduced coupling.
- Explicit state and resource ownership.
- Consistent implementation patterns.

## 2. Refactoring priority

Apply the following order of preference when simplifying code:

1. Remove verified unnecessary code.
2. Simplify existing implementations.
3. Consolidate duplicate implementations.
4. Reuse existing appropriate modules.
5. Improve internal data representations.
6. Extract cohesive responsibilities.
7. Introduce new abstractions only when justified.

Do not begin by creating additional helper functions, classes, or modules without first determining whether the underlying complexity can be removed.

## 3. Inspect before modifying

Before modifying a subsystem:

- Read the target implementation.
- Identify its responsibilities.
- Inspect its callers and consumers.
- Inspect related implementations.
- Identify duplicated functionality.
- Identify unnecessary internal compatibility.
- Identify existing modules that should own the functionality.
- Identify externally observable contracts.
- Identify relevant behavioral regression tests.

Account for dynamic imports, MCP registrations, subprocesses, callbacks, feature flags, configuration variables, and experimental implementations.

Do not perform a new repository-wide architecture audit for every refactoring task.

Use existing architecture documentation and migration inventories when available.

## 4. Remove unnecessary code

Actively identify and remove:

- Verified unused functions.
- Verified unused classes.
- Unused imports.
- Unused variables.
- Unnecessary parameters.
- Redundant assignments.
- Duplicate implementations.
- Obsolete internal compatibility branches.
- Unnecessary forwarding functions.
- Redundant conditional branches.
- Repeated dictionary construction.
- Repeated state extraction.
- Redundant configuration resolution.
- Duplicate exception handling.
- Unnecessary intermediate representations.
- Comments that merely restate the implementation.

Verify that code has no required static or dynamic consumers before removing it.

A disabled feature is not necessarily unused code.

Do not remove active functionality merely to reduce code size.

## 5. Prefer actual simplification over helper extraction

Do not treat helper extraction alone as meaningful simplification.

For example, avoid preserving duplicated conditional operations:

```python
if should_apply:
    result = apply_update(data)
    metrics = summarize(result)
else:
    metrics = summarize(result)
```

Prefer:

```python
if should_apply:
    result = apply_update(data)

metrics = summarize(result)
```

Do not create a helper function when the original operation can simply be eliminated or expressed more clearly.

A helper function should have a meaningful responsibility, improve reuse, or clarify a genuinely complex operation.

Avoid chains of trivial forwarding functions.

## 6. Consolidate implementations

When multiple implementations perform equivalent operations:

- Determine the appropriate canonical owner.
- Preserve necessary behavioral differences.
- Consolidate shared logic.
- Update all consumers.
- Remove superseded implementations.
- Remove obsolete compatibility wrappers where safe.

Do not maintain parallel implementations solely to avoid updating internal callers.

Do not create a new shared implementation while leaving equivalent existing implementations active.

## 7. Simplify internal interfaces

Internal interfaces may be changed when doing so improves maintainability.

Prefer:

- Explicit parameters.
- Cohesive input objects.
- Consistent return types.
- Clear function responsibilities.
- Appropriate typed internal representations.

Avoid:

- Excessively long parameter lists.
- Repeated extraction of fields from the same object.
- Inconsistent tuple lengths.
- Multiple return formats for equivalent operations.
- Unnecessary optional parameters.
- Compatibility branches for obsolete internal callers.

When introducing a canonical internal interface, migrate its consumers and remove the obsolete interface where safe.

Do not introduce permanent compatibility layers solely to support outdated test mocks.

Preserve genuine external compatibility requirements.

## 8. Simplify internal state

Use appropriate typed representations when internal state has a stable structure and lifecycle.

For example, repeated dictionary access:

```python
if not isinstance(investigation, dict):
    continue

if bool(investigation.get("terminal", False)):
    continue
```

May be replaced by:

```python
if investigation.terminal:
    continue
```

Only make this change when internal state construction and ownership guarantee the expected type.

Validate untrusted data at its entry boundary.

Preserve external JSON and MCP representations through appropriate serialization.

Do not maintain parallel dictionary and typed representations of the same authoritative internal state.

Avoid introducing unnecessary classes for simple data.

## 9. Establish clear subsystem ownership

Every substantial responsibility should have one appropriate owner.

The repository architecture separates:

- Application initialization and execution.
- Tracking Agent.
- Observation Agent.
- Reasoning Agent.
- Deterministic orchestration.
- Perception.
- Shared runtime infrastructure.
- Provider execution.
- Evidence management.
- Communication.
- Observability.
- Configuration.
- MCP transport and tools.
- Dashboard presentation.

Reuse existing subsystem implementations before creating additional modules.

Do not place unrelated application execution logic inside dashboard modules merely because the dashboard displays its results.

Do not create a new directory or module for every helper function.

## 10. Keep primary workflows readable

Primary implementation files should clearly communicate their purpose.

The tracking loop should primarily express the sequence of operations in the live tracking pipeline.

Application entry points should primarily express:

1. Configuration.
2. Initialization.
3. Execution.
4. Shutdown.

Main agent implementations should primarily express:

1. Evidence preparation.
2. Agent-specific prompt construction.
3. Model execution.
4. Response validation.
5. Decision processing.
6. Result production.

Detailed subsystem implementations should reside with their appropriate owners.

Do not replace an oversized implementation with a thin forwarding file that delegates to another equally oversized, multi-responsibility implementation.

## 11. Preserve agent responsibilities

The application contains three independent LLM-backed agent roles and deterministic orchestration.

### Tracking Agent

Responsible for tracking-related decisions, identity continuity, association proposals, and requests for additional tracking evidence.

### Observation Agent

Responsible for motion analysis, behavior analysis, trajectory prediction, and observation-based assistance with tracking investigations.

### Reasoning Agent

Responsible for assessment and decision-support reasoning.

Do not transfer tracking identity management or occlusion recovery into the Reasoning Agent.

### Orchestration

Responsible for coordinating agents, scheduling operations, managing execution flow, and enforcing deterministic runtime controls.

Preserve independent agent prompts, validation rules, and autonomous tool-selection capabilities.

Consolidate shared infrastructure without merging the independent agents into one generic agent.

## 12. Simplify shared infrastructure

Inspect related implementations for duplication involving:

- Provider client creation.
- Provider execution.
- Timeout handling.
- Retry handling.
- Provider budgets.
- Token accounting.
- Skill loading.
- Prompt assembly infrastructure.
- Configuration resolution.
- Response parsing.
- Diagnostics.
- Logging.
- Evidence serialization.
- Request and result correlation.

Reuse canonical shared infrastructure.

Preserve necessary agent-specific behavior.

Avoid generic abstractions that introduce more complexity than they remove.

## 13. Simplify lifecycle and resource management

Every runtime resource should have a clear owner.

Consolidate:

- Initialization.
- Partial initialization failure handling.
- State transitions.
- Cancellation.
- Shutdown.
- Cleanup.
- Resource release.

Avoid scattered manual reset operations where cohesive resource ownership can provide equivalent behavior.

Preserve:

- Thread safety.
- Event-loop ownership.
- Locking semantics.
- Worker lifecycle management.
- Queue limits.
- Concurrency limits.
- Idempotency.
- Timeout semantics.
- Stale-result rejection.
- Evidence freshness requirements.

Do not remove safeguards merely because they contribute to implementation size.

## 14. Preserve externally observable behavior

Unless explicitly authorized, do not change:

- Application functionality.
- MCP tool names or schemas.
- External request and response formats.
- Model selection.
- Configuration defaults.
- Feature flags.
- Provider budgets.
- Timeout and retry behavior.
- Evidence requirements.
- Dashboard behavior.
- Runtime artifact formats.
- Agent responsibilities.
- Experimental functionality.

Internal implementation details may change.

If a behavioral defect is discovered, identify it separately from the refactoring.

Do not silently introduce unrelated behavioral changes.

## 15. Avoid overengineering

Do not introduce:

- Unnecessary inheritance hierarchies.
- Generic base classes without demonstrated reuse.
- Excessive dependency injection.
- Additional compatibility layers.
- Unnecessary factories.
- Trivial service classes.
- Excessive configuration wrappers.
- Parallel implementations.
- Speculative extension points.
- New abstractions for hypothetical future requirements.

Prefer straightforward Python implementations.

A new abstraction must eliminate meaningful duplication, improve ownership, or simplify an important interface.

## 16. Update tests appropriately

Tests should verify behavior rather than unnecessarily enforce historical implementation details.

When changing internal interfaces:

- Update internal imports.
- Update mock and patch targets.
- Update fixtures to use canonical representations.
- Preserve behavioral assertions.
- Preserve regression coverage.
- Add focused tests where existing coverage is insufficient.

Do not weaken assertions to make refactored code pass.

Do not recreate removed production behavior inside test-only compatibility shims.

Do not suppress unexplained test failures.

## 17. Offline validation

Perform guarded offline validation during refactoring.

Prevent:

- External LLM provider requests.
- Unauthorized network access.
- Webcam activation.
- Unintended model downloads.
- Changes to historical provider budget ledgers.
- Destructive modifications to historical artifacts.

Use mocks, deterministic fixtures, and local test infrastructure.

Run targeted regression tests after coherent subsystem changes.

Run the complete classified safe offline regression suite before declaring the overall refactoring phase complete.

Distinguish pre-existing failures from newly introduced regressions.

## 18. Measure meaningful simplification

Record before-and-after measurements for the affected subsystem.

Include:

- Total production LOC.
- Combined LOC across affected modules.
- Target module LOC.
- Production module count.
- Largest remaining functions.
- Removed functions and classes.
- Removed compatibility branches.
- Duplicate implementations eliminated.
- Simplified internal interfaces.
- Newly introduced abstractions.

Include newly created and relocated files in all relevant totals.

Distinguish:

- Code removal.
- Code consolidation.
- Code relocation.
- Helper extraction.
- Behavioral changes.

A smaller target file does not establish overall simplification if equivalent complexity has merely been relocated.

Do not impose arbitrary line-count targets.

A justified increase in code size may be acceptable when it substantially improves correctness, ownership, or maintainability.

## 19. Refactoring completion gate

Before declaring a subsystem simplified, verify:

- The primary workflow is understandable.
- Responsibilities have clear owners.
- Obvious duplicated operations have been consolidated.
- Obsolete internal compatibility has been removed where safe.
- Unnecessary code has been removed.
- New abstractions are justified.
- External contracts are preserved.
- Runtime safeguards remain intact.
- Relevant regression tests pass.
- Remaining complexity has an identifiable purpose.

Do not declare completion solely because:

- Individual functions became smaller.
- Additional helper functions were introduced.
- Code was moved to different files.
- The target file has fewer lines.
- A small subset of tests passed.

## 20. Execution discipline

Perform actual implementation changes.

Do not repeatedly produce plans, audits, or progress reports instead of modifying the application.

Complete coherent subsystem refactoring batches.

Continue autonomously within the authorized scope.

Stop only for:

- Significant unresolved regressions.
- Potential data loss.
- Genuine architectural ambiguity.
- Unverified external compatibility requirements.
- Inability to enforce offline safety.

Do not commit or push changes without explicit authorization.

At completion, provide a concise report of meaningful changes, actual code removal, validation results, remaining complexity, and unresolved blockers.

## Mandatory Post-Extraction Simplification

Moving code into another file is architectural relocation, not implementation simplification.

Whenever an implementation is extracted or relocated:

1. Inspect the complete relocated implementation.
2. Identify duplicated algorithms and validation logic.
3. Consolidate equivalent operations.
4. Remove redundant internal compatibility branches.
5. Simplify internal data representations and interfaces.
6. Remove verified unnecessary operations.
7. Reduce unnecessary dependencies on shared application state.
8. Inspect existing destination subsystem implementations for overlapping functionality.
9. Remove superseded implementations after migrating their consumers.
10. Validate the resulting subsystem.

Do not consider an extraction complete merely because the original file became smaller.

Do not transfer an oversized function unchanged into a new module and report it as simplified.

Every newly created destination module must be included in the refactoring review.

### Combined Complexity Accounting

For each refactoring batch, report:

- Original target module LOC.
- Updated target module LOC.
- LOC relocated into other modules.
- LOC introduced through new abstractions.
- LOC removed through actual consolidation or elimination.
- Combined before-and-after LOC across all affected modules.
- Remaining oversized functions.
- Remaining duplicated implementations.

Distinguish organizational improvements from implementation improvements.

A reduction in the original module's size must not be presented as an equivalent reduction in overall code complexity.

### Completion Requirement

Before moving to the next subsystem, inspect the destination modules created or modified during the current refactoring.

If they still contain obvious duplication, oversized multi-responsibility functions, unnecessary compatibility logic, or excessive shared-state coupling, continue simplifying them.

Preserve behavior, external validation, contracts, and runtime safeguards throughout this process.

## Code Reduction Mode

When performing a code reduction pass, prioritize reducing the total amount of production code and unnecessary implementation complexity.

### Restrictions

- Do not create new files unless explicitly justified.
- Do not relocate existing implementations.
- Do not extract single-use helper functions merely to shorten their callers.
- Do not introduce additional classes, wrappers, factories, or compatibility layers without demonstrated necessity.
- Do not introduce additional parameters or return formats unnecessarily.
- Do not replace straightforward inline operations with additional layers of indirection.
- Do not repeatedly validate data whose invariants have already been established.

### Required operations

- Remove verified unused code.
- Remove redundant validation.
- Remove unnecessary assignments and conversions.
- Consolidate duplicated algorithms.
- Consolidate equivalent conditional branches.
- Remove obsolete internal compatibility.
- Remove unnecessary forwarding functions.
- Simplify existing function signatures.
- Simplify existing control flow.
- Reuse existing utilities and validated data representations.

### Acceptance criteria

The combined production LOC across the affected subsystem should decrease during a code reduction pass.

If the implementation grows, identify the exact reason and justify why the additional code is necessary.

Do not report an increase in production LOC as successful code reduction merely because individual functions became shorter.

Do not sacrifice readability, functionality, validation, or runtime safeguards to achieve a lower line count.

If no further safe reduction is possible, report the remaining necessary complexity rather than introducing additional abstractions.

## Subsystem-Level Execution

The default unit of refactoring work is a complete subsystem, not an individual function.

When substantial refactoring is authorized:

- Consider replacing existing implementations rather than exclusively modifying them incrementally.
- Make coordinated changes across related modules.
- Migrate internal consumers rather than preserving unnecessary compatibility.
- Complete implementation, consolidation, removal, and validation before declaring a subsystem complete.
- Continue directly to the next subsystem without requesting routine approval.

Small changes are acceptable as intermediate implementation steps but are not sufficient completion milestones.

Prefer substantial, cohesive improvements over a long sequence of isolated adjustments.

Do not repeatedly stop to report minor progress while meaningful implementation work remains.
## Autonomous Task Continuation

When authorized to perform a repository-wide task, continue autonomously until the complete task is finished or a genuine blocker requires user involvement.

Successful patches, passing targeted tests, completed files, and completed subsystems are intermediate checkpoints, not reasons to terminate execution.

Do not request routine permission to continue work that has already been authorized.

After validating a change, immediately proceed to the next remaining task.

Progress reporting must not replace implementation or unnecessarily terminate execution.

If an execution limit is reached, record the remaining work and leave the repository in a validated state.