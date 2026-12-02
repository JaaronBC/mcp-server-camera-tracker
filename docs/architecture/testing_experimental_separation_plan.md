# Testing and Experimental Separation Plan

Date: 2026-12-01

## Inventory Baseline

- Current discovered test files: 73 (`docs/architecture/_generated_test_files.txt`).
- Current suite includes unit-like tests and integration/live-oriented tests in the same top-level directory.

## Target Separation

1. Default deterministic gates
   - Contract/schema tests
   - Pure logic and validation tests
   - File IO and artifact invariants with local fixtures

2. Explicit opt-in integration gates
   - Process lifecycle integration tests
   - Multi-component orchestration tests

3. Explicit opt-in experimental/live gates
   - Real provider connectivity tests
   - Webcam/live tracking tests
   - Scheduler/load benchmark tests

## Required Marking/Execution Policy

- Live/provider/benchmark tests must be excluded from default CI.
- Every opt-in test must assert prerequisites clearly (credentials, hardware, runtime mode).
- Experimental outputs must write under isolated test artifact directories.

## Acceptance Criteria

- Default test target runs without webcam/provider credentials.
- Experimental tests are discoverable but skipped unless explicitly enabled.
- Contract snapshots protect MCP compatibility through migration stages.
