"""Test package for camera tracker."""
import os

# Keep test runs out of the real execution trace (captures/execution_trace.jsonl);
# tests that check tracing turn it back on with their own temporary file.
os.environ.setdefault("EXECUTION_TRACE_ENABLED", "0")
