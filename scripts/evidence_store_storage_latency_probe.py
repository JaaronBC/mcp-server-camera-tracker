from __future__ import annotations

import argparse
import json
import tempfile
import time
from pathlib import Path
from typing import Any

import numpy as np

from camera_tracker.core.evidence.evidence_store import TrackingEvidenceResolver, TrackingEvidenceStore


def _percentile(values: list[float], percentile: float) -> float | None:
    if not values:
        return None
    sorted_values = sorted(values)
    ratio = max(0.0, min(1.0, percentile / 100.0))
    index = int(round((len(sorted_values) - 1) * ratio))
    return sorted_values[index]


def _summary(values: list[float]) -> dict[str, float | None]:
    if not values:
        return {"avg": None, "median": None, "p95": None, "p99": None, "max": None}
    return {
        "avg": sum(values) / len(values),
        "median": _percentile(values, 50.0),
        "p95": _percentile(values, 95.0),
        "p99": _percentile(values, 99.0),
        "max": max(values),
    }


def run_probe(
    *,
    samples: int,
    frame_size: int,
    terminal_timeout_seconds: float,
    phase_label: str,
) -> dict[str, Any]:
    with tempfile.TemporaryDirectory() as temp_dir:
        evidence_root = Path(temp_dir) / "tracking_evidence"
        store = TrackingEvidenceStore(
            evidence_root,
            max_age_seconds=60.0,
            max_frame_records=max(5000, samples * 2),
            max_detection_records=max(5000, samples * 2),
            max_envelope_records=max(5000, samples * 2),
        )
        resolver = TrackingEvidenceResolver(evidence_root)

        frame = np.zeros((frame_size, frame_size, 3), dtype=np.uint8)
        register_latencies_ms: list[float] = []
        terminal_latencies_ms: list[float] = []

        success = 0
        failure = 0
        timeout = 0

        try:
            for index in range(samples):
                start_register = time.perf_counter()
                record = store.register_frame(
                    frame=frame,
                    timestamp=7000.0 + (index * 0.001),
                    width=frame_size,
                    height=frame_size,
                )
                register_latencies_ms.append((time.perf_counter() - start_register) * 1000.0)

                start_terminal = time.perf_counter()
                terminal_status: str | None = None
                deadline = time.perf_counter() + terminal_timeout_seconds
                while time.perf_counter() < deadline:
                    resolved = resolver.resolve_reference(record.frame_reference)
                    if bool(resolved.get("valid")):
                        terminal_status = "ok"
                        break
                    status = str(resolved.get("status") or "")
                    if status in {"frame_unavailable", "missing_reference", "missing_frame_payload", "invalid_frame_metadata"}:
                        terminal_status = status
                        break
                    time.sleep(0.001)

                terminal_latencies_ms.append((time.perf_counter() - start_terminal) * 1000.0)

                if terminal_status == "ok":
                    success += 1
                elif terminal_status is None:
                    timeout += 1
                else:
                    failure += 1
        finally:
            store.shutdown()
            resolver.shutdown()

    return {
        "phase": phase_label,
        "samples": samples,
        "frame_size": frame_size,
        "terminal_timeout_seconds": terminal_timeout_seconds,
        "register_latency_ms": _summary(register_latencies_ms),
        "terminal_latency_ms": _summary(terminal_latencies_ms),
        "outcomes": {
            "success": success,
            "failure": failure,
            "timeout": timeout,
        },
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Synthetic tracking evidence store latency probe")
    parser.add_argument("--samples", type=int, default=240)
    parser.add_argument("--frame-size", type=int, default=64)
    parser.add_argument("--terminal-timeout-seconds", type=float, default=0.75)
    parser.add_argument("--phase-label", type=str, default="probe")
    parser.add_argument("--output-json", type=Path, default=None)
    args = parser.parse_args()

    report = run_probe(
        samples=max(1, int(args.samples)),
        frame_size=max(8, int(args.frame_size)),
        terminal_timeout_seconds=max(0.05, float(args.terminal_timeout_seconds)),
        phase_label=str(args.phase_label),
    )

    if isinstance(args.output_json, Path):
        output_path = args.output_json.expanduser().resolve()
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(json.dumps(report, indent=2), encoding="utf-8")

    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
