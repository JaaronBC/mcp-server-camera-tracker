from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any


DEMO_MODEL_DEPTH_MEASUREMENT_SOURCE = "model_inference"
DEMO_MODEL_DEPTH_UNITS = "model_native_unvalidated_units"


@dataclass(frozen=True, slots=True)
class DemonstrationModelDepthMeasurement:
    available: bool
    value: float | None
    source: str
    units: str
    provenance: str | None
    freshness_seconds: float | None
    quality_flags: list[str]
    reason: str | None

    def to_dict(self) -> dict[str, Any]:
        return {
            "available": self.available,
            "value": self.value,
            "source": self.source,
            "units": self.units,
            "provenance": self.provenance,
            "freshness_seconds": self.freshness_seconds,
            "quality_flags": list(self.quality_flags),
            "reason": self.reason,
        }


def build_demonstration_model_depth_measurement(
    model_depth: dict[str, Any] | None,
    *,
    max_freshness_seconds: float | None = None,
) -> DemonstrationModelDepthMeasurement:
    if not isinstance(model_depth, dict):
        return DemonstrationModelDepthMeasurement(
            available=False,
            value=None,
            source=DEMO_MODEL_DEPTH_MEASUREMENT_SOURCE,
            units=DEMO_MODEL_DEPTH_UNITS,
            provenance=None,
            freshness_seconds=None,
            quality_flags=[],
            reason="measurement_missing",
        )

    quality_flags = [
        str(flag)
        for flag in model_depth.get("quality_flags", [])
        if isinstance(flag, str) and flag.strip()
    ]
    quality_failed = any(
        flag in {"model_depth_low_finite_ratio", "model_depth_low_positive_ratio"}
        for flag in quality_flags
    )

    raw_value = model_depth.get("value")
    value = float(raw_value) if isinstance(raw_value, (int, float)) and math.isfinite(float(raw_value)) else None
    if quality_failed:
        value = None

    provenance = model_depth.get("provenance")
    freshness = model_depth.get("freshness_seconds")
    freshness_seconds = float(freshness) if isinstance(freshness, (int, float)) and math.isfinite(float(freshness)) else None
    stale = (
        isinstance(max_freshness_seconds, (int, float))
        and float(max_freshness_seconds) > 0.0
        and isinstance(freshness_seconds, float)
        and freshness_seconds > float(max_freshness_seconds)
    )

    if stale:
        value = None
        quality_flags = [*quality_flags, "model_depth_stale"]

    if value is None:
        if stale:
            reason = "model_depth_stale"
        else:
            reason = "quality_gate_failed" if quality_failed else "sample_unavailable"
        return DemonstrationModelDepthMeasurement(
            available=False,
            value=None,
            source=DEMO_MODEL_DEPTH_MEASUREMENT_SOURCE,
            units=DEMO_MODEL_DEPTH_UNITS,
            provenance=(str(provenance) if isinstance(provenance, str) and provenance.strip() else None),
            freshness_seconds=freshness_seconds,
            quality_flags=quality_flags,
            reason=reason,
        )

    return DemonstrationModelDepthMeasurement(
        available=True,
        value=value,
        source=DEMO_MODEL_DEPTH_MEASUREMENT_SOURCE,
        units=DEMO_MODEL_DEPTH_UNITS,
        provenance=(str(provenance) if isinstance(provenance, str) and provenance.strip() else None),
        freshness_seconds=freshness_seconds,
        quality_flags=quality_flags,
        reason=None,
    )


def deserialize_demonstration_model_depth_measurement(
    payload: dict[str, Any],
) -> DemonstrationModelDepthMeasurement:
    if not isinstance(payload, dict):
        raise ValueError("measurement_payload_invalid")

    units = payload.get("units")
    if units != DEMO_MODEL_DEPTH_UNITS:
        raise ValueError("measurement_units_incompatible")

    source = payload.get("source")
    if source != DEMO_MODEL_DEPTH_MEASUREMENT_SOURCE:
        raise ValueError("measurement_source_incompatible")

    available = bool(payload.get("available", False))
    raw_value = payload.get("value")
    value = float(raw_value) if isinstance(raw_value, (int, float)) and math.isfinite(float(raw_value)) else None

    if available and value is None:
        raise ValueError("measurement_available_without_value")

    freshness = payload.get("freshness_seconds")
    freshness_seconds = float(freshness) if isinstance(freshness, (int, float)) and math.isfinite(float(freshness)) else None
    quality_flags = [
        str(flag)
        for flag in payload.get("quality_flags", [])
        if isinstance(flag, str) and flag.strip()
    ]

    provenance = payload.get("provenance")
    reason = payload.get("reason")

    return DemonstrationModelDepthMeasurement(
        available=available,
        value=value,
        source=DEMO_MODEL_DEPTH_MEASUREMENT_SOURCE,
        units=DEMO_MODEL_DEPTH_UNITS,
        provenance=(str(provenance) if isinstance(provenance, str) and provenance.strip() else None),
        freshness_seconds=freshness_seconds,
        quality_flags=quality_flags,
        reason=(str(reason) if isinstance(reason, str) and reason.strip() else None),
    )