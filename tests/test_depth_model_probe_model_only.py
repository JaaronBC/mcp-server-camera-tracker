from __future__ import annotations

from dataclasses import dataclass
import numpy as np

from scripts import depth_model_probe


@dataclass
class _FakeRuntime:
    submit_reason: str | None = None
    pop_reason: str | None = None

    def maybe_submit_frame(self, **_kwargs):
        if self.submit_reason is None:
            return {"submitted": True, "reason": None}
        return {"submitted": False, "reason": self.submit_reason}

    def pop_measurement_for_frame(self, **_kwargs):
        return None, {"available": False, "reason": self.pop_reason}


def test_format_model_depth_display_unavailable() -> None:
    expected = "ModelDepth(model_native_unvalidated): Unavailable"
    assert depth_model_probe._format_model_depth_display(None) == expected
    assert depth_model_probe._format_model_depth_display(float("nan")) == expected


def test_format_model_depth_display_native_unverified_units() -> None:
    rendered = depth_model_probe._format_model_depth_display(1.234567)
    assert rendered.startswith("ModelDepth(model_native_unvalidated): 1.23457")
    assert "native_unverified_units" in rendered


def test_model_depth_contract_marks_stale_measurement_unavailable() -> None:
    contract = depth_model_probe._build_model_depth_measurement_contract(
        value=2.3,
        provenance="yolo26n-depth",
        freshness_seconds=3.0,
        quality_flags=[],
        max_freshness_seconds=1.0,
        display_max_depth=8.0,
    )
    assert contract["available"] is False
    assert contract["value"] is None
    assert contract["reason"] == "model_depth_stale"


def test_model_depth_contract_preserves_raw_value_independent_of_display_scaling() -> None:
    contract = depth_model_probe._build_model_depth_measurement_contract(
        value=9.0,
        provenance="yolo26n-depth",
        freshness_seconds=0.2,
        quality_flags=[],
        max_freshness_seconds=2.0,
        display_max_depth=4.0,
    )
    assert contract["available"] is True
    assert contract["value"] == 9.0
    assert contract["raw_value"] == 9.0
    assert contract["out_of_range"] is True


def test_median_depth_interior_returns_none_when_no_finite_values() -> None:
    depth_map = np.full((16, 16), np.nan, dtype=np.float32)
    value = depth_model_probe._median_depth_interior(depth_map, (1.0, 1.0, 10.0, 10.0))
    assert value is None


def test_collect_depth_measurement_surfaces_invalid_measurement_reason() -> None:
    runtime = _FakeRuntime(pop_reason="model_depth_invalid_finite_ratio")
    measurement, meta = depth_model_probe._collect_depth_measurement(
        runtime,
        frame_reference="frame-1",
        frame_timestamp=0.0,
        frame=np.zeros((8, 8, 3), dtype=np.uint8),
        timeout_seconds=0.05,
    )
    assert measurement is None
    assert meta.get("reason") == "model_depth_invalid_finite_ratio"


def test_serialize_detection_samples_includes_explicit_non_substitution_fields() -> None:
    measurement = depth_model_probe._build_model_depth_measurement_contract(
        value=None,
        provenance=None,
        freshness_seconds=None,
        quality_flags=[],
        max_freshness_seconds=2.0,
        display_max_depth=8.0,
        reason="sample_unavailable",
    )
    sample = depth_model_probe.DetectionSample(
        index=0,
        xyxy=(1.0, 2.0, 5.0, 6.0),
        confidence=0.9,
        class_id=0,
        label="ref-0",
        model_depth_value=None,
        model_depth_measurement=measurement,
    )

    payload = depth_model_probe._serialize_detection_samples([sample])
    assert len(payload) == 1
    assert payload[0]["coordinate_frame"] == "pixel_bbox_xyxy"
    assert payload[0]["model_measurement_source"] == "model_inference_only"
    assert payload[0]["model_depth_value"] is None
    assert "model_depth_measurement" in payload[0]
    assert payload[0]["model_depth_measurement"]["reason"] == "sample_unavailable"
    assert "area" not in payload[0]
    assert "bottom_y" not in payload[0]


def test_spatial_graph_entries_include_unavailable_and_synthetic_fixture_samples() -> None:
    measurement = depth_model_probe._build_model_depth_measurement_contract(
        value=2.2,
        provenance="yolo26n-depth",
        freshness_seconds=0.1,
        quality_flags=[],
        max_freshness_seconds=2.0,
        display_max_depth=8.0,
    )
    sample = depth_model_probe.DetectionSample(
        index=0,
        xyxy=(1.0, 2.0, 5.0, 6.0),
        confidence=0.9,
        class_id=0,
        label="ref-0",
        model_depth_value=2.2,
        model_depth_measurement=measurement,
    )

    entries = depth_model_probe._build_spatial_graph_entries(
        [sample],
        synthetic_fixtures=[{"label": "fixture-a"}],
        display_max_depth=4.0,
        max_freshness_seconds=2.0,
    )
    assert len(entries) == 2
    assert entries[0]["measurement"]["available"] is True
    assert entries[1]["kind"] == "synthetic"
    assert entries[1]["measurement"]["available"] is False
