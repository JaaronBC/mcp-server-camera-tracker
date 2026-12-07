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
    assert depth_model_probe._format_model_depth_display(None) == "depth unavailable"
    assert depth_model_probe._format_model_depth_display(float("nan")) == "depth unavailable"


def test_format_model_depth_display_native_unverified_units() -> None:
    rendered = depth_model_probe._format_model_depth_display(1.234567)
    assert rendered.startswith("1.23457")
    assert "native_unverified_units" in rendered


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


def test_serialize_detection_samples_includes_coordinate_and_unavailable_depth() -> None:
    sample = depth_model_probe.DetectionSample(
        index=0,
        xyxy=(1.0, 2.0, 5.0, 6.0),
        confidence=0.9,
        class_id=0,
        area=16.0,
        bottom_y=6.0,
        model_depth_value=None,
        depth_display="depth unavailable",
        depth_unit="native_unverified_units",
    )

    payload = depth_model_probe._serialize_detection_samples([sample])
    assert len(payload) == 1
    assert payload[0]["coordinate_frame"] == "pixel_bbox_xyxy"
    assert payload[0]["model_depth_value"] is None
    assert payload[0]["depth_display"] == "depth unavailable"
    assert payload[0]["depth_unit"] == "native_unverified_units"
