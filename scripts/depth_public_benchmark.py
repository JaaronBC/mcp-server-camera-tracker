from __future__ import annotations

import argparse
import json
import math
import time
from dataclasses import dataclass
from datetime import datetime
from datetime import timezone
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import torch
import yaml
from ultralytics import YOLO, settings
from ultralytics.data.utils import load_depth
from ultralytics.utils.metrics import DepthMetrics

from camera_tracker.perception.model_depth_runtime import extract_depth_map_array, infer_depth_output_device


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_MODEL = PROJECT_ROOT / "models" / "depth" / "yolo26n-depth.pt"
DEFAULT_OUTPUT_ROOT = PROJECT_ROOT / "data" / "captures" / "experiments"


@dataclass(frozen=True)
class DatasetSpec:
    name: str
    yaml_path: Path
    expected_download_size: str


def _ultralytics_root() -> Path:
    import ultralytics

    return Path(ultralytics.__file__).resolve().parent


def _dataset_specs() -> dict[str, DatasetSpec]:
    root = _ultralytics_root() / "cfg" / "datasets"
    return {
        "depth8": DatasetSpec(
            name="depth8",
            yaml_path=root / "depth8.yaml",
            expected_download_size="1.3 MB",
        ),
        "nyu_depth_v2": DatasetSpec(
            name="nyu_depth_v2",
            yaml_path=root / "nyu-depth.yaml",
            expected_download_size="~1.5 GB",
        ),
    }


def _resolve_requested_device(requested: str) -> tuple[str, str | None]:
    value = str(requested).strip().lower() or "auto"
    mps_available = bool(getattr(torch.backends, "mps", None)) and torch.backends.mps.is_available()

    if value == "auto":
        if mps_available:
            return "mps", None
        if torch.cuda.is_available():
            return "cuda", None
        return "cpu", None

    if value == "mps":
        if mps_available:
            return "mps", None
        return "cpu", "mps_unavailable"

    if value.startswith("cuda"):
        if torch.cuda.is_available():
            return value, None
        return "cpu", "cuda_unavailable"

    return "cpu", None


def _depth_path_from_image(image_path: Path) -> Path:
    parts = list(image_path.parts)
    for index in range(len(parts) - 1, -1, -1):
        if parts[index] == "images":
            parts[index] = "depth"
            break
    png = Path(*parts).with_suffix(".png")
    if png.exists():
        return png
    npy = png.with_suffix(".npy")
    return npy


def _collect_dataset_paths(dataset_yaml: Path) -> tuple[dict[str, Any], Path, Path]:
    with dataset_yaml.open("r", encoding="utf-8") as handle:
        raw = yaml.safe_load(handle)

    datasets_dir = Path(str(settings["datasets_dir"]))
    root = datasets_dir / str(raw["path"])
    val_images = root / str(raw["val"])
    return raw, root, val_images


def _scan_depth_coverage(
    *,
    dataset_yaml: Path,
    min_depth: float,
    max_depth: float,
) -> dict[str, Any]:
    data_yaml, dataset_root, val_images = _collect_dataset_paths(dataset_yaml)
    depth_scale = float(data_yaml.get("depth_scale", 1000))

    images = sorted([path for path in val_images.rglob("*") if path.suffix.lower() in {".jpg", ".jpeg", ".png"}])
    total = len(images)

    missing_depth = 0
    corrupt_depth = 0
    skipped_low_valid = 0
    eligible = 0
    valid_pixels_total = 0
    failed_samples: list[dict[str, Any]] = []

    for image_path in images:
        depth_path = _depth_path_from_image(image_path)
        if not depth_path.exists():
            missing_depth += 1
            failed_samples.append({"image": str(image_path), "reason": "missing_depth", "depth": str(depth_path)})
            continue

        try:
            depth = load_depth(depth_path, scale=depth_scale)
        except Exception as exc:
            corrupt_depth += 1
            failed_samples.append(
                {
                    "image": str(image_path),
                    "depth": str(depth_path),
                    "reason": "corrupt_depth",
                    "error": str(exc),
                }
            )
            continue

        mask = (depth > min_depth) & (depth < max_depth)
        valid_pixels = int(mask.sum())
        valid_pixels_total += valid_pixels

        if valid_pixels < 10:
            skipped_low_valid += 1
            failed_samples.append(
                {
                    "image": str(image_path),
                    "depth": str(depth_path),
                    "reason": "valid_pixels_below_threshold",
                    "valid_pixels": valid_pixels,
                }
            )
            continue

        eligible += 1

    return {
        "dataset_yaml": str(dataset_yaml),
        "dataset_root": str(dataset_root),
        "val_images_dir": str(val_images),
        "depth_scale": depth_scale,
        "images_total": total,
        "images_missing_depth": missing_depth,
        "images_corrupt_depth": corrupt_depth,
        "images_skipped_low_valid_pixels": skipped_low_valid,
        "images_eligible_by_official_mask": eligible,
        "valid_pixels_total": valid_pixels_total,
        "valid_mask_rule": f"gt_depth > {min_depth} and gt_depth < {max_depth}; skip image if valid pixels < 10",
        "failed_or_skipped_samples": failed_samples,
    }


def _evaluate_unaligned_with_official_metrics(
    *,
    model: YOLO,
    dataset_yaml: Path,
    device: str,
    min_depth: float,
    max_depth: float,
) -> dict[str, Any]:
    data_yaml, _dataset_root, val_images = _collect_dataset_paths(dataset_yaml)
    depth_scale = float(data_yaml.get("depth_scale", 1000))
    metrics = DepthMetrics(min_depth=min_depth, max_depth=max_depth, align="none")
    metrics.clear_stats()

    actual_device: str | None = None
    attempted = 0
    failures: list[dict[str, Any]] = []

    image_paths = sorted([path for path in val_images.rglob("*") if path.suffix.lower() in {".jpg", ".jpeg", ".png"}])

    for image_path in image_paths:
        depth_path = _depth_path_from_image(image_path)
        if not depth_path.exists():
            continue

        gt_depth = load_depth(depth_path, scale=depth_scale)
        gt_tensor = torch.from_numpy(gt_depth).unsqueeze(0).unsqueeze(0).float()

        try:
            result = model.predict(source=str(image_path), device=device, verbose=False)[0]
            depth_obj = getattr(result, "depth", None)
            if depth_obj is None:
                failures.append({"image": str(image_path), "reason": "missing_depth_output"})
                continue

            inferred_device = infer_depth_output_device(depth_obj)
            if actual_device is None and inferred_device is not None:
                actual_device = inferred_device

            pred_depth = extract_depth_map_array(depth_obj)
            pred_resized = cv2.resize(
                pred_depth,
                (gt_depth.shape[1], gt_depth.shape[0]),
                interpolation=cv2.INTER_LINEAR,
            )
            pred_tensor = torch.from_numpy(pred_resized).unsqueeze(0).unsqueeze(0).float()
            metrics.update_stats(pred_tensor, gt_tensor)
            attempted += 1
        except Exception as exc:
            failures.append({"image": str(image_path), "reason": "inference_error", "error": str(exc)})

    metrics.process()
    result_dict = dict(metrics.results_dict)

    def _finite(value: Any) -> Any:
        if isinstance(value, (int, float)):
            return float(value) if math.isfinite(float(value)) else None
        return value

    return {
        "status": "ok" if attempted > 0 else "no_predictions",
        "attempted_images": attempted,
        "successful_images": int(metrics._count),
        "failed_images": len(failures),
        "actual_device_observed": actual_device,
        "metrics": {key: _finite(value) for key, value in result_dict.items()},
        "failures": failures,
        "notes": "Computed with official Ultralytics DepthMetrics align='none' (native-scale scoring).",
    }


def _run_official_val_with_fallback(
    *,
    model: YOLO,
    data_yaml: Path,
    requested_device: str,
    resolved_device: str,
) -> tuple[dict[str, Any], str, str | None]:
    fallback_reason: str | None = None
    last_error: str | None = None
    active_device = resolved_device

    try:
        result = model.val(
            data=str(data_yaml),
            split="val",
            device=resolved_device,
            augment=False,
            workers=0,
            verbose=False,
            plots=False,
            save=False,
        )
    except Exception as exc:
        last_error = str(exc)
        if resolved_device == "cpu":
            raise
        active_device = "cpu"
        fallback_reason = f"{resolved_device}_validation_failed"
        result = model.val(
            data=str(data_yaml),
            split="val",
            device="cpu",
            augment=False,
            workers=0,
            verbose=False,
            plots=False,
            save=False,
        )

    metrics = dict(getattr(result, "results_dict", {}) or {})
    speed = dict(getattr(result, "speed", {}) or {})
    save_dir = str(getattr(result, "save_dir", ""))

    if requested_device != "cpu" and active_device == "cpu" and fallback_reason is None:
        fallback_reason = f"{requested_device}_not_used"

    payload = {
        "metrics": metrics,
        "speed_ms": speed,
        "save_dir": save_dir,
        "last_error_before_fallback": last_error,
    }
    return payload, active_device, fallback_reason


def _published_reference_stub() -> dict[str, Any]:
    return {
        "source": "https://docs.ultralytics.com/tasks/depth/",
        "status": "requires_manual_table_confirmation",
        "notes": (
            "Populate exact published benchmark rows from official Ultralytics depth task documentation "
            "for strictly protocol-matched comparison."
        ),
    }


def _build_published_comparison(report: dict[str, Any]) -> dict[str, Any]:
    nyu_stage = report.get("stages", {}).get("nyu_depth_v2", {})
    measured = nyu_stage.get("official_validation", {}).get("metrics", {})

    measured_delta1 = measured.get("metrics/delta1")
    measured_abs_rel = measured.get("metrics/abs_rel")
    measured_rmse = measured.get("metrics/rmse")

    published_single_scale = {
        "delta1": 0.783,
        "conditions": "single-scale, no TTA, median alignment, nyu-depth.yaml @ imgsz=768",
    }
    published_tta = {
        "delta1": 0.882,
        "abs_rel": 0.109,
        "rmse": 0.414,
        "conditions": "NYU Eigen test split (654), multi-scale + horizontal-flip TTA, log-least-squares alignment",
    }

    def _delta(a: Any, b: Any) -> float | None:
        if not isinstance(a, (int, float)) or not isinstance(b, (int, float)):
            return None
        if not math.isfinite(float(a)) or not math.isfinite(float(b)):
            return None
        return float(a) - float(b)

    return {
        "source": "https://docs.ultralytics.com/tasks/depth/",
        "official_published": {
            "nyu_single_scale": published_single_scale,
            "nyu_tta": published_tta,
        },
        "measured_this_run": {
            "delta1": measured_delta1,
            "abs_rel": measured_abs_rel,
            "rmse": measured_rmse,
            "conditions": "official Ultralytics val() with augment=False and default median alignment",
        },
        "direct_comparison": {
            "single_scale_delta1_diff": _delta(measured_delta1, published_single_scale["delta1"]),
            "tta_delta1_diff": _delta(measured_delta1, published_tta["delta1"]),
            "tta_abs_rel_diff": _delta(measured_abs_rel, published_tta["abs_rel"]),
            "tta_rmse_diff": _delta(measured_rmse, published_tta["rmse"]),
        },
        "comparability_notes": [
            "Single-scale delta1 is directly comparable to the documented single-scale no-TTA protocol.",
            "TTA-table values are not directly comparable to this run because this run uses augment=False and does not apply the published multi-scale + flip + log-least-squares protocol.",
        ],
    }


def _build_summary(report: dict[str, Any]) -> str:
    lines: list[str] = []
    lines.append("# YOLO26n-depth Public Benchmark Summary")
    lines.append("")
    lines.append("Physical depth accuracy status: **UNVERIFIED** outside benchmark datasets and protocols.")
    lines.append("")

    hw = report["hardware"]
    lines.append("## Hardware / Runtime")
    lines.append(f"- Requested device: `{hw['requested_device']}`")
    lines.append(f"- Resolved device: `{hw['resolved_device']}`")
    lines.append(f"- Torch: `{hw['torch_version']}`")
    lines.append(f"- Ultralytics: `{hw['ultralytics_version']}`")
    lines.append("")

    for stage_name in ("depth8", "nyu_depth_v2"):
        if stage_name not in report.get("stages", {}):
            continue
        stage = report["stages"][stage_name]
        lines.append(f"## {stage_name}")
        lines.append(f"- Official validation status: `{stage['official_validation']['status']}`")
        lines.append(
            f"- Actual validation device: `{stage['official_validation'].get('actual_validation_device')}` "
            f"(cpu fallback: `{stage['official_validation'].get('cpu_fallback_applied')}`)"
        )
        lines.append(
            "- Coverage: "
            f"eligible={stage['coverage']['images_eligible_by_official_mask']}/total={stage['coverage']['images_total']}, "
            f"valid_pixels_total={stage['coverage']['valid_pixels_total']}"
        )
        metrics = stage["official_validation"].get("metrics", {})
        if metrics:
            lines.append(
                "- Official metrics: "
                f"delta1={metrics.get('metrics/delta1')}, "
                f"delta2={metrics.get('metrics/delta2')}, "
                f"delta3={metrics.get('metrics/delta3')}, "
                f"abs_rel={metrics.get('metrics/abs_rel')}, "
                f"rmse={metrics.get('metrics/rmse')}, "
                f"silog={metrics.get('metrics/silog')}"
            )
        lines.append(
            "- Unaligned supplementary metrics (official formulas): "
            f"{stage['unaligned_native_metrics'].get('metrics', {})}"
        )
        lines.append("")

    lines.append("## Notes")
    lines.append("- MAE and Log RMSE are not emitted by current official Ultralytics `DepthMetrics`; reported as unavailable.")
    lines.append("- Indoor benchmark results do not establish accuracy for airborne objects or this project’s deployment camera environment.")
    lines.append("")
    return "\n".join(lines)


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Public depth benchmark runner for yolo26n-depth")
    parser.add_argument("--model", type=Path, default=DEFAULT_MODEL)
    parser.add_argument("--device", type=str, default="mps", choices=["auto", "mps", "cpu", "cuda"])
    parser.add_argument("--output-root", type=Path, default=DEFAULT_OUTPUT_ROOT)
    parser.add_argument("--skip-nyu", action="store_true", help="Run only Depth8 stage")
    parser.add_argument("--max-depth", type=float, default=100.0)
    return parser.parse_args()


def main() -> None:
    args = _parse_args()
    model_path = args.model.expanduser().resolve()
    if not model_path.exists():
        raise FileNotFoundError(f"Model checkpoint not found: {model_path}")

    specs = _dataset_specs()
    requested_device = str(args.device).strip().lower() or "mps"
    resolved_device, resolve_fallback_reason = _resolve_requested_device(requested_device)

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    output_dir = (args.output_root / f"depth_public_benchmark_{timestamp}").resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    disk = torch.tensor([0])  # placeholder to keep mypy happy in environments with strict checks
    del disk

    import ultralytics
    import shutil

    datasets_dir = Path(str(settings["datasets_dir"]))
    datasets_dir.mkdir(parents=True, exist_ok=True)
    disk_total, disk_used, disk_free = shutil.disk_usage(datasets_dir)

    report: dict[str, Any] = {
        "meta": {
            "created_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "output_dir": str(output_dir),
            "model_checkpoint": str(model_path),
            "physical_accuracy_status": "UNVERIFIED",
            "execution_commands": {
                "this_run": " ".join([str(Path(__file__)), "--model", str(model_path), "--device", requested_device]),
                "depth8_only": f"python scripts/depth_public_benchmark.py --model {model_path} --device {requested_device} --skip-nyu",
                "full": f"python scripts/depth_public_benchmark.py --model {model_path} --device {requested_device}",
            },
        },
        "hardware": {
            "requested_device": requested_device,
            "resolved_device": resolved_device,
            "resolve_fallback_reason": resolve_fallback_reason,
            "torch_version": torch.__version__,
            "ultralytics_version": ultralytics.__version__,
            "mps_available": bool(getattr(torch.backends, "mps", None)) and torch.backends.mps.is_available(),
            "mps_built": bool(getattr(torch.backends, "mps", None)) and torch.backends.mps.is_built(),
            "cuda_available": torch.cuda.is_available(),
        },
        "datasets": {
            "datasets_dir": str(datasets_dir),
            "disk_usage_bytes": {
                "total": int(disk_total),
                "used": int(disk_used),
                "free": int(disk_free),
            },
            "depth8": {
                "yaml": str(specs["depth8"].yaml_path),
                "expected_download_size": specs["depth8"].expected_download_size,
            },
            "nyu_depth_v2": {
                "yaml": str(specs["nyu_depth_v2"].yaml_path),
                "expected_download_size": specs["nyu_depth_v2"].expected_download_size,
            },
        },
        "official_methodology": {
            "depth_units": "meters (uint16 PNG / depth_scale, with 0 invalid)",
            "pairing": "image path remapped by replacing '/images/' with '/depth/' and extension to .png/.npy",
            "valid_mask": f"gt_depth > 0.001 and gt_depth < {args.max_depth}",
            "min_valid_pixels_per_image": 10,
            "default_alignment": "median (per-image scale alignment)",
            "tta": "disabled (augment=False)",
        },
        "stages": {},
        "comparison_to_published": _published_reference_stub(),
        "limitations": [
            "MAE and Log RMSE are not provided by official Ultralytics DepthMetrics in this installed version.",
            "Unaligned metrics are supplementary and computed with official metric formulas using align='none'.",
            "Indoor public benchmark results do not establish airborne-object accuracy or in-environment deployment accuracy.",
        ],
    }

    started_all = time.perf_counter()
    model = YOLO(str(model_path))

    for key in ("depth8", "nyu_depth_v2"):
        if key == "nyu_depth_v2" and args.skip_nyu:
            continue

        spec = specs[key]
        stage_started = time.perf_counter()

        official_status = "ok"
        official_payload: dict[str, Any]
        actual_validation_device = resolved_device
        cpu_fallback_reason: str | None = None

        try:
            official_payload, actual_validation_device, cpu_fallback_reason = _run_official_val_with_fallback(
                model=model,
                data_yaml=spec.yaml_path,
                requested_device=requested_device,
                resolved_device=resolved_device,
            )
        except Exception as exc:
            official_status = "error"
            official_payload = {"error": str(exc), "metrics": {}, "speed_ms": {}, "save_dir": ""}

        coverage = _scan_depth_coverage(dataset_yaml=spec.yaml_path, min_depth=0.001, max_depth=args.max_depth)

        unaligned_payload = _evaluate_unaligned_with_official_metrics(
            model=model,
            dataset_yaml=spec.yaml_path,
            device=actual_validation_device,
            min_depth=0.001,
            max_depth=args.max_depth,
        )

        official_metrics = official_payload.get("metrics", {})
        finite_metrics = {
            metric_name: (isinstance(metric_value, (int, float)) and math.isfinite(float(metric_value)))
            for metric_name, metric_value in official_metrics.items()
        }

        report["stages"][key] = {
            "dataset": {
                "name": key,
                "yaml": str(spec.yaml_path),
                "expected_download_size": spec.expected_download_size,
            },
            "coverage": coverage,
            "official_validation": {
                "status": official_status,
                "requested_device": requested_device,
                "resolved_device": resolved_device,
                "actual_validation_device": actual_validation_device,
                "cpu_fallback_applied": bool(cpu_fallback_reason),
                "cpu_fallback_reason": cpu_fallback_reason,
                "metrics": official_metrics,
                "finite_metrics": finite_metrics,
                "speed_ms": official_payload.get("speed_ms", {}),
                "save_dir": official_payload.get("save_dir", ""),
                "last_error_before_fallback": official_payload.get("last_error_before_fallback"),
                "evaluation_duration_seconds": float(time.perf_counter() - stage_started),
            },
            "unaligned_native_metrics": unaligned_payload,
            "metrics_supported_by_official_ultralytics": {
                "abs_rel": "metrics/abs_rel",
                "rmse": "metrics/rmse",
                "delta1": "metrics/delta1",
                "delta2": "metrics/delta2",
                "delta3": "metrics/delta3",
                "mae": None,
                "log_rmse": None,
                "valid_prediction_coverage": "reported separately via dataset coverage and eligibility scan",
            },
        }

    report["comparison_to_published"] = _build_published_comparison(report)

    report["meta"]["total_duration_seconds"] = float(time.perf_counter() - started_all)

    report_path = output_dir / "depth_public_benchmark_results.json"
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")

    summary = _build_summary(report)
    summary_path = output_dir / "depth_public_benchmark_summary.md"
    summary_path.write_text(summary + "\n", encoding="utf-8")

    print(
        json.dumps(
            {
                "output_dir": str(output_dir),
                "results_json": str(report_path),
                "summary_md": str(summary_path),
                "depth8_status": report["stages"].get("depth8", {}).get("official_validation", {}).get("status"),
                "nyu_status": report["stages"].get("nyu_depth_v2", {}).get("official_validation", {}).get("status"),
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
