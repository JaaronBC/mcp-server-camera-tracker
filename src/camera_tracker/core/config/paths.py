from __future__ import annotations

import os
from pathlib import Path


def resolve_project_root(start: Path | None = None) -> Path:
    origin = start if isinstance(start, Path) else Path(__file__)
    resolved_origin = origin.resolve()
    search_root = resolved_origin.parent if resolved_origin.is_file() else resolved_origin

    for candidate in (search_root, *search_root.parents):
        if (
            (candidate / "main.py").is_file()
            and (candidate / "server.py").is_file()
            and (candidate / "src" / "camera_tracker").is_dir()
        ):
            return candidate

    return Path(__file__).resolve().parents[4]


def _resolve_optional_path_from_env(name: str) -> Path | None:
    raw = os.getenv(name, "").strip()
    if not raw:
        return None
    return Path(raw).expanduser().resolve()


def resolve_data_root(start: Path | None = None) -> Path:
    configured = _resolve_optional_path_from_env("CAMERA_TRACKER_DATA_ROOT")
    if configured is not None:
        return configured
    return resolve_project_root(start) / "data"


def resolve_captures_dir(start: Path | None = None) -> Path:
    configured = _resolve_optional_path_from_env("CAMERA_TRACKER_CAPTURES_DIR")
    if configured is not None:
        return configured
    default_dir = resolve_data_root(start) / "captures"
    legacy_dir = resolve_project_root(start) / "captures"
    if default_dir.exists() or not legacy_dir.exists():
        return default_dir
    return legacy_dir


def resolve_logs_dir(start: Path | None = None) -> Path:
    configured = _resolve_optional_path_from_env("CAMERA_TRACKER_LOGS_DIR")
    if configured is not None:
        return configured
    default_dir = resolve_data_root(start) / "logs"
    legacy_dir = resolve_project_root(start) / "logs"
    if default_dir.exists() or not legacy_dir.exists():
        return default_dir
    return legacy_dir


def resolve_state_dir(start: Path | None = None) -> Path:
    configured = _resolve_optional_path_from_env("CAMERA_TRACKER_STATE_DIR")
    if configured is not None:
        return configured
    default_dir = resolve_data_root(start) / "state"
    legacy_dir = resolve_project_root(start) / "state"
    if default_dir.exists() or not legacy_dir.exists():
        return default_dir
    return legacy_dir


def resolve_samples_dir(start: Path | None = None) -> Path:
    configured = _resolve_optional_path_from_env("CAMERA_TRACKER_SAMPLES_DIR")
    if configured is not None:
        return configured
    return resolve_data_root(start) / "samples"


def resolve_models_root(start: Path | None = None) -> Path:
    configured = _resolve_optional_path_from_env("CAMERA_TRACKER_MODELS_DIR")
    if configured is not None:
        return configured
    return resolve_project_root(start) / "models"


def resolve_detection_models_dir(start: Path | None = None) -> Path:
    configured = _resolve_optional_path_from_env("CAMERA_TRACKER_DETECTION_MODELS_DIR")
    if configured is not None:
        return configured
    return resolve_models_root(start) / "detection"


def resolve_depth_models_dir(start: Path | None = None) -> Path:
    configured = _resolve_optional_path_from_env("CAMERA_TRACKER_DEPTH_MODELS_DIR")
    if configured is not None:
        return configured
    return resolve_models_root(start) / "depth"
