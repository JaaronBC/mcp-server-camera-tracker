from __future__ import annotations

import logging
from collections import OrderedDict
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass
from math import ceil, floor, isfinite
from threading import Lock
from typing import Any, Callable, Iterable, Literal, Protocol, TypedDict

import open_clip
import torch
from PIL import Image, ImageOps

from agents.drone_specifications import get_drone_specs

LOGGER = logging.getLogger(__name__)
_CROP_PADDING_FRACTION = 0.15

IdentificationLevel = Literal["exact_model", "model_family", "unknown"]


class DroneClassificationResult(TypedDict):
    manufacturer: str | None
    model_id: str | None
    identification_level: IdentificationLevel
    confidence: float


class DroneIdentificationResult(DroneClassificationResult):
    track_id: str


@dataclass(frozen=True)
class _DroneCandidate:
    display_name: str
    manufacturer: str | None
    model_id: str | None
    identification_level: IdentificationLevel
    prompt: str


_DRONE_CANDIDATES = (
    _DroneCandidate(
        "DJI Mini 4 Pro",
        "DJI",
        "dji_mini_4_pro",
        "exact_model",
        "a photograph of a DJI Mini 4 Pro drone",
    ),
    _DroneCandidate(
        "DJI Air 3",
        "DJI",
        "dji_air_3",
        "exact_model",
        "a photograph of a DJI Air 3 drone",
    ),
    _DroneCandidate(
        "DJI Mavic 3",
        "DJI",
        "dji_mavic_3",
        "exact_model",
        "a photograph of a DJI Mavic 3 drone",
    ),
    _DroneCandidate(
        "DJI Phantom 3 professional",
        "DJI",
        "dji_phantom_3_pro",
        "model_family",
        "a photograph of a DJI Phantom 3 professional drone",
    ),
    _DroneCandidate(
        "DJI Phantom 4",
        "DJI",
        "dji_phantom_4",
        "model_family",
        "a photograph of a DJI Phantom 4 drone",
    ),
    _DroneCandidate(
        "DJI FPV",
        "DJI",
        "dji_fpv",
        "exact_model",
        "a photograph of a DJI FPV drone",
    ),
    _DroneCandidate(
        "Autel EVO",
        "Autel",
        "autel_evo",
        "model_family",
        "a photograph of an Autel EVO drone",
    ),
    _DroneCandidate(
        "Parrot Anafi",
        "Parrot",
        "parrot_anafi",
        "model_family",
        "a photograph of a Parrot Anafi drone",
    ),
    _DroneCandidate(
        "Unknown quadcopter",
        None,
        None,
        "unknown",
        "a photograph of an unidentified quadcopter drone",
    ),
)
_DISPLAY_NAME_BY_MODEL_ID = {
    candidate.model_id: candidate.display_name
    for candidate in _DRONE_CANDIDATES
    if candidate.model_id is not None
}
_UNKNOWN_DRONE_LABEL = "Unknown quadcopter"


def _format_drone_label(
    display_name: str,
    model_id: str | None,
    identification_level: IdentificationLevel,
) -> str:
    specs = get_drone_specs(model_id) if model_id is not None else None
    if specs is None:
        return display_name

    length_label = f"L {specs['length_mm']:g} mm"
    if not specs["flying_configuration"]:
        length_label += " folded"
    if identification_level == "model_family":
        length_label += "; base-model dimensions"
    return f"{display_name} ({length_label})"


class DroneIdentificationModel(Protocol):
    def identify(self, image_crop: Any) -> DroneClassificationResult: ...


class DroneIdentifier:
    def __init__(self) -> None:
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.model, _, self.preprocess = open_clip.create_model_and_transforms(
            "ViT-B-32",
            pretrained="laion2b_s34b_b79k",
        )
        self.model = self.model.to(self.device)
        self.model.eval()
        self.drone_candidates = _DRONE_CANDIDATES

        tokenizer = open_clip.get_tokenizer("ViT-B-32")
        text_tokens = tokenizer(
            [candidate.prompt for candidate in self.drone_candidates]
        ).to(self.device)
        with torch.inference_mode():
            self.text_features = self.model.encode_text(text_tokens)
            self.text_features /= self.text_features.norm(dim=-1, keepdim=True)

    def identify(self, image_crop: Any) -> DroneClassificationResult:
        if image_crop is None or getattr(image_crop, "ndim", 0) != 3:
            raise ValueError("Drone identification requires a color image crop.")
        if image_crop.shape[0] == 0 or image_crop.shape[1] == 0 or image_crop.shape[2] < 3:
            raise ValueError("Drone identification received an empty image crop.")

        image = Image.fromarray(image_crop[:, :, :3][:, :, ::-1].copy())
        image = ImageOps.pad(image, (224, 224), color=(114, 114, 114))
        image_tensor = self.preprocess(image).unsqueeze(0).to(self.device)

        with torch.inference_mode():
            image_features = self.model.encode_image(image_tensor)
            image_features /= image_features.norm(dim=-1, keepdim=True)
            logits = self.model.logit_scale.exp() * image_features @ self.text_features.T
            scores = logits.softmax(dim=-1)[0]

        best_index = int(scores.argmax().item())
        candidate = self.drone_candidates[best_index]
        return {
            "manufacturer": candidate.manufacturer,
            "model_id": candidate.model_id,
            "identification_level": candidate.identification_level,
            "confidence": float(scores[best_index].item()),
        }


def _crop_detection(frame: Any, bbox: Any) -> Any | None:
    if bbox is None or not hasattr(frame, "shape") or len(frame.shape) < 2:
        return None

    frame_height, frame_width = frame.shape[:2]
    try:
        x1_value = float(bbox.x1)
        y1_value = float(bbox.y1)
        x2_value = float(bbox.x2)
        y2_value = float(bbox.y2)
    except (AttributeError, TypeError, ValueError):
        return None

    if not all(isfinite(value) for value in (x1_value, y1_value, x2_value, y2_value)):
        return None

    x1 = max(0, min(frame_width, floor(x1_value)))
    y1 = max(0, min(frame_height, floor(y1_value)))
    x2 = max(0, min(frame_width, ceil(x2_value)))
    y2 = max(0, min(frame_height, ceil(y2_value)))
    if x2 <= x1 or y2 <= y1:
        return None

    padding_x = max(1, ceil((x2 - x1) * _CROP_PADDING_FRACTION))
    padding_y = max(1, ceil((y2 - y1) * _CROP_PADDING_FRACTION))
    x1 = max(0, x1 - padding_x)
    y1 = max(0, y1 - padding_y)
    x2 = min(frame_width, x2 + padding_x)
    y2 = min(frame_height, y2 + padding_y)
    return frame[y1:y2, x1:x2].copy()


class AsyncDroneIdentificationRuntime:
    def __init__(
        self,
        *,
        identifier_factory: Callable[[], DroneIdentificationModel] = DroneIdentifier,
        max_pending_tasks: int = 8,
        max_cached_tracks: int = 1024,
    ) -> None:
        self._identifier_factory = identifier_factory
        self._identifier: DroneIdentificationModel | None = None
        self._executor = ThreadPoolExecutor(
            max_workers=1,
            thread_name_prefix="drone-identification",
        )
        self._max_pending_tasks = max(1, int(max_pending_tasks))
        self._max_cached_tracks = max(1, int(max_cached_tracks))
        self._pending: dict[str, Future[DroneIdentificationResult]] = {}
        self._attempted_track_ids: OrderedDict[str, None] = OrderedDict()
        self._drone_results_by_track: OrderedDict[str, DroneIdentificationResult] = OrderedDict()
        self._lock = Lock()
        self._closed = False

    def submit_new_tracks(self, frame: Any, detections: Iterable[Any]) -> None:
        self._collect_completed()
        for detection in detections:
            track_id = getattr(detection, "yolo_track_id", None)
            if not isinstance(track_id, str) or not track_id.strip():
                continue
            track_id = track_id.strip()

            with self._lock:
                if (
                    self._closed
                    or track_id in self._attempted_track_ids
                    or len(self._pending) >= self._max_pending_tasks
                ):
                    continue

            crop = _crop_detection(frame, getattr(detection, "pixel_bbox", None))
            if crop is None:
                continue

            with self._lock:
                if (
                    self._closed
                    or track_id in self._attempted_track_ids
                    or len(self._pending) >= self._max_pending_tasks
                ):
                    continue
                self._attempted_track_ids[track_id] = None
                self._pending[track_id] = self._executor.submit(
                    self._identify_crop,
                    track_id,
                    crop,
                )
                self._prune_cache_locked()

    def results_snapshot(self) -> dict[str, DroneIdentificationResult]:
        self._collect_completed()
        with self._lock:
            return {
                track_id: {
                    "track_id": result["track_id"],
                    "manufacturer": result["manufacturer"],
                    "model_id": result["model_id"],
                    "identification_level": result["identification_level"],
                    "confidence": result["confidence"],
                }
                for track_id, result in self._drone_results_by_track.items()
            }

    def labels_snapshot(self) -> dict[str, str]:
        labels: dict[str, str] = {}
        for track_id, result in self.results_snapshot().items():
            model_id = result["model_id"]
            display_name = (
                _DISPLAY_NAME_BY_MODEL_ID.get(model_id, _UNKNOWN_DRONE_LABEL)
                if model_id is not None
                else _UNKNOWN_DRONE_LABEL
            )
            labels[track_id] = _format_drone_label(
                display_name,
                model_id,
                result["identification_level"],
            )
        return labels

    def shutdown(self) -> None:
        with self._lock:
            if self._closed:
                return
            self._closed = True
        self._executor.shutdown(wait=False, cancel_futures=True)

    def _identify_crop(self, track_id: str, crop: Any) -> DroneIdentificationResult:
        if self._identifier is None:
            self._identifier = self._identifier_factory()
        return {
            "track_id": track_id,
            **self._identifier.identify(crop),
        }

    def _collect_completed(self) -> None:
        with self._lock:
            for track_id, future in list(self._pending.items()):
                if not future.done():
                    continue
                self._pending.pop(track_id, None)
                try:
                    results = future.result()
                except Exception:
                    LOGGER.exception("Drone identification failed for track %s", track_id)
                    continue

                if not self._is_valid_result(results, track_id):
                    LOGGER.error(
                        "Drone identification returned an invalid result for track %s",
                        track_id,
                    )
                    continue

                self._drone_results_by_track[track_id] = results
                self._drone_results_by_track.move_to_end(track_id)
            self._prune_cache_locked()

    @staticmethod
    def _is_valid_result(result: Any, track_id: str) -> bool:
        if not isinstance(result, dict) or result.get("track_id") != track_id:
            return False
        manufacturer = result.get("manufacturer")
        model_id = result.get("model_id")
        identification_level = result.get("identification_level")
        confidence = result.get("confidence")
        if manufacturer is not None and not isinstance(manufacturer, str):
            return False
        if model_id is not None and not isinstance(model_id, str):
            return False
        if identification_level not in {"exact_model", "model_family", "unknown"}:
            return False
        if not isinstance(confidence, (int, float)):
            return False
        if not isfinite(confidence) or not 0.0 <= confidence <= 1.0:
            return False
        if identification_level == "unknown":
            return manufacturer is None and model_id is None
        return bool(manufacturer and model_id)

    def _prune_cache_locked(self) -> None:
        while len(self._attempted_track_ids) > self._max_cached_tracks:
            oldest_track_id = next(
                (
                    track_id
                    for track_id in self._attempted_track_ids
                    if track_id not in self._pending
                ),
                None,
            )
            if oldest_track_id is None:
                return
            self._attempted_track_ids.pop(oldest_track_id, None)
            self._drone_results_by_track.pop(oldest_track_id, None)
