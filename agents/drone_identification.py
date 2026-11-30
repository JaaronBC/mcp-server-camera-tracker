from __future__ import annotations

import logging
from collections import OrderedDict
from concurrent.futures import Future, ThreadPoolExecutor
from math import ceil, floor, isfinite
from threading import Lock
from typing import Any, Callable, Iterable, Protocol

import open_clip
import torch
from PIL import Image, ImageOps

LOGGER = logging.getLogger(__name__)

_DRONE_LABELS = (
    "DJI Mini 4 Pro",
    "DJI Air 3",
    "DJI Mavic 3",
    "DJI Phantom 4",
    "DJI FPV",
    "Autel EVO",
    "Parrot Anafi",
    "Unknown quadcopter",
)

_DRONE_PROMPTS = (
    "a photograph of a DJI Mini 4 Pro drone",
    "a photograph of a DJI Air 3 drone",
    "a photograph of a DJI Mavic 3 drone",
    "a photograph of a DJI Phantom 4 drone",
    "a photograph of a DJI FPV drone",
    "a photograph of an Autel EVO drone",
    "a photograph of a Parrot Anafi drone",
    "a photograph of an unidentified quadcopter drone",
)


class DroneIdentificationModel(Protocol):
    def identify(self, image_crop: Any) -> list[dict[str, Any]]: ...


class DroneIdentifier:
    def __init__(self) -> None:
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.model, _, self.preprocess = open_clip.create_model_and_transforms(
            "ViT-B-32",
            pretrained="laion2b_s34b_b79k",
        )
        self.model = self.model.to(self.device)
        self.model.eval()
        self.drone_labels = _DRONE_LABELS

        tokenizer = open_clip.get_tokenizer("ViT-B-32")
        text_tokens = tokenizer(list(_DRONE_PROMPTS)).to(self.device)
        with torch.inference_mode():
            self.text_features = self.model.encode_text(text_tokens)
            self.text_features /= self.text_features.norm(dim=-1, keepdim=True)

    def identify(self, image_crop: Any) -> list[dict[str, Any]]:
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
            scores = (image_features @ self.text_features.T).softmax(dim=-1)[0]

        ranked_indices = scores.argsort(descending=True).tolist()
        return [
            {
                "drone_label": self.drone_labels[index],
                "model": self.drone_labels[index],
                "score": float(scores[index].item()),
            }
            for index in ranked_indices
        ]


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
        self._pending: dict[str, Future[list[dict[str, Any]]]] = {}
        self._attempted_track_ids: OrderedDict[str, None] = OrderedDict()
        self._drone_labels_by_track: OrderedDict[str, str] = OrderedDict()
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
                self._pending[track_id] = self._executor.submit(self._identify_crop, crop)
                self._prune_cache_locked()

    def labels_snapshot(self) -> dict[str, str]:
        self._collect_completed()
        with self._lock:
            return dict(self._drone_labels_by_track)

    def shutdown(self) -> None:
        with self._lock:
            if self._closed:
                return
            self._closed = True
        self._executor.shutdown(wait=False, cancel_futures=True)

    def _identify_crop(self, crop: Any) -> list[dict[str, Any]]:
        if self._identifier is None:
            self._identifier = self._identifier_factory()
        return self._identifier.identify(crop)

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

                if not isinstance(results, list) or not results or not isinstance(results[0], dict):
                    LOGGER.error("Drone identification returned an invalid result for track %s", track_id)
                    continue
                drone_label = results[0].get("drone_label", results[0].get("model"))
                if not isinstance(drone_label, str) or not drone_label.strip():
                    LOGGER.error("Drone identification returned no label for track %s", track_id)
                    continue

                self._drone_labels_by_track[track_id] = drone_label.strip()
                self._drone_labels_by_track.move_to_end(track_id)
            self._prune_cache_locked()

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
            self._drone_labels_by_track.pop(oldest_track_id, None)
