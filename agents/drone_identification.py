from __future__ import annotations

import json
import logging
from collections import OrderedDict
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass
from math import ceil, floor, isfinite
from pathlib import Path
from threading import Lock
from typing import Any, Callable, Iterable, Literal, Protocol, Sequence, TypedDict

import cv2
import numpy as np
import open_clip
import torch
from PIL import Image, ImageOps

from agents.drone_specifications import get_drone_specs

LOGGER = logging.getLogger(__name__)
_CROP_PADDING_FRACTION = 0.15

_CLIP_MODEL_NAME = "ViT-B-32"
_CLIP_PRETRAINED = "laion2b_s34b_b79k"
_CLIP_INPUT_PX = 224
_PAD_COLOR = (114, 114, 114)

_DATA_DIR = Path(__file__).resolve().parent.parent / "data"
DEFAULT_PROMPTS_PATH = _DATA_DIR / "prompts" / "drone_prompts.json"
DEFAULT_REFERENCE_DIR = _DATA_DIR / "reference" / "images"
DEFAULT_PROTOTYPE_CACHE = _DATA_DIR / "reference" / "cache" / "prototypes.pt"
_REFERENCE_IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".webp", ".avif", ".bmp"}
_REFERENCE_BATCH_SIZE = 16
# Weight of the reference-image prototypes in the class logits (0 = text only).
DEFAULT_IMAGE_WEIGHT = 0.5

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
)
# There is deliberately no "unknown" candidate: a result is reported as unknown
# when the evidence is too weak to pick a model (see decide()).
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
    """A crop classifier. It may also provide `class_scores(crop)`, returning
    probabilities over `_DRONE_CANDIDATES`; the runtime prefers it when present."""

    def identify(self, image_crop: Any) -> DroneClassificationResult: ...


def _load_class_prompts(
    candidates: Sequence[_DroneCandidate],
    prompts_path: Path | None,
) -> list[list[str]]:
    """Prompts per candidate: the built-in prompt plus any from drone_prompts.json.

    The JSON gives shared `templates` (formatted with each model's `name`) and
    per-model `descriptions`. A missing file or model falls back to the
    built-in prompt alone.
    """
    data: dict[str, Any] = {}
    if prompts_path is not None and prompts_path.is_file():
        try:
            data = json.loads(prompts_path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            LOGGER.exception("Could not read drone prompts from %s; using built-in prompts", prompts_path)
            data = {}
    templates = [t for t in data.get("templates", []) if isinstance(t, str)]
    models = data.get("models", {}) if isinstance(data.get("models"), dict) else {}

    prompts: list[list[str]] = []
    for candidate in candidates:
        class_prompts = [candidate.prompt]
        entry = models.get(candidate.model_id) if candidate.model_id else None
        if isinstance(entry, dict):
            name = entry.get("name") or candidate.display_name
            class_prompts += [template.format(name=name) for template in templates]
            class_prompts += [d for d in entry.get("descriptions", []) if isinstance(d, str)]
        prompts.append(list(dict.fromkeys(class_prompts)))
    return prompts


def _reference_image_paths(
    candidates: Sequence[_DroneCandidate],
    reference_dir: Path | None,
) -> list[list[Path]]:
    """Image files in `<reference_dir>/<model_id>/`, per candidate."""
    paths: list[list[Path]] = []
    for candidate in candidates:
        folder = reference_dir / candidate.model_id if reference_dir and candidate.model_id else None
        if folder is None or not folder.is_dir():
            paths.append([])
            continue
        paths.append(
            sorted(
                path
                for path in folder.iterdir()
                if path.is_file() and path.suffix.lower() in _REFERENCE_IMAGE_SUFFIXES
            )
        )
    return paths


def _load_reference_image(path: Path) -> Image.Image | None:
    try:
        with Image.open(path) as opened:
            image = ImageOps.exif_transpose(opened)
            image.load()
    except (OSError, ValueError):
        LOGGER.warning("Skipping unreadable reference image %s", path)
        return None
    if image.mode in ("RGBA", "LA") or (image.mode == "P" and "transparency" in image.info):
        # Put transparent product shots on the same grey used for padding.
        rgba = image.convert("RGBA")
        background = Image.new("RGB", rgba.size, _PAD_COLOR)
        background.paste(rgba, mask=rgba.getchannel("A"))
        return background
    return image.convert("RGB")


def _reference_cache_key(paths: Sequence[Sequence[Path]]) -> list[str]:
    key = [_CLIP_MODEL_NAME, _CLIP_PRETRAINED]
    for class_paths in paths:
        for path in class_paths:
            stat = path.stat()
            key.append(f"{path.parent.name}/{path.name}:{stat.st_size}:{stat.st_mtime_ns}")
        key.append("|")
    return key


class DroneIdentifier:
    def __init__(
        self,
        config: AggregationConfig | None = None,
        *,
        prompts_path: Path | None = DEFAULT_PROMPTS_PATH,
        reference_dir: Path | None = DEFAULT_REFERENCE_DIR,
        prototype_cache: Path | None = DEFAULT_PROTOTYPE_CACHE,
        image_weight: float = DEFAULT_IMAGE_WEIGHT,
    ) -> None:
        """Load OpenCLIP and build one text embedding (and, when reference
        images exist for every candidate, one image prototype) per class.

        Pass `prompts_path=None` / `reference_dir=None` / `image_weight=0` to
        fall back to the original single-prompt zero-shot behaviour.
        """
        if not 0.0 <= image_weight <= 1.0:
            raise ValueError("image_weight must be between 0 and 1")
        # Supplies the abstention thresholds that identify() applies to one crop.
        self.config = config or AggregationConfig()
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.model, _, self.preprocess = open_clip.create_model_and_transforms(
            _CLIP_MODEL_NAME,
            pretrained=_CLIP_PRETRAINED,
        )
        self.model = self.model.to(self.device)
        self.model.eval()
        self.drone_candidates = _DRONE_CANDIDATES

        self.text_features = self._build_text_features(
            _load_class_prompts(self.drone_candidates, prompts_path)
        )
        self.image_weight = image_weight
        self.image_prototypes: torch.Tensor | None = None
        if image_weight > 0 and reference_dir is not None:
            self.image_prototypes = self._build_image_prototypes(
                _reference_image_paths(self.drone_candidates, reference_dir),
                prototype_cache,
            )

    def _build_text_features(self, prompts: Sequence[Sequence[str]]) -> torch.Tensor:
        """Average the normalised embeddings of each class's prompts (prompt ensembling)."""
        tokenizer = open_clip.get_tokenizer(_CLIP_MODEL_NAME)
        class_features = []
        with torch.inference_mode():
            for class_prompts in prompts:
                features = self.model.encode_text(tokenizer(list(class_prompts)).to(self.device))
                features = features / features.norm(dim=-1, keepdim=True)
                mean = features.mean(dim=0)
                class_features.append(mean / mean.norm())
        return torch.stack(class_features)

    def _encode_images(self, images: Sequence[Image.Image]) -> torch.Tensor:
        """Normalised CLIP embeddings, with the same padding as `class_scores`."""
        batch = torch.stack(
            [
                self.preprocess(ImageOps.pad(image, (_CLIP_INPUT_PX, _CLIP_INPUT_PX), color=_PAD_COLOR))
                for image in images
            ]
        ).to(self.device)
        with torch.inference_mode():
            features = self.model.encode_image(batch)
        return features / features.norm(dim=-1, keepdim=True)

    def _build_image_prototypes(
        self,
        paths: Sequence[Sequence[Path]],
        cache_path: Path | None,
    ) -> torch.Tensor | None:
        """Mean reference-image embedding per class, or None if any class has no images.

        Prototypes for only some classes would bias scores toward those
        classes, so they are all-or-nothing.
        """
        missing = [
            candidate.model_id
            for candidate, class_paths in zip(self.drone_candidates, paths)
            if not class_paths
        ]
        if missing:
            if any(paths):
                LOGGER.warning(
                    "Reference images missing for %s; using text prompts only", ", ".join(map(str, missing))
                )
            return None

        key = _reference_cache_key(paths)
        if cache_path is not None and cache_path.is_file():
            try:
                cached = torch.load(cache_path, map_location=self.device, weights_only=True)
                if cached.get("key") == key:
                    return cached["prototypes"].to(self.device)
            except Exception:
                LOGGER.warning("Ignoring unreadable prototype cache %s", cache_path)

        prototypes = []
        counts = []
        for candidate, class_paths in zip(self.drone_candidates, paths):
            features = []
            images = [image for image in map(_load_reference_image, class_paths) if image is not None]
            if not images:
                LOGGER.warning("No readable reference images for %s; using text prompts only", candidate.model_id)
                return None
            for start in range(0, len(images), _REFERENCE_BATCH_SIZE):
                features.append(self._encode_images(images[start : start + _REFERENCE_BATCH_SIZE]))
            mean = torch.cat(features).mean(dim=0)
            prototypes.append(mean / mean.norm())
            counts.append(len(images))
        result = torch.stack(prototypes)
        LOGGER.info(
            "Built drone image prototypes from %s reference images",
            dict(zip((c.model_id for c in self.drone_candidates), counts)),
        )

        if cache_path is not None:
            try:
                cache_path.parent.mkdir(parents=True, exist_ok=True)
                torch.save({"key": key, "prototypes": result.cpu()}, cache_path)
            except OSError:
                LOGGER.warning("Could not write prototype cache %s", cache_path)
        return result

    def class_scores(self, image_crop: Any) -> np.ndarray:
        """Probabilities over `drone_candidates`, in candidate order."""
        if image_crop is None or getattr(image_crop, "ndim", 0) != 3:
            raise ValueError("Drone identification requires a color image crop.")
        if image_crop.shape[0] == 0 or image_crop.shape[1] == 0 or image_crop.shape[2] < 3:
            raise ValueError("Drone identification received an empty image crop.")

        image = Image.fromarray(image_crop[:, :, :3][:, :, ::-1].copy())
        image = ImageOps.pad(image, (_CLIP_INPUT_PX, _CLIP_INPUT_PX), color=_PAD_COLOR)
        image_tensor = self.preprocess(image).unsqueeze(0).to(self.device)

        with torch.inference_mode():
            image_features = self.model.encode_image(image_tensor)
            image_features /= image_features.norm(dim=-1, keepdim=True)
            similarity = image_features @ self.text_features.T
            prototypes = getattr(self, "image_prototypes", None)
            if prototypes is not None:
                weight = self.image_weight
                similarity = (1 - weight) * similarity + weight * (image_features @ prototypes.T)
            logits = self.model.logit_scale.exp() * similarity
            scores = logits.softmax(dim=-1)[0]
        return scores.detach().float().cpu().numpy().astype(np.float64)

    def identify(self, image_crop: Any) -> DroneClassificationResult:
        scores = self.class_scores(image_crop)
        return _classification_from_distribution(scores, self.drone_candidates, self.config)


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


@dataclass(frozen=True)
class AggregationConfig:
    """How the runtime samples and combines crops for each track."""

    # Sample a track at most once every N calls to submit_new_tracks.
    sample_interval_frames: int = 5
    # Stop sampling a track after this many crops.
    max_samples_per_track: int = 15
    # Skip crops whose short side (after context padding) is below this, in px.
    min_crop_px: int = 64
    # Finalize once the aggregated top class is unchanged for this many samples.
    stable_samples: int = 5
    # Crops whose short side reaches this size get full size weight.
    full_weight_crop_px: int = 128
    # Variance of the Laplacian at which a crop gets full sharpness weight.
    full_weight_sharpness: float = 100.0
    # Lower bound on a sample's weight, so poor crops still count a little.
    min_sample_weight: float = 0.1
    # Abstain (report unknown) unless the top class reaches min_confidence AND
    # leads the runner-up by min_margin. These are provisional defaults that
    # haven't been tuned on labelled data yet; see docs/eval_baseline.md.
    min_confidence: float = 0.5
    min_margin: float = 0.2

    def __post_init__(self) -> None:
        if not 0.0 <= self.min_confidence <= 1.0 or not 0.0 <= self.min_margin <= 1.0:
            raise ValueError("min_confidence and min_margin must be between 0 and 1")
        for name in (
            "sample_interval_frames",
            "max_samples_per_track",
            "stable_samples",
            "full_weight_crop_px",
        ):
            if getattr(self, name) < 1:
                raise ValueError(f"{name} must be at least 1")
        if self.min_crop_px < 0:
            raise ValueError("min_crop_px must not be negative")
        if self.full_weight_sharpness <= 0 or not 0 < self.min_sample_weight <= 1:
            raise ValueError("invalid sample weighting parameters")


_MIN_PROBABILITY = 1e-6


class ScoreAggregator:
    """Combines per-crop class probabilities as a weighted geometric mean.

    Averaging weighted log-probabilities rewards a class that is consistently
    likely across crops, rather than one that wins a few crops outright.

    It is a mean, not a product: neighbouring video frames are highly
    correlated, so multiplying them as independent evidence would make the
    result overconfident. As a result the confidence describes a typical crop
    and doesn't grow just because more crops were seen, which keeps the
    abstention thresholds meaningful at any sample count.
    """

    def __init__(self, num_classes: int) -> None:
        if num_classes < 1:
            raise ValueError("num_classes must be at least 1")
        self._log_sum = np.zeros(num_classes, dtype=np.float64)
        self._weight_sum = 0.0
        self.samples = 0
        self.stable_count = 0
        self._last_top: int | None = None

    def add(self, probabilities: Any, weight: float) -> None:
        scores = np.asarray(probabilities, dtype=np.float64)
        if scores.shape != self._log_sum.shape:
            raise ValueError(f"expected {self._log_sum.shape[0]} class scores, got shape {scores.shape}")
        if not np.all(np.isfinite(scores)) or np.any(scores < 0) or scores.sum() <= 0:
            raise ValueError("class scores must be finite, non-negative and not all zero")
        if not isfinite(weight) or weight <= 0:
            raise ValueError("sample weight must be positive and finite")

        scores = np.clip(scores / scores.sum(), _MIN_PROBABILITY, 1.0)
        self._log_sum += weight * np.log(scores)
        self._weight_sum += weight
        self.samples += 1

        top = self.top_index
        self.stable_count = self.stable_count + 1 if top == self._last_top else 1
        self._last_top = top

    def distribution(self) -> np.ndarray:
        if self.samples == 0:
            raise ValueError("no samples aggregated")
        mean_log = self._log_sum / self._weight_sum
        exponentiated = np.exp(mean_log - mean_log.max())
        return exponentiated / exponentiated.sum()

    @property
    def top_index(self) -> int:
        return int(self.distribution().argmax())


def decide(distribution: Any, config: AggregationConfig) -> int | None:
    """Index of the class to report, or None to abstain."""
    scores = np.asarray(distribution, dtype=np.float64)
    order = np.argsort(scores)[::-1]
    top = float(scores[order[0]])
    runner_up = float(scores[order[1]]) if len(order) > 1 else 0.0
    if top < config.min_confidence or top - runner_up < config.min_margin:
        return None
    return int(order[0])


def _classification_from_distribution(
    distribution: Any,
    candidates: Sequence[_DroneCandidate],
    config: AggregationConfig,
) -> DroneClassificationResult:
    """Build a result from class probabilities, abstaining when evidence is weak.

    When abstaining, `confidence` is still the best class's probability, i.e.
    how close the evidence came to a decision.
    """
    scores = np.asarray(distribution, dtype=np.float64)
    index = decide(scores, config)
    if index is None:
        return {
            "manufacturer": None,
            "model_id": None,
            "identification_level": "unknown",
            "confidence": float(scores.max()),
        }
    candidate = candidates[index]
    return {
        "manufacturer": candidate.manufacturer,
        "model_id": candidate.model_id,
        "identification_level": candidate.identification_level,
        "confidence": float(scores[index]),
    }


def crop_sample_weight(crop: Any, config: AggregationConfig) -> float:
    """Weight a crop by its size and sharpness (variance of the Laplacian)."""
    short_side = min(crop.shape[:2])
    size_factor = min(1.0, short_side / config.full_weight_crop_px)
    gray = cv2.cvtColor(np.ascontiguousarray(crop[:, :, :3]), cv2.COLOR_BGR2GRAY)
    sharpness = float(cv2.Laplacian(gray, cv2.CV_64F).var())
    sharpness_factor = min(1.0, sharpness / config.full_weight_sharpness)
    return max(config.min_sample_weight, size_factor * sharpness_factor)


def _is_valid_classification(result: Any) -> bool:
    if not isinstance(result, dict):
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


def _scores_from_classification(
    result: Any,
    candidates: Sequence[_DroneCandidate],
) -> np.ndarray:
    """Turn an identify() result into class scores for identifiers without class_scores().

    The predicted candidate gets the reported confidence and the rest is spread
    evenly over the other candidates. An abstaining ("unknown") result carries
    no evidence for any model, so it becomes a uniform distribution.
    """
    if not _is_valid_classification(result):
        raise ValueError("invalid classification result")
    if result["model_id"] is None:
        return np.full(len(candidates), 1.0 / len(candidates))
    index = next(
        (i for i, candidate in enumerate(candidates) if candidate.model_id == result["model_id"]),
        None,
    )
    if index is None:
        raise ValueError(f"unknown model_id {result['model_id']!r}")
    confidence = float(result["confidence"])
    if len(candidates) == 1:
        return np.ones(1)
    rest = (1.0 - confidence) / (len(candidates) - 1)
    if rest >= confidence:
        rest = confidence / 2 if confidence > 0 else 0.0
    scores = np.full(len(candidates), rest, dtype=np.float64)
    scores[index] = max(confidence, _MIN_PROBABILITY)
    return scores


@dataclass
class _TrackState:
    aggregator: ScoreAggregator
    submitted: int = 0
    last_submit_frame: int | None = None
    finalized: bool = False


class AsyncDroneIdentificationRuntime:
    """Identifies drone models per track from several crops, off the tracking thread.

    Each track is sampled every `config.sample_interval_frames` calls to
    `submit_new_tracks` until its aggregated top class has been stable for
    `config.stable_samples` samples or `config.max_samples_per_track` crops have
    been submitted. The snapshots always return the current best estimate.
    """

    def __init__(
        self,
        *,
        identifier_factory: Callable[[], DroneIdentificationModel] = DroneIdentifier,
        max_pending_tasks: int = 8,
        max_cached_tracks: int = 1024,
        config: AggregationConfig | None = None,
    ) -> None:
        self._identifier_factory = identifier_factory
        self._identifier: DroneIdentificationModel | None = None
        self._executor = ThreadPoolExecutor(
            max_workers=1,
            thread_name_prefix="drone-identification",
        )
        self._config = config or AggregationConfig()
        self._candidates = _DRONE_CANDIDATES
        self._max_pending_tasks = max(1, int(max_pending_tasks))
        self._max_cached_tracks = max(1, int(max_cached_tracks))
        self._pending: dict[str, Future[tuple[np.ndarray, float]]] = {}
        self._tracks: OrderedDict[str, _TrackState] = OrderedDict()
        self._frame_index = 0
        self._lock = Lock()
        self._closed = False

    def submit_new_tracks(self, frame: Any, detections: Iterable[Any]) -> None:
        self._collect_completed()
        with self._lock:
            self._frame_index += 1
            frame_index = self._frame_index

        for detection in detections:
            track_id = getattr(detection, "yolo_track_id", None)
            if not isinstance(track_id, str) or not track_id.strip():
                continue
            track_id = track_id.strip()

            with self._lock:
                if not self._wants_sample_locked(track_id, frame_index):
                    continue

            crop = _crop_detection(frame, getattr(detection, "pixel_bbox", None))
            if crop is None or min(crop.shape[:2]) < self._config.min_crop_px:
                continue

            with self._lock:
                if not self._wants_sample_locked(track_id, frame_index):
                    continue
                state = self._tracks.get(track_id)
                if state is None:
                    state = _TrackState(ScoreAggregator(len(self._candidates)))
                    self._tracks[track_id] = state
                state.submitted += 1
                state.last_submit_frame = frame_index
                self._tracks.move_to_end(track_id)
                self._pending[track_id] = self._executor.submit(self._score_crop, crop)
                self._prune_cache_locked()

    def results_snapshot(self) -> dict[str, DroneIdentificationResult]:
        self._collect_completed()
        with self._lock:
            results: dict[str, DroneIdentificationResult] = {}
            for track_id, state in self._tracks.items():
                if state.aggregator.samples == 0:
                    continue
                results[track_id] = {
                    "track_id": track_id,
                    **_classification_from_distribution(
                        state.aggregator.distribution(),
                        self._candidates,
                        self._config,
                    ),
                }
            return results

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

    def _wants_sample_locked(self, track_id: str, frame_index: int) -> bool:
        if (
            self._closed
            or track_id in self._pending
            or len(self._pending) >= self._max_pending_tasks
        ):
            return False
        state = self._tracks.get(track_id)
        if state is None:
            return True
        if state.finalized or state.submitted >= self._config.max_samples_per_track:
            return False
        return (
            state.last_submit_frame is None
            or frame_index - state.last_submit_frame >= self._config.sample_interval_frames
        )

    def _score_crop(self, crop: Any) -> tuple[np.ndarray, float]:
        if self._identifier is None:
            self._identifier = self._identifier_factory()
        weight = crop_sample_weight(crop, self._config)
        class_scores = getattr(self._identifier, "class_scores", None)
        if callable(class_scores):
            return np.asarray(class_scores(crop), dtype=np.float64), weight
        return _scores_from_classification(self._identifier.identify(crop), self._candidates), weight

    def _collect_completed(self) -> None:
        with self._lock:
            for track_id, future in list(self._pending.items()):
                if not future.done():
                    continue
                self._pending.pop(track_id, None)
                state = self._tracks.get(track_id)
                if state is None or future.cancelled():
                    continue
                try:
                    scores, weight = future.result()
                    state.aggregator.add(scores, weight)
                except ValueError:
                    LOGGER.error(
                        "Drone identification returned an invalid result for track %s",
                        track_id,
                    )
                except Exception:
                    LOGGER.exception("Drone identification failed for track %s", track_id)

                # Finalize early only on a stable, confident decision; while the
                # track would still abstain, keep sampling up to the limit.
                stable_decision = (
                    state.aggregator.samples > 0
                    and state.aggregator.stable_count >= self._config.stable_samples
                    and decide(state.aggregator.distribution(), self._config) is not None
                )
                if stable_decision or state.submitted >= self._config.max_samples_per_track:
                    state.finalized = True
            self._prune_cache_locked()

    @staticmethod
    def _is_valid_result(result: Any, track_id: str) -> bool:
        if not isinstance(result, dict) or result.get("track_id") != track_id:
            return False
        return _is_valid_classification(result)

    def _prune_cache_locked(self) -> None:
        while len(self._tracks) > self._max_cached_tracks:
            oldest_track_id = next(
                (
                    track_id
                    for track_id in self._tracks
                    if track_id not in self._pending
                ),
                None,
            )
            if oldest_track_id is None:
                return
            self._tracks.pop(oldest_track_id, None)
