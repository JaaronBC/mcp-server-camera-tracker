from __future__ import annotations

import json
import logging
import os
import time
from collections import OrderedDict, deque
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
from dotenv import load_dotenv
from PIL import Image, ImageFilter, ImageOps

from agents.drone_specifications import get_drone_specs

LOGGER = logging.getLogger(__name__)
_CROP_PADDING_FRACTION = 0.15

# OpenCLIP backbones, selectable with DRONE_ID_BACKBONE (or the `backbone`
# argument). Leave-one-out on the reference images (probe + text, 2026-12-08):
#   fast      ViT-B-32  sharp 65 % / blurred 48 %   ~1x compute, 0.6 GB
#   balanced  ViT-B-16  sharp 71 % / blurred 59 %   ~4x compute, 0.6 GB
#   accurate  ViT-L-14  sharp 82 % / blurred 67 %  ~18x compute, 1.7 GB
CLIP_BACKBONES: dict[str, tuple[str, str]] = {
    "fast": ("ViT-B-32", "laion2b_s34b_b79k"),
    "balanced": ("ViT-B-16", "datacomp_xl_s13b_b90k"),
    "accurate": ("ViT-L-14", "datacomp_xl_s13b_b90k"),
}
BACKBONE_ENV_VAR = "DRONE_ID_BACKBONE"
# "auto" picks "accurate" on a CUDA GPU with at least this much memory, else "balanced".
_AUTO_ACCURATE_MIN_GPU_BYTES = 6 * 1024**3
_CLIP_INPUT_PX = 224
_PAD_COLOR = (114, 114, 114)

_DATA_DIR = Path(__file__).resolve().parent.parent / "data"
DEFAULT_PROMPTS_PATH = _DATA_DIR / "prompts" / "drone_prompts.json"
DEFAULT_REFERENCE_DIR = _DATA_DIR / "reference" / "images"
DEFAULT_CLASSIFIER_CACHE_DIR = _DATA_DIR / "reference" / "cache"
_REFERENCE_IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".webp", ".avif", ".bmp"}
_REFERENCE_BATCH_SIZE = 16
# Bump when the classifier recipe changes, so cached classifiers are rebuilt.
_CLASSIFIER_VERSION = "probe-1"
# CLIP features are unit length; scaling them lets the probe reach confident logits.
_PROBE_INPUT_SCALE = 10.0
_PROBE_EPOCHS = 300
# Weight of the reference-image classifier in the probability mix (0 = text only).
DEFAULT_IMAGE_WEIGHT = 0.5

# General drone type, estimated for every track so that drones that aren't one
# of the known models still get a description.
AIRFRAME_TYPES = ("multirotor", "fixed_wing", "single_rotor", "hybrid_vtol")
AIRFRAME_DISPLAY_NAMES = {
    "multirotor": "multi-rotor",
    "fixed_wing": "fixed-wing",
    "single_rotor": "single-rotor",
    "hybrid_vtol": "hybrid VTOL",
}
# Optional reference images per type, in <dir>/<airframe type>/ (same rules as models).
DEFAULT_AIRFRAME_REFERENCE_DIR = _DATA_DIR / "reference" / "airframes"
_AIRFRAME_PROMPTS: dict[str, tuple[str, ...]] = {
    "multirotor": (
        "a photo of a quadcopter drone with four propellers",
        "a photo of a multirotor drone flying in the sky",
        "a photo of a hexacopter drone with six rotors on arms",
        "a photo of a camera drone with propellers on four arms",
    ),
    "fixed_wing": (
        "a photo of a fixed-wing drone shaped like a small airplane",
        "a photo of an unmanned airplane with wings and a tail flying in the sky",
        "a photo of a fixed-wing UAV with a single propeller",
        "a photo of a flying wing drone",
        "a photo of a military reconnaissance drone with long thin wings",
    ),
    "single_rotor": (
        "a photo of an unmanned helicopter with one main rotor and a tail rotor",
        "a photo of a remote controlled helicopter drone",
        "a photo of a single rotor helicopter UAV with a long tail boom",
    ),
    # Name the lift rotors, not just wings (that describes fixed-wing), and
    # don't say "quadcopter rotors" (that pulls ordinary quadcopters in).
    "hybrid_vtol": (
        "a photo of a VTOL drone with fixed wings and vertical lift rotors",
        "a photo of a fixed-wing drone with extra vertical lift propellers",
        "a photo of a winged VTOL drone with lift propellers on booms under the wing",
        "a photo of a tiltrotor drone",
    ),
}

# Rough size class by largest flying dimension (span):
#   small   up to 0.5 m  consumer / hobby drones (DJI Mini, Mavic, FPV)
#   medium  0.5-2 m      professional and hand-launched (Matrice 600, Raven, Wingcopter)
#   large   over 2 m     aircraft-scale (Reaper, ScanEagle, Camcopter, Agras T50)
# A single camera can't measure size without knowing the distance, so for
# unknown models this is an appearance-based estimate only.
SIZE_CLASSES = ("small", "medium", "large")
_SIZE_CLASS_MAX_SPAN_MM = (("small", 500.0), ("medium", 2000.0))
# Don't describe camera gimbals as "medium": small consumer drones have them too.
_SIZE_PROMPTS: dict[str, tuple[str, ...]] = {
    "small": (
        "a photo of a small consumer camera drone",
        "a photo of a small foldable consumer drone with four propeller arms",
        "a photo of a small hobby quadcopter",
        "a photo of a small racing FPV drone",
    ),
    "medium": (
        "a photo of a medium-sized hexacopter",
        "a photo of a heavy enterprise drone with large propellers and tall landing gear",
        "a photo of a hand-launched military drone",
        "a photo of a medium-sized fixed-wing survey drone",
    ),
    "large": (
        "a photo of a large military UAV",
        "a photo of a large unmanned helicopter",
        "a photo of a large agricultural spraying drone",
        "a photo of a large drone the size of a small aircraft",
    ),
}
# Typical size mix per airframe type (small, medium, large), used as a prior:
# multi-rotors are mostly small consumer drones, winged and helicopter UAVs larger.
_SIZE_PRIOR_BY_AIRFRAME: dict[str, tuple[float, float, float]] = {
    "multirotor": (0.6, 0.3, 0.1),
    "fixed_wing": (0.15, 0.45, 0.4),
    "single_rotor": (0.05, 0.35, 0.6),
    "hybrid_vtol": (0.1, 0.6, 0.3),
}
# Track positions kept per track for the hover check.
_MOTION_HISTORY_LENGTH = 256


def resolve_backbone(name: str | None = None) -> str:
    """Backbone preset to use: `name`, else $DRONE_ID_BACKBONE (also read from
    .env), else "auto"."""
    if name is None and BACKBONE_ENV_VAR not in os.environ:
        load_dotenv(override=False)
    choice = (name or os.getenv(BACKBONE_ENV_VAR) or "auto").strip().lower()
    if choice == "auto":
        if (
            torch.cuda.is_available()
            and torch.cuda.get_device_properties(0).total_memory >= _AUTO_ACCURATE_MIN_GPU_BYTES
        ):
            return "accurate"
        return "balanced"
    if choice not in CLIP_BACKBONES:
        raise ValueError(
            f"Unknown drone identification backbone {choice!r}; "
            f"use auto or one of {', '.join(CLIP_BACKBONES)}"
        )
    return choice

IdentificationLevel = Literal["exact_model", "model_family", "unknown"]


class DroneClassificationResult(TypedDict):
    manufacturer: str | None
    model_id: str | None
    identification_level: IdentificationLevel
    confidence: float


AttributeSource = Literal["model", "specs", "appearance"]


class DroneIdentificationResult(DroneClassificationResult):
    track_id: str
    # General type (see AIRFRAME_TYPES), or None while undecided. Taken from
    # the identified model when there is one ("model"), else estimated from
    # the crops and the hover check ("appearance").
    airframe: str | None
    airframe_confidence: float
    airframe_source: AttributeSource | None
    # "small" / "medium" / "large", or None while undecided. From the model's
    # measurements when known ("specs"), else a rough appearance estimate.
    size_class: str | None
    size_confidence: float
    size_source: AttributeSource | None
    # True once the track has stayed in place (so it can't be fixed-wing).
    hovering_observed: bool


@dataclass(frozen=True)
class _DroneCandidate:
    display_name: str
    manufacturer: str | None
    model_id: str | None
    identification_level: IdentificationLevel
    prompt: str
    airframe: str = "multirotor"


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
_UNKNOWN_DRONE_LABEL = "Unknown drone"


def size_class_from_specs(model_id: str | None) -> str | None:
    """Size class from a model's published flying dimensions, or None without specs."""
    specs = get_drone_specs(model_id) if model_id is not None else None
    if specs is None:
        return None
    span = max(specs["length_mm"], specs["width_mm"])
    for size_class, max_span_mm in _SIZE_CLASS_MAX_SPAN_MM:
        if span <= max_span_mm:
            return size_class
    return "large"


def _format_unknown_drone_label(airframe: str | None, size_class: str | None) -> str:
    """e.g. "Unknown fixed-wing drone (large, est.)"; parts that are undecided are left out."""
    label = (
        f"Unknown {AIRFRAME_DISPLAY_NAMES.get(airframe, airframe)} drone"
        if airframe is not None
        else _UNKNOWN_DRONE_LABEL
    )
    if size_class is not None:
        label += f" ({size_class}, est.)"
    return label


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
    probabilities over `_DRONE_CANDIDATES`, or `crop_scores(crop)`, returning
    {"model": ..., "airframe": ..., "size": ...} probabilities (over
    candidates, AIRFRAME_TYPES and SIZE_CLASSES); the runtime prefers
    crop_scores, then class_scores, then identify."""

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


def _load_attribute_prompts(
    builtin: dict[str, Sequence[str]],
    prompts_path: Path | None,
    key: str,
) -> list[list[str]]:
    """Built-in prompts per class, plus any listed under `key` in drone_prompts.json
    (e.g. "airframes": {"fixed_wing": ["a photo of ..."]})."""
    extra: Any = {}
    if prompts_path is not None and prompts_path.is_file():
        try:
            extra = json.loads(prompts_path.read_text(encoding="utf-8")).get(key, {})
        except (OSError, ValueError, AttributeError):
            extra = {}
    if not isinstance(extra, dict):
        extra = {}
    prompts: list[list[str]] = []
    for class_id, class_prompts in builtin.items():
        added = extra.get(class_id, [])
        added = [p for p in added if isinstance(p, str)] if isinstance(added, list) else []
        prompts.append(list(dict.fromkeys([*class_prompts, *added])))
    return prompts


def _reference_image_paths(
    class_ids: Sequence[str | None],
    reference_dir: Path | None,
) -> list[list[Path]]:
    """Image files in `<reference_dir>/<class id>/`, per class (e.g. model_id)."""
    paths: list[list[Path]] = []
    for class_id in class_ids:
        folder = reference_dir / class_id if reference_dir and class_id else None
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


def _blur_augmentations(image: Image.Image) -> list[Image.Image]:
    """Blurred, low-resolution and mirrored copies of a reference image.

    Live crops are often small, out of focus or motion-blurred. Training the
    reference-image classifier on these copies teaches it which features
    survive blur (this raised blurred-query accuracy; averaging the copies
    into prototypes did not).
    """
    padded = ImageOps.pad(image, (_CLIP_INPUT_PX, _CLIP_INPUT_PX), color=_PAD_COLOR)
    variants = [padded.filter(ImageFilter.GaussianBlur(radius)) for radius in (1.5, 3.0)]
    for side in (32, 56):
        variants.append(
            padded.resize((side, side), Image.Resampling.BILINEAR).resize(
                (_CLIP_INPUT_PX, _CLIP_INPUT_PX), Image.Resampling.BICUBIC
            )
        )
    pixels = np.asarray(padded)
    for kernel_px in (9, 15):
        kernel = np.zeros((kernel_px, kernel_px), dtype=np.float32)
        kernel[kernel_px // 2, :] = 1.0 / kernel_px
        variants.append(Image.fromarray(cv2.filter2D(pixels, -1, kernel)))
    vertical = np.zeros((9, 9), dtype=np.float32)
    vertical[:, 4] = 1.0 / 9
    variants.append(Image.fromarray(cv2.filter2D(pixels, -1, vertical)))
    variants.append(ImageOps.mirror(padded))
    return variants


def _reference_cache_key(backbone: str, paths: Sequence[Sequence[Path]]) -> list[str]:
    key = [backbone, *CLIP_BACKBONES[backbone], _CLASSIFIER_VERSION]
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
        backbone: str | None = None,
        prompts_path: Path | None = DEFAULT_PROMPTS_PATH,
        reference_dir: Path | None = DEFAULT_REFERENCE_DIR,
        classifier_cache_dir: Path | None = DEFAULT_CLASSIFIER_CACHE_DIR,
        image_weight: float = DEFAULT_IMAGE_WEIGHT,
        airframe_reference_dir: Path | None = DEFAULT_AIRFRAME_REFERENCE_DIR,
    ) -> None:
        """Load an OpenCLIP backbone, build one text embedding per class and,
        when every candidate has reference images, train a small classifier
        on them (with blur augmentation).

        Airframe types and size classes get their own text embeddings from the
        same backbone, so scoring them costs no extra image encoding. Airframe
        types also get a reference classifier when every type has images in
        `airframe_reference_dir`.

        `backbone` is "fast", "balanced", "accurate" or "auto"; by default it
        comes from $DRONE_ID_BACKBONE (see `CLIP_BACKBONES`). Pass
        `reference_dir=None` or `image_weight=0` for text prompts only.
        """
        if not 0.0 <= image_weight <= 1.0:
            raise ValueError("image_weight must be between 0 and 1")
        # Supplies the abstention thresholds that identify() applies to one crop.
        self.config = config or AggregationConfig()
        self.backbone = resolve_backbone(backbone)
        model_name, pretrained = CLIP_BACKBONES[self.backbone]
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        LOGGER.info(
            "Drone identification backbone: %s (%s, %s) on %s", self.backbone, model_name, pretrained, self.device
        )
        self.model, _, self.preprocess = open_clip.create_model_and_transforms(model_name, pretrained=pretrained)
        self.model = self.model.to(self.device)
        self.model.eval()
        self.drone_candidates = _DRONE_CANDIDATES

        self.text_features = self._build_text_features(
            model_name, _load_class_prompts(self.drone_candidates, prompts_path)
        )
        self.airframe_text_features = self._build_text_features(
            model_name, _load_attribute_prompts(_AIRFRAME_PROMPTS, prompts_path, "airframes")
        )
        self.size_text_features = self._build_text_features(
            model_name, _load_attribute_prompts(_SIZE_PROMPTS, prompts_path, "sizes")
        )
        self.image_weight = image_weight
        # (weight, bias) of the reference-image classifiers, or None for text only.
        self.probe: tuple[torch.Tensor, torch.Tensor] | None = None
        self.airframe_probe: tuple[torch.Tensor, torch.Tensor] | None = None

        def cache_path(name: str) -> Path | None:
            return classifier_cache_dir / f"{name}_{self.backbone}.pt" if classifier_cache_dir is not None else None

        if image_weight > 0 and reference_dir is not None:
            model_ids = [candidate.model_id for candidate in self.drone_candidates]
            self.probe = self._build_reference_classifier(
                _reference_image_paths(model_ids, reference_dir), cache_path("probe"), model_ids
            )
        if image_weight > 0 and airframe_reference_dir is not None:
            self.airframe_probe = self._build_reference_classifier(
                _reference_image_paths(AIRFRAME_TYPES, airframe_reference_dir),
                cache_path("probe_airframe"),
                AIRFRAME_TYPES,
            )

    def _build_text_features(self, model_name: str, prompts: Sequence[Sequence[str]]) -> torch.Tensor:
        """Average the normalised embeddings of each class's prompts (prompt ensembling)."""
        tokenizer = open_clip.get_tokenizer(model_name)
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
            features = self.model.encode_image(batch).float()
        return features / features.norm(dim=-1, keepdim=True)

    def _encode_many(self, images: Sequence[Image.Image]) -> torch.Tensor:
        return torch.cat(
            [
                self._encode_images(images[start : start + _REFERENCE_BATCH_SIZE])
                for start in range(0, len(images), _REFERENCE_BATCH_SIZE)
            ]
        )

    def _build_reference_classifier(
        self,
        paths: Sequence[Sequence[Path]],
        cache_path: Path | None,
        class_ids: Sequence[str | None],
    ) -> tuple[torch.Tensor, torch.Tensor] | None:
        """Logistic-regression (weight, bias) over CLIP image features, trained on
        the reference images plus blurred copies; None if any class has no images.

        A classifier that only knows some classes would bias scores toward
        them, so it is all-or-nothing. The result is cached per backbone and
        rebuilt when reference images change.
        """
        missing = [class_id for class_id, class_paths in zip(class_ids, paths) if not class_paths]
        if missing:
            if any(paths):
                LOGGER.warning(
                    "Reference images missing for %s; using text prompts only", ", ".join(map(str, missing))
                )
            return None

        key = _reference_cache_key(self.backbone, paths)
        if cache_path is not None and cache_path.is_file():
            try:
                cached = torch.load(cache_path, map_location=self.device, weights_only=True)
                if cached.get("key") == key:
                    return cached["weight"].to(self.device), cached["bias"].to(self.device)
            except Exception:
                LOGGER.warning("Ignoring unreadable reference classifier cache %s", cache_path)

        started = time.perf_counter()
        features: list[torch.Tensor] = []
        labels: list[int] = []
        counts = []
        for class_index, (class_id, class_paths) in enumerate(zip(class_ids, paths)):
            images = [image for image in map(_load_reference_image, class_paths) if image is not None]
            if not images:
                LOGGER.warning("No readable reference images for %s; using text prompts only", class_id)
                return None
            training_images = images + [variant for image in images for variant in _blur_augmentations(image)]
            features.append(self._encode_many(training_images))
            labels += [class_index] * len(training_images)
            counts.append(len(images))

        # clone(): features made under inference_mode can't be used for training.
        inputs = torch.cat(features).clone() * _PROBE_INPUT_SCALE
        targets = torch.tensor(labels, device=self.device)
        layer = torch.nn.Linear(inputs.shape[1], len(class_ids)).to(self.device)
        torch.nn.init.zeros_(layer.weight)
        torch.nn.init.zeros_(layer.bias)
        optimizer = torch.optim.AdamW(layer.parameters(), lr=1e-2, weight_decay=1e-3)
        with torch.enable_grad():
            for _ in range(_PROBE_EPOCHS):
                optimizer.zero_grad()
                torch.nn.functional.cross_entropy(layer(inputs), targets).backward()
                optimizer.step()
        weight, bias = layer.weight.detach(), layer.bias.detach()
        LOGGER.info(
            "Trained drone reference classifier (%s) on %s reference images in %.1f s",
            self.backbone,
            dict(zip(class_ids, counts)),
            time.perf_counter() - started,
        )

        if cache_path is not None:
            try:
                cache_path.parent.mkdir(parents=True, exist_ok=True)
                torch.save({"key": key, "weight": weight.cpu(), "bias": bias.cpu()}, cache_path)
            except OSError:
                LOGGER.warning("Could not write reference classifier cache %s", cache_path)
        return weight, bias

    def _encode_crop(self, image_crop: Any) -> torch.Tensor:
        """Normalised CLIP embedding of one BGR crop, padded like the reference images."""
        if image_crop is None or getattr(image_crop, "ndim", 0) != 3:
            raise ValueError("Drone identification requires a color image crop.")
        if image_crop.shape[0] == 0 or image_crop.shape[1] == 0 or image_crop.shape[2] < 3:
            raise ValueError("Drone identification received an empty image crop.")

        image = Image.fromarray(image_crop[:, :, :3][:, :, ::-1].copy())
        image = ImageOps.pad(image, (_CLIP_INPUT_PX, _CLIP_INPUT_PX), color=_PAD_COLOR)
        image_tensor = self.preprocess(image).unsqueeze(0).to(self.device)
        with torch.inference_mode():
            image_features = self.model.encode_image(image_tensor).float()
            return image_features / image_features.norm(dim=-1, keepdim=True)

    def _scores(
        self,
        image_features: torch.Tensor,
        text_features: torch.Tensor,
        probe: tuple[torch.Tensor, torch.Tensor] | None,
    ) -> np.ndarray:
        """Text-prompt probabilities, averaged with the reference classifier's when there is one."""
        with torch.inference_mode():
            logits = self.model.logit_scale.exp() * image_features @ text_features.T
            scores = logits.softmax(dim=-1)[0]
            if probe is not None:
                weight, bias = probe
                probe_scores = ((image_features * _PROBE_INPUT_SCALE) @ weight.T + bias).softmax(dim=-1)[0]
                scores = (1 - self.image_weight) * scores + self.image_weight * probe_scores
        return scores.detach().float().cpu().numpy().astype(np.float64)

    def class_scores(self, image_crop: Any) -> np.ndarray:
        """Probabilities over `drone_candidates`, in candidate order."""
        return self._scores(self._encode_crop(image_crop), self.text_features, getattr(self, "probe", None))

    def crop_scores(self, image_crop: Any) -> dict[str, np.ndarray]:
        """Model, airframe-type and size-class probabilities from one image encoding."""
        image_features = self._encode_crop(image_crop)
        return {
            "model": self._scores(image_features, self.text_features, getattr(self, "probe", None)),
            "airframe": self._scores(
                image_features, self.airframe_text_features, getattr(self, "airframe_probe", None)
            ),
            "size": self._scores(image_features, self.size_text_features, None),
        }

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
    # Each crop's probabilities are mixed with this much of a uniform
    # distribution before aggregating, so one bad (e.g. blurry) crop that gives
    # the right model ~0 probability can't veto the evidence of the others.
    probability_floor: float = 0.05
    # A model that was confidently identified recently (on any track) is
    # accepted with these looser thresholds, so a drone that gets a new track
    # id after a brief loss is recognised again quickly.
    known_model_min_confidence: float = 0.35
    known_model_min_margin: float = 0.1
    known_model_memory_seconds: float = 120.0
    # Once a track has been identified, it keeps that model instead of falling
    # back to unknown on weaker evidence. It is released only if another model
    # wins outright or the committed model's probability drops below this.
    commitment_release_confidence: float = 0.2
    # Thresholds for reporting an airframe type or size class (fewer, more
    # distinct classes than models, so a smaller margin is enough).
    attribute_min_confidence: float = 0.5
    attribute_min_margin: float = 0.15
    # Hover check: a track hovers if, over a full window of this many seconds,
    # its box centre moves less than hover_max_body_lengths box sizes and its
    # size changes by less than hover_max_scale_change. Measuring in box sizes
    # makes it independent of distance. Fixed-wing aircraft can't hover, so a
    # hovering track's fixed-wing probability is multiplied by
    # hover_fixed_wing_factor. Assumes a fixed (not panning) camera.
    hover_window_seconds: float = 2.0
    hover_max_body_lengths: float = 0.5
    hover_max_scale_change: float = 0.25
    hover_min_observations: int = 5
    hover_fixed_wing_factor: float = 0.1
    # The model classifier has no "none of these" class, so e.g. a fixed-wing
    # UAV can still score highest as some known quadcopter. A model is only
    # accepted while the track's airframe scores give the model's own type
    # (multi-rotor for all current candidates) at least this probability.
    airframe_veto_probability: float = 0.25

    def __post_init__(self) -> None:
        for name in (
            "min_confidence",
            "min_margin",
            "known_model_min_confidence",
            "known_model_min_margin",
            "commitment_release_confidence",
            "attribute_min_confidence",
            "attribute_min_margin",
            "hover_fixed_wing_factor",
            "airframe_veto_probability",
        ):
            if not 0.0 <= getattr(self, name) <= 1.0:
                raise ValueError(f"{name} must be between 0 and 1")
        if not 0.0 <= self.probability_floor < 1.0:
            raise ValueError("probability_floor must be in [0, 1)")
        if self.known_model_memory_seconds < 0:
            raise ValueError("known_model_memory_seconds must not be negative")
        if self.hover_window_seconds <= 0 or self.hover_max_body_lengths < 0 or self.hover_max_scale_change < 0:
            raise ValueError("invalid hover check parameters")
        if self.hover_min_observations < 2:
            raise ValueError("hover_min_observations must be at least 2")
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

    def __init__(self, num_classes: int, probability_floor: float = 0.0) -> None:
        if num_classes < 1:
            raise ValueError("num_classes must be at least 1")
        if not 0.0 <= probability_floor < 1.0:
            raise ValueError("probability_floor must be in [0, 1)")
        self._probability_floor = probability_floor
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

        scores = scores / scores.sum()
        if self._probability_floor > 0:
            scores = (1.0 - self._probability_floor) * scores + self._probability_floor / scores.size
        scores = np.clip(scores, _MIN_PROBABILITY, 1.0)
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


def decide(
    distribution: Any,
    config: AggregationConfig,
    known_indices: Iterable[int] = (),
) -> int | None:
    """Index of the class to report, or None to abstain.

    Classes in `known_indices` (recently identified models) need only the
    looser `known_model_*` thresholds.
    """
    scores = np.asarray(distribution, dtype=np.float64)
    top_index = int(scores.argmax())
    if top_index in set(known_indices):
        min_confidence = min(config.min_confidence, config.known_model_min_confidence)
        min_margin = min(config.min_margin, config.known_model_min_margin)
    else:
        min_confidence, min_margin = config.min_confidence, config.min_margin
    return _decide_with(scores, min_confidence, min_margin)


def _decide_with(scores: np.ndarray, min_confidence: float, min_margin: float) -> int | None:
    order = np.argsort(scores)[::-1]
    top_index = int(order[0])
    top = float(scores[top_index])
    runner_up = float(scores[order[1]]) if len(order) > 1 else 0.0
    if top < min_confidence or top - runner_up < min_margin:
        return None
    return top_index


def is_hovering(
    observations: Sequence[tuple[float, float, float, float]],
    now: float,
    config: AggregationConfig,
) -> bool:
    """Whether a track stayed in place over the last `hover_window_seconds`.

    `observations` are (time, centre x, centre y, box size) in time order;
    box size is the longer box side in pixels.
    """
    window = [obs for obs in observations if obs[0] >= now - config.hover_window_seconds]
    if len(window) < config.hover_min_observations:
        return False
    # The observations must cover (almost) the whole window.
    if window[-1][0] - window[0][0] < 0.8 * config.hover_window_seconds:
        return False
    xs = [obs[1] for obs in window]
    ys = [obs[2] for obs in window]
    sizes = [obs[3] for obs in window]
    body = float(np.median(sizes))
    if body <= 0 or min(sizes) <= 0:
        return False
    travel = float(np.hypot(max(xs) - min(xs), max(ys) - min(ys))) / body
    scale_change = max(sizes) / min(sizes) - 1.0
    return travel <= config.hover_max_body_lengths and scale_change <= config.hover_max_scale_change


def adjusted_airframe_distribution(
    airframe_distribution: Any | None,
    hovering: bool,
    config: AggregationConfig,
) -> np.ndarray | None:
    """Airframe probabilities with fixed-wing ruled down if the track hovered."""
    if airframe_distribution is None:
        return None
    probabilities = np.asarray(airframe_distribution, dtype=np.float64).copy()
    if hovering:
        probabilities[AIRFRAME_TYPES.index("fixed_wing")] *= config.hover_fixed_wing_factor
    return probabilities / probabilities.sum()


def airframe_contradicts_model(
    candidate: _DroneCandidate,
    airframe_probabilities: np.ndarray | None,
    config: AggregationConfig,
) -> bool:
    """True if the airframe scores make the candidate's own type implausible."""
    if airframe_probabilities is None:
        return False
    return bool(
        airframe_probabilities[AIRFRAME_TYPES.index(candidate.airframe)] < config.airframe_veto_probability
    )


class _AttributeEstimate(TypedDict):
    airframe: str | None
    airframe_confidence: float
    airframe_source: AttributeSource | None
    size_class: str | None
    size_confidence: float
    size_source: AttributeSource | None


def estimate_attributes(
    model_index: int | None,
    model_confidence: float,
    airframe_distribution: Any | None,
    size_distribution: Any | None,
    hovering: bool,
    candidates: Sequence[_DroneCandidate],
    config: AggregationConfig,
) -> _AttributeEstimate:
    """Airframe type and size class for a track.

    An identified model fixes both (size from its published measurements).
    Otherwise the airframe comes from the aggregated crop scores, with
    fixed-wing ruled down if the track hovered, and the size from the crop
    scores weighted by what is typical for the likely airframe types.
    Confidence is the probability of the reported (or, if undecided, the
    most likely) class.
    """
    estimate: _AttributeEstimate = {
        "airframe": None,
        "airframe_confidence": 0.0,
        "airframe_source": None,
        "size_class": None,
        "size_confidence": 0.0,
        "size_source": None,
    }
    airframe_probs: np.ndarray | None = None
    if model_index is not None:
        candidate = candidates[model_index]
        airframe_probs = np.array([float(t == candidate.airframe) for t in AIRFRAME_TYPES])
        estimate.update(
            airframe=candidate.airframe, airframe_confidence=model_confidence, airframe_source="model"
        )
        size_class = size_class_from_specs(candidate.model_id)
        if size_class is not None:
            estimate.update(size_class=size_class, size_confidence=model_confidence, size_source="specs")
            return estimate
    elif airframe_distribution is not None:
        airframe_probs = adjusted_airframe_distribution(airframe_distribution, hovering, config)
        index = _decide_with(airframe_probs, config.attribute_min_confidence, config.attribute_min_margin)
        estimate["airframe_confidence"] = float(airframe_probs.max())
        if index is not None:
            estimate.update(airframe=AIRFRAME_TYPES[index], airframe_source="appearance")

    if size_distribution is not None:
        size_probs = np.asarray(size_distribution, dtype=np.float64)
        if airframe_probs is not None:
            prior = sum(
                probability * np.array(_SIZE_PRIOR_BY_AIRFRAME[airframe])
                for airframe, probability in zip(AIRFRAME_TYPES, airframe_probs)
            )
            size_probs = size_probs * prior
        size_probs = size_probs / size_probs.sum()
        index = _decide_with(size_probs, config.attribute_min_confidence, config.attribute_min_margin)
        estimate["size_confidence"] = float(size_probs.max())
        if index is not None:
            estimate.update(size_class=SIZE_CLASSES[index], size_source="appearance")
    return estimate


def _classification_from_distribution(
    distribution: Any,
    candidates: Sequence[_DroneCandidate],
    config: AggregationConfig,
    index: int | None | Literal["decide"] = "decide",
) -> DroneClassificationResult:
    """Build a result from class probabilities, abstaining when evidence is weak.

    `index` is the class already chosen by the caller (None = abstain);
    by default it is chosen with `decide()`.

    When abstaining, `confidence` is still the best class's probability, i.e.
    how close the evidence came to a decision.
    """
    scores = np.asarray(distribution, dtype=np.float64)
    if index == "decide":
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
    # The model this track has been identified as, kept through weaker evidence.
    committed_index: int | None = None
    # Aggregated airframe-type and size-class scores (identifiers with crop_scores only).
    airframe: ScoreAggregator | None = None
    size: ScoreAggregator | None = None


# What the worker returns per crop: model scores, sample weight, and
# {"airframe": ..., "size": ...} scores when the identifier provides them.
_CropResult = tuple[np.ndarray, float, dict[str, np.ndarray]]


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
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self._identifier_factory = identifier_factory
        self._clock = clock
        # Candidate index -> clock time it was last confidently identified.
        self._known_models: dict[int, float] = {}
        self._identifier: DroneIdentificationModel | None = None
        self._executor = ThreadPoolExecutor(
            max_workers=1,
            thread_name_prefix="drone-identification",
        )
        self._config = config or AggregationConfig()
        self._candidates = _DRONE_CANDIDATES
        self._max_pending_tasks = max(1, int(max_pending_tasks))
        self._max_cached_tracks = max(1, int(max_cached_tracks))
        self._pending: dict[str, Future[_CropResult]] = {}
        self._tracks: OrderedDict[str, _TrackState] = OrderedDict()
        # Recent (time, centre x, centre y, box size) per track, for the hover check.
        self._motion: OrderedDict[str, deque[tuple[float, float, float, float]]] = OrderedDict()
        self._hovering: set[str] = set()
        self._frame_index = 0
        self._lock = Lock()
        self._closed = False

    def submit_new_tracks(self, frame: Any, detections: Iterable[Any]) -> None:
        self._collect_completed()
        with self._lock:
            self._frame_index += 1
            frame_index = self._frame_index
        now = self._clock()

        for detection in detections:
            track_id = getattr(detection, "yolo_track_id", None)
            if not isinstance(track_id, str) or not track_id.strip():
                continue
            track_id = track_id.strip()

            with self._lock:
                self._record_motion_locked(track_id, getattr(detection, "pixel_bbox", None), now)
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
                    state = _TrackState(
                        ScoreAggregator(len(self._candidates), self._config.probability_floor)
                    )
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
                classification = _classification_from_distribution(
                    state.aggregator.distribution(),
                    self._candidates,
                    self._config,
                    index=state.committed_index,
                )
                hovering = track_id in self._hovering
                attributes = estimate_attributes(
                    state.committed_index,
                    classification["confidence"],
                    state.airframe.distribution() if state.airframe and state.airframe.samples else None,
                    state.size.distribution() if state.size and state.size.samples else None,
                    hovering,
                    self._candidates,
                    self._config,
                )
                results[track_id] = {
                    "track_id": track_id,
                    **classification,
                    **attributes,
                    "hovering_observed": hovering,
                }
            return results

    def labels_snapshot(self) -> dict[str, str]:
        labels: dict[str, str] = {}
        for track_id, result in self.results_snapshot().items():
            model_id = result["model_id"]
            if model_id is None or model_id not in _DISPLAY_NAME_BY_MODEL_ID:
                labels[track_id] = _format_unknown_drone_label(result["airframe"], result["size_class"])
                continue
            display_name = _DISPLAY_NAME_BY_MODEL_ID[model_id]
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

    def _record_motion_locked(self, track_id: str, bbox: Any, now: float) -> None:
        try:
            x1, y1, x2, y2 = (float(bbox.x1), float(bbox.y1), float(bbox.x2), float(bbox.y2))
        except (AttributeError, TypeError, ValueError):
            return
        if not all(isfinite(value) for value in (x1, y1, x2, y2)) or x2 <= x1 or y2 <= y1:
            return
        history = self._motion.get(track_id)
        if history is None:
            history = deque(maxlen=_MOTION_HISTORY_LENGTH)
            self._motion[track_id] = history
        self._motion.move_to_end(track_id)
        history.append((now, (x1 + x2) / 2, (y1 + y2) / 2, max(x2 - x1, y2 - y1)))
        # Hovering is sticky: once seen, the track is known not to be fixed-wing.
        if track_id not in self._hovering and is_hovering(history, now, self._config):
            self._hovering.add(track_id)
        while len(self._motion) > self._max_cached_tracks:
            evicted, _ = self._motion.popitem(last=False)
            self._hovering.discard(evicted)

    def _score_crop(self, crop: Any) -> _CropResult:
        if self._identifier is None:
            self._identifier = self._identifier_factory()
        weight = crop_sample_weight(crop, self._config)
        crop_scores = getattr(self._identifier, "crop_scores", None)
        if callable(crop_scores):
            scores = crop_scores(crop)
            extras = {key: np.asarray(scores[key], dtype=np.float64) for key in ("airframe", "size") if key in scores}
            return np.asarray(scores["model"], dtype=np.float64), weight, extras
        class_scores = getattr(self._identifier, "class_scores", None)
        if callable(class_scores):
            return np.asarray(class_scores(crop), dtype=np.float64), weight, {}
        return _scores_from_classification(self._identifier.identify(crop), self._candidates), weight, {}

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
                    scores, weight, extras = future.result()
                    state.aggregator.add(scores, weight)
                    if "airframe" in extras:
                        if state.airframe is None:
                            state.airframe = ScoreAggregator(len(AIRFRAME_TYPES), self._config.probability_floor)
                        state.airframe.add(extras["airframe"], weight)
                    if "size" in extras:
                        if state.size is None:
                            state.size = ScoreAggregator(len(SIZE_CLASSES), self._config.probability_floor)
                        state.size.add(extras["size"], weight)
                except ValueError:
                    LOGGER.error(
                        "Drone identification returned an invalid result for track %s",
                        track_id,
                    )
                except Exception:
                    LOGGER.exception("Drone identification failed for track %s", track_id)

                fresh_decision = self._update_commitment_locked(state, track_id in self._hovering)

                # Finalize early only on a stable, confident decision; while the
                # track would still abstain, keep sampling up to the limit.
                stable_decision = (
                    fresh_decision is not None
                    and state.aggregator.stable_count >= self._config.stable_samples
                )
                if stable_decision or state.submitted >= self._config.max_samples_per_track:
                    state.finalized = True
            self._prune_cache_locked()

    def _recently_known_models_locked(self) -> set[int]:
        cutoff = self._clock() - self._config.known_model_memory_seconds
        return {index for index, seen_at in self._known_models.items() if seen_at >= cutoff}

    def _update_commitment_locked(self, state: _TrackState, hovering: bool = False) -> int | None:
        """Re-decide a track after a new sample; returns the fresh decision.

        A fresh confident decision (re)commits the track and marks the model as
        recently seen. Without one, an existing commitment is kept unless its
        probability has collapsed, so a few poor crops don't turn an identified
        drone back into "unknown". Either way, a model whose airframe type the
        track's airframe scores contradict is not accepted.
        """
        if state.aggregator.samples == 0:
            return None
        distribution = state.aggregator.distribution()
        airframe = adjusted_airframe_distribution(
            state.airframe.distribution() if state.airframe and state.airframe.samples else None,
            hovering,
            self._config,
        )

        def contradicted(index: int) -> bool:
            return airframe_contradicts_model(self._candidates[index], airframe, self._config)

        fresh = decide(distribution, self._config, self._recently_known_models_locked())
        if fresh is not None and contradicted(fresh):
            fresh = None
        if fresh is not None:
            state.committed_index = fresh
            self._known_models[fresh] = self._clock()
        elif state.committed_index is not None and (
            distribution[state.committed_index] < self._config.commitment_release_confidence
            or contradicted(state.committed_index)
        ):
            state.committed_index = None
        return fresh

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
