from __future__ import annotations

import asyncio
import base64
import json
import logging
import os
from collections import OrderedDict
from concurrent.futures import Future, ThreadPoolExecutor
from math import ceil, floor, isfinite
from threading import Lock
from typing import Any, Callable, Iterable, Protocol

import cv2
import requests
from dotenv import load_dotenv
from openai import AsyncOpenAI

LOGGER = logging.getLogger(__name__)

_GOOGLE_VISION_URL = "https://vision.googleapis.com/v1/images:annotate"
_GOOGLE_SEARCH_URL = "https://customsearch.googleapis.com/customsearch/v1"
_DEFAULT_OPENAI_BASE_URL = "https://128.171.10.83:9443/v1"
_DEFAULT_AGENT_MODEL = "gpt-oss-120b"
_MIN_IDENTIFICATION_CONFIDENCE = 0.3
_MIN_CROP_DIMENSION = 32
_MIN_TRACK_OBSERVATIONS = 3
_MAX_SEARCH_RESULTS = 5
_MAX_RETAINED_OBSERVATION_CROPS = 32
_MAX_CROP_SIDE_PIXELS = 640
_MAX_CACHED_MODELS = 128
_GENERIC_MODEL_LABELS = {
    "drone",
    "Syma W5 drone",
    "quadcopter",
    "quad copter",
    "uav",
    "uas",
    "multicopter",
    "unmanned aerial vehicle",
    "unmanned aerial system",
    "camera drone",
    "fpv drone",
    "racing drone",
    "consumer drone",
    "toy drone",
}


class DroneIdentificationModel(Protocol):
    def identify(self, image_crop: Any) -> dict[str, Any]: ...


class ReverseImageSearchProvider(Protocol):
    def search(self, image_bytes: bytes) -> dict[str, Any]: ...


class ProductSearchProvider(Protocol):
    def search(self, query: str) -> list[dict[str, str]]: ...


class ProductReasoningAgent(Protocol):
    def identify(
        self,
        reverse_matches: dict[str, Any],
        product_sources: list[dict[str, str]],
        *,
        resolved_product: dict[str, str] | None = None,
    ) -> dict[str, Any]: ...


class GoogleVisionReverseImageSearch:
    def search(self, image_bytes: bytes) -> dict[str, Any]:
        load_dotenv()
        api_key = os.getenv("GOOGLE_API_KEY", "").strip()
        if not api_key:
            raise RuntimeError("GOOGLE_API_KEY is required for drone reverse-image search")

        try:
            response = requests.post(
                _GOOGLE_VISION_URL,
                params={"key": api_key},
                json={
                    "requests": [
                        {
                            "image": {"content": base64.b64encode(image_bytes).decode("ascii")},
                            "features": [{"type": "WEB_DETECTION", "maxResults": _MAX_SEARCH_RESULTS}],
                        }
                    ]
                },
                timeout=8.0,
            )
        except requests.RequestException:
            raise RuntimeError("Google Vision reverse-image search request failed") from None
        if not response.ok:
            raise RuntimeError(f"Google Vision reverse-image search failed (HTTP {response.status_code})")
        payload = response.json()
        if not isinstance(payload, dict) or payload.get("error"):
            raise RuntimeError("Google Vision reverse-image search returned an invalid response")
        responses = payload.get("responses")
        if not isinstance(responses, list) or not responses or not isinstance(responses[0], dict):
            return {"entities": [], "best_guess_labels": [], "pages": []}

        web_detection = responses[0].get("webDetection")
        if not isinstance(web_detection, dict):
            return {"entities": [], "best_guess_labels": [], "pages": []}

        entities = []
        for entity in web_detection.get("webEntities", []):
            if not isinstance(entity, dict):
                continue
            description = entity.get("description")
            score = entity.get("score")
            if isinstance(description, str) and description.strip():
                entities.append({
                    "description": description.strip(),
                    "score": float(score) if isinstance(score, (int, float)) else None,
                })

        best_guess_labels = [
            label["label"].strip()
            for label in web_detection.get("bestGuessLabels", [])
            if isinstance(label, dict)
            and isinstance(label.get("label"), str)
            and label["label"].strip()
        ]

        pages = []
        for page in web_detection.get("pagesWithMatchingImages", []):
            if not isinstance(page, dict):
                continue
            url = page.get("url")
            if isinstance(url, str) and url.startswith(("https://", "http://")):
                pages.append({
                    "title": str(page.get("pageTitle", "")).strip(),
                    "url": url,
                })
        return {
            "entities": entities[:_MAX_SEARCH_RESULTS],
            "best_guess_labels": best_guess_labels[:_MAX_SEARCH_RESULTS],
            "pages": pages[:_MAX_SEARCH_RESULTS],
        }


class GoogleProductSearch:
    def search(self, query: str) -> list[dict[str, str]]:
        load_dotenv()
        api_key = os.getenv("GOOGLE_API_KEY", "").strip()
        search_engine_id = os.getenv("GOOGLE_CSE_ID", "").strip()
        if not api_key or not search_engine_id or not query:
            return []

        try:
            response = requests.get(
                _GOOGLE_SEARCH_URL,
                params={
                    "key": api_key,
                    "cx": search_engine_id,
                    "q": query,
                    "num": _MAX_SEARCH_RESULTS,
                },
                timeout=8.0,
            )
        except requests.RequestException:
            raise RuntimeError("Google product search request failed") from None
        if not response.ok:
            raise RuntimeError(f"Google product search failed (HTTP {response.status_code})")
        payload = response.json()
        if not isinstance(payload, dict) or payload.get("error"):
            raise RuntimeError("Google product search returned an invalid response")

        results = []
        for item in payload.get("items", []):
            if not isinstance(item, dict):
                continue
            url = item.get("link")
            if not isinstance(url, str) or not url.startswith(("https://", "http://")):
                continue
            results.append({
                "title": str(item.get("title", "")).strip(),
                "url": url,
                "snippet": str(item.get("snippet", "")).strip(),
            })
        return results[:_MAX_SEARCH_RESULTS]


class DroneProductReasoningAgent:
    def identify(
        self,
        reverse_matches: dict[str, Any],
        product_sources: list[dict[str, str]],
        *,
        resolved_product: dict[str, str] | None = None,
    ) -> dict[str, Any]:
        load_dotenv()
        api_key = os.getenv("OPENROUTER_API_KEY", "").strip()
        if not api_key:
            raise RuntimeError("OPENROUTER_API_KEY is required for drone product reasoning")

        async def request_reasoning() -> dict[str, Any]:
            client = AsyncOpenAI(
                base_url=os.getenv("OPENAI_BASE_URL", _DEFAULT_OPENAI_BASE_URL),
                api_key=api_key,
                timeout=8.0,
                max_retries=0,
            )
            async with client:
                response = await client.chat.completions.create(
                    model=os.getenv("DRONE_IDENTIFICATION_AGENT_MODEL", _DEFAULT_AGENT_MODEL),
                    messages=[
                        {
                            "role": "system",
                            "content": (
                                "You are a product-identification agent. Identify the specific drone "
                                "manufacturer and product model from the image-search matches and search "
                                "results. A category such as 'drone', 'quadcopter', 'UAV', or 'camera drone' "
                                "is not a model. Prefer exact manufacturer/model names found in matched-page "
                                "titles or search results; do not copy the detector class as the product. "
                                "Always provide the most specific visually supported product_type, such as "
                                "'camera quadcopter', 'FPV racing quadcopter', or 'agricultural multirotor', "
                                "even when the exact manufacturer or model is unknown. Do not use only "
                                "'drone' as the product_type. Return 'Unidentified drone' when there is no "
                                "product-specific evidence. "
                                "Return one JSON object with keys manufacturer, model, product_type, status, "
                                "confidence, dimensions_cm, "
                                "dimension_configuration, dimension_source_url, dimension_evidence. "
                                "Also return dimension_basis (source_reported or model_estimate) and "
                                "dimension_confidence (0..1). "
                                "status must be identified, candidate, or unidentified. confidence must be "
                                "0..1. When resolved_product is absent, focus only on product identification "
                                "and set all dimension fields to null. When it is present, do not change the "
                                "product identity and focus only on sizing it. dimensions_cm must contain "
                                "positive length, width, and height numbers or be null. Use source_reported "
                                "when a supplied source snippet explicitly "
                                "states the dimensions; dimension_evidence must then be an exact quote and "
                                "dimension_source_url must exactly match its URL. If no snippet states sizes, "
                                "you may provide a cautious model_estimate from reliable known product "
                                "information, with dimension_confidence at least 0.6 and a URL from the "
                                "supplied results that supports the model match. Mark it as an estimate; do "
                                "not claim the source states those dimensions. If you cannot estimate "
                                "confidently, return null dimensions. Do not require an official source. "
                                "Return JSON only."
                            ),
                        },
                        {
                            "role": "user",
                            "content": json.dumps(
                                {
                                    "reverse_image_matches": reverse_matches,
                                    "product_specification_search_results": product_sources,
                                    "resolved_product": resolved_product,
                                },
                                ensure_ascii=True,
                            ),
                        },
                    ],
                    max_tokens=384,
                )
            if not response.choices:
                raise RuntimeError("Drone product reasoning returned no response")
            content = response.choices[0].message.content or ""
            try:
                result = json.loads(content)
            except json.JSONDecodeError as error:
                raise RuntimeError("Drone product reasoning returned invalid JSON") from error
            if not isinstance(result, dict):
                raise RuntimeError("Drone product reasoning returned an invalid result")
            return result

        return asyncio.run(request_reasoning())


class DroneIdentifier:
    def __init__(
        self,
        *,
        reverse_image_search: ReverseImageSearchProvider | None = None,
        product_search: ProductSearchProvider | None = None,
        reasoning_agent: ProductReasoningAgent | None = None,
    ) -> None:
        self._reverse_image_search = reverse_image_search or GoogleVisionReverseImageSearch()
        self._product_search = product_search or GoogleProductSearch()
        self._reasoning_agent = reasoning_agent or DroneProductReasoningAgent()
        self._model_cache_lock = Lock()
        self._followup_sources_by_model: OrderedDict[str, list[dict[str, str]]] = OrderedDict()
        self._dimensions_by_model: OrderedDict[str, dict[str, Any]] = OrderedDict()

    def identify(self, image_crop: Any) -> dict[str, Any]:
        if image_crop is None or getattr(image_crop, "ndim", 0) != 3:
            raise ValueError("Drone identification requires a color image crop.")
        if image_crop.shape[0] < _MIN_CROP_DIMENSION or image_crop.shape[1] < _MIN_CROP_DIMENSION:
            raise ValueError("Drone identification requires a crop at least 32 pixels wide and high.")
        if image_crop.shape[2] < 3:
            raise ValueError("Drone identification requires a color image crop.")

        encoded_ok, encoded = cv2.imencode(
            ".jpg",
            image_crop[:, :, :3],
            [int(cv2.IMWRITE_JPEG_QUALITY), 75],
        )
        if not encoded_ok:
            raise RuntimeError("Unable to encode drone crop for reverse-image search")

        reverse_matches = self._reverse_image_search.search(encoded.tobytes())
        entities = reverse_matches.get("entities", [])
        entity_names = [
            item["description"]
            for item in sorted(
                (
                    item
                    for item in entities
                    if isinstance(item, dict)
                    and isinstance(item.get("description"), str)
                    and item["description"].strip()
                ),
                key=lambda item: (
                    float(item.get("score"))
                    if isinstance(item.get("score"), (int, float))
                    else 0.0
                ),
                reverse=True,
            )
        ]
        reverse_pages = reverse_matches.get("pages", [])
        page_sources = [
            {
                "title": item["title"],
                "url": item["url"],
                "snippet": "",
            }
            for item in reverse_pages
            if isinstance(item, dict)
            and isinstance(item.get("title"), str)
            and isinstance(item.get("url"), str)
            and item["url"].startswith(("https://", "http://"))
        ]
        page_titles = [source["title"] for source in page_sources if source["title"]]
        best_guess_labels = reverse_matches.get("best_guess_labels", [])
        best_guess_names = [
            label.strip()
            for label in best_guess_labels
            if isinstance(label, str) and label.strip()
        ]
        query_terms = [
            term
            for term in dict.fromkeys(best_guess_names + entity_names + page_titles)
            if not _is_generic_model_label(term)
        ]
        query = " ".join(query_terms[:5])
        product_sources = self._product_search.search(
            f"{query} drone manufacturer product model identification".strip()
        ) if query else []
        product_sources = _limit_product_sources(page_sources + product_sources)
        result = self._reasoning_agent.identify(reverse_matches, product_sources)
        identification = _validate_product_result(result, product_sources)
        model_key = _model_cache_key(
            identification["manufacturer"],
            identification["model"],
        )
        if identification["dimensions_cm"] is not None:
            self._cache_dimensions(model_key, identification)
            return identification
        if identification["model"] == "Unidentified drone":
            return identification

        cached_dimensions = self._get_cached_dimensions(model_key)
        if cached_dimensions is not None:
            return _with_cached_dimensions(identification, cached_dimensions)

        followup_sources = self._get_followup_sources(
            model_key=model_key,
            manufacturer=identification["manufacturer"],
            model=identification["model"],
        )
        if not followup_sources:
            return identification

        all_sources = _limit_product_sources(product_sources + followup_sources)
        followup_result = self._reasoning_agent.identify(
            reverse_matches,
            all_sources,
            resolved_product={
                "manufacturer": identification["manufacturer"],
                "model": identification["model"],
            },
        )
        followup_identification = _validate_product_result(followup_result, all_sources)
        followup_model_key = _model_cache_key(
            followup_identification["manufacturer"],
            followup_identification["model"],
        )
        if (
            followup_model_key == model_key
            and followup_identification["dimensions_cm"] is not None
        ):
            self._cache_dimensions(model_key, followup_identification)
            return _with_cached_dimensions(identification, followup_identification)
        return identification

    def _get_followup_sources(
        self,
        *,
        model_key: str,
        manufacturer: str,
        model: str,
    ) -> list[dict[str, str]]:
        with self._model_cache_lock:
            cached = self._followup_sources_by_model.get(model_key)
            if cached is not None:
                self._followup_sources_by_model.move_to_end(model_key)
                return list(cached)

            query = f'"{manufacturer}" "{model}" drone dimensions size specifications'
            sources = self._product_search.search(query)
            sources = _limit_product_sources(sources)
            self._followup_sources_by_model[model_key] = sources
            self._trim_model_caches_locked()
            return list(sources)

    def _cache_dimensions(self, model_key: str, identification: dict[str, Any]) -> None:
        dimensions = identification.get("dimensions_cm")
        source_url = identification.get("dimension_source_url")
        if not isinstance(dimensions, dict) or not isinstance(source_url, str):
            return
        cached = {
            "dimensions_cm": dict(dimensions),
            "dimension_configuration": identification.get("dimension_configuration", ""),
            "dimension_source_url": source_url,
            "dimension_basis": identification.get("dimension_basis"),
            "dimension_confidence": identification.get("dimension_confidence"),
        }
        with self._model_cache_lock:
            self._dimensions_by_model[model_key] = cached
            self._dimensions_by_model.move_to_end(model_key)
            self._trim_model_caches_locked()

    def _get_cached_dimensions(self, model_key: str) -> dict[str, Any] | None:
        with self._model_cache_lock:
            cached = self._dimensions_by_model.get(model_key)
            if cached is None:
                return None
            self._dimensions_by_model.move_to_end(model_key)
            return {
                **cached,
                "dimensions_cm": dict(cached["dimensions_cm"]),
            }

    def _trim_model_caches_locked(self) -> None:
        while len(self._followup_sources_by_model) > _MAX_CACHED_MODELS:
            self._followup_sources_by_model.popitem(last=False)
        while len(self._dimensions_by_model) > _MAX_CACHED_MODELS:
            self._dimensions_by_model.popitem(last=False)


def _model_cache_key(manufacturer: str, model: str) -> str:
    return f"{manufacturer.strip().casefold()}|{model.strip().casefold()}"


def _is_generic_model_label(value: str) -> bool:
    return " ".join(value.casefold().split()) in _GENERIC_MODEL_LABELS


def _limit_product_sources(
    sources: list[dict[str, str]],
) -> list[dict[str, str]]:
    limited: list[dict[str, str]] = []
    seen_urls: set[str] = set()
    for source in sources:
        url = source.get("url")
        if (
            not isinstance(url, str)
            or not url.startswith(("https://", "http://"))
            or url in seen_urls
        ):
            continue
        seen_urls.add(url)
        limited.append({
            "title": source.get("title", ""),
            "url": url,
            "snippet": source.get("snippet", ""),
        })
        if len(limited) >= _MAX_SEARCH_RESULTS * 2:
            break
    return limited


def _with_cached_dimensions(
    identification: dict[str, Any],
    cached_dimensions: dict[str, Any],
) -> dict[str, Any]:
    result = dict(identification)
    result.update(cached_dimensions)
    return result


def _validate_product_result(
    result: dict[str, Any],
    product_sources: list[dict[str, str]],
) -> dict[str, Any]:
    manufacturer = result.get("manufacturer")
    model = result.get("model")
    product_type = result.get("product_type")
    manufacturer = manufacturer.strip() if isinstance(manufacturer, str) else ""
    model = model.strip() if isinstance(model, str) else ""
    product_type = product_type.strip() if isinstance(product_type, str) else ""
    confidence = result.get("confidence")
    if not isinstance(confidence, (int, float)) or not isfinite(float(confidence)):
        confidence = 0.0
    confidence = min(1.0, max(0.0, float(confidence)))

    status = result.get("status")
    if status not in {"identified", "candidate", "unidentified"}:
        status = "candidate" if model else "unidentified"
    if not model:
        model = "Unidentified drone"
        manufacturer = ""
        status = "unidentified"
    elif _is_generic_model_label(model):
        model = "Unidentified drone"
        status = "candidate" if manufacturer or product_type else "unidentified"
    elif confidence < _MIN_IDENTIFICATION_CONFIDENCE and status == "identified":
        status = "candidate"

    dimensions: dict[str, float] | None = None
    dimension_source_url = result.get("dimension_source_url")
    dimension_evidence = result.get("dimension_evidence")
    dimension_basis = result.get("dimension_basis")
    dimension_confidence = result.get("dimension_confidence")
    if not isinstance(dimension_confidence, (int, float)) or not isfinite(
        float(dimension_confidence)
    ):
        dimension_confidence = 0.0
    dimension_confidence = min(1.0, max(0.0, float(dimension_confidence)))
    raw_dimensions = result.get("dimensions_cm")
    source_by_url = {
        source["url"]: source
        for source in product_sources
        if isinstance(source, dict) and isinstance(source.get("url"), str)
    }
    if (
        model != "Unidentified drone"
        and isinstance(raw_dimensions, dict)
        and isinstance(dimension_source_url, str)
        and dimension_source_url in source_by_url
        and isinstance(dimension_evidence, str)
        and dimension_evidence.strip()
        and dimension_evidence.casefold()
        in source_by_url[dimension_source_url].get("snippet", "").casefold()
        or (
            model != "Unidentified drone"
            and isinstance(raw_dimensions, dict)
            and isinstance(dimension_source_url, str)
            and dimension_source_url in source_by_url
            and dimension_basis == "model_estimate"
            and dimension_confidence >= 0.6
            and model.casefold()
            in " ".join(
                (
                    source_by_url[dimension_source_url].get("title", ""),
                    source_by_url[dimension_source_url].get("snippet", ""),
                )
            ).casefold()
        )
    ):
        try:
            values = {
                key: float(raw_dimensions[key])
                for key in ("length", "width", "height")
            }
        except (KeyError, TypeError, ValueError):
            values = {}
        if values and all(isfinite(value) and value > 0 for value in values.values()):
            dimensions = values

    return {
        "manufacturer": manufacturer,
        "model": model,
        "drone_label": model,
        "product_type": product_type,
        "status": status,
        "confidence": confidence,
        "dimensions_cm": dimensions,
        "dimension_configuration": (
            str(result.get("dimension_configuration", "")).strip()
            if dimensions is not None
            else ""
        ),
        "dimension_source_url": dimension_source_url if dimensions is not None else None,
        "dimension_basis": dimension_basis if dimensions is not None else None,
        "dimension_confidence": dimension_confidence if dimensions is not None else None,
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
    return frame[y1:y2, x1:x2].copy()


class AsyncDroneIdentificationRuntime:
    def __init__(
        self,
        *,
        identifier_factory: Callable[[], DroneIdentificationModel] = DroneIdentifier,
        max_pending_tasks: int = 2,
        max_cached_tracks: int = 1024,
        minimum_track_observations: int = _MIN_TRACK_OBSERVATIONS,
    ) -> None:
        self._identifier_factory = identifier_factory
        self._identifier: DroneIdentificationModel | None = None
        self._executor = ThreadPoolExecutor(
            max_workers=1,
            thread_name_prefix="drone-identification",
        )
        self._max_pending_tasks = max(1, int(max_pending_tasks))
        self._max_cached_tracks = max(1, int(max_cached_tracks))
        self._minimum_track_observations = max(1, int(minimum_track_observations))
        self._pending: dict[str, Future[dict[str, Any]]] = {}
        self._attempted_track_ids: OrderedDict[str, None] = OrderedDict()
        self._observations_by_track: OrderedDict[str, tuple[int, int, Any]] = OrderedDict()
        self._results_by_track: OrderedDict[str, dict[str, Any]] = OrderedDict()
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
                if self._closed or track_id in self._attempted_track_ids:
                    continue

            crop = _crop_detection(frame, getattr(detection, "pixel_bbox", None))
            if crop is None or crop.shape[0] < _MIN_CROP_DIMENSION or crop.shape[1] < _MIN_CROP_DIMENSION:
                continue
            crop_quality = int(crop.shape[0] * crop.shape[1])
            longest_side = max(crop.shape[:2])
            if longest_side > _MAX_CROP_SIDE_PIXELS:
                scale = _MAX_CROP_SIDE_PIXELS / longest_side
                crop = cv2.resize(
                    crop,
                    (max(1, round(crop.shape[1] * scale)), max(1, round(crop.shape[0] * scale))),
                    interpolation=cv2.INTER_AREA,
                )

            with self._lock:
                if self._closed or track_id in self._attempted_track_ids:
                    continue
                previous = self._observations_by_track.get(track_id)
                observation_count = previous[0] + 1 if previous is not None else 1
                best_crop = crop if previous is None or crop_quality > previous[1] else previous[2]
                best_quality = max(crop_quality, previous[1]) if previous is not None else crop_quality
                self._observations_by_track[track_id] = (
                    observation_count,
                    best_quality,
                    best_crop,
                )
                self._observations_by_track.move_to_end(track_id)
                self._prune_cache_locked()

                if (
                    observation_count < self._minimum_track_observations
                    or len(self._pending) >= self._max_pending_tasks
                ):
                    continue
                self._attempted_track_ids[track_id] = None
                self._observations_by_track.pop(track_id, None)
                self._pending[track_id] = self._executor.submit(self._identify_crop, best_crop)
                self._prune_cache_locked()

    def labels_snapshot(self) -> dict[str, dict[str, Any]]:
        self._collect_completed()
        with self._lock:
            return {track_id: dict(result) for track_id, result in self._results_by_track.items()}

    def shutdown(self) -> None:
        with self._lock:
            if self._closed:
                return
            self._closed = True
        self._executor.shutdown(wait=False, cancel_futures=True)

    def _identify_crop(self, crop: Any) -> dict[str, Any]:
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
                    result = future.result()
                except Exception:
                    LOGGER.exception("Drone identification failed for track %s", track_id)
                    continue

                if not isinstance(result, dict):
                    LOGGER.error("Drone identification returned an invalid result for track %s", track_id)
                    continue
                model = result.get("model")
                if not isinstance(model, str) or not model.strip():
                    LOGGER.error("Drone identification returned no model for track %s", track_id)
                    continue

                self._results_by_track[track_id] = result
                self._results_by_track.move_to_end(track_id)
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
            self._results_by_track.pop(oldest_track_id, None)
        while len(self._observations_by_track) > self._max_cached_tracks:
            self._observations_by_track.popitem(last=False)
        while len(self._observations_by_track) > _MAX_RETAINED_OBSERVATION_CROPS:
            self._observations_by_track.popitem(last=False)
