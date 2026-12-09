"""Evaluate drone-model identification on held-out, video-level splits.

Dataset layout (see docs/eval_baseline.md):

    data/labels.csv                                   video_id,model_id,split
    data/drone_crops/<split>/<video_id>/<model_id>/<frame>.jpg

Each <split>/<video_id>/<model_id> directory is treated as one track. Splits are
assigned per video in labels.csv, so frames from one video can never appear in
two splits.

Usage:

    python -m scripts.eval_drone_id --split test --strategy first vote aggregate
    python -m scripts.eval_drone_id --split test --output docs/eval_baseline_run.md
"""

from __future__ import annotations

import argparse
import csv
import sys
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Iterable, Mapping, Sequence

UNKNOWN = "unknown"
IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png"}
SIZE_BUCKETS: tuple[tuple[str, int, float], ...] = (
    ("<32", 0, 32),
    ("32-64", 32, 64),
    ("64-128", 64, 128),
    (">128", 128, float("inf")),
)


@dataclass(frozen=True)
class EvalTrack:
    split: str
    video_id: str
    model_id: str
    crop_paths: tuple[Path, ...]


@dataclass(frozen=True)
class CropOutput:
    """One classifier output for one crop.

    `prediction` is a model_id or UNKNOWN. `scores` optionally maps every class
    label to a probability, and `weight` is the crop's sample weight; the
    `aggregate` strategy uses both.
    """

    prediction: str
    short_side: int
    scores: Mapping[str, float] | None = None
    weight: float = 1.0


CropClassifier = Callable[[Any], CropOutput]
TrackStrategy = Callable[[Sequence[CropOutput]], str]


@dataclass
class TrackResult:
    track: EvalTrack
    crop_outputs: list[CropOutput]
    predictions: dict[str, str] = field(default_factory=dict)


def load_labels(labels_csv: Path) -> dict[str, tuple[str, str]]:
    """Return {video_id: (model_id, split)} and reject duplicate video ids."""
    labels: dict[str, tuple[str, str]] = {}
    with labels_csv.open(newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        missing = {"video_id", "model_id", "split"} - set(reader.fieldnames or ())
        if missing:
            raise ValueError(f"{labels_csv} is missing columns: {sorted(missing)}")
        for row in reader:
            video_id = row["video_id"].strip()
            if not video_id:
                continue
            if video_id in labels:
                raise ValueError(
                    f"{labels_csv}: video_id {video_id!r} is listed more than once; "
                    "each video must belong to exactly one split"
                )
            labels[video_id] = (row["model_id"].strip(), row["split"].strip())
    return labels


def load_tracks(crops_root: Path, labels_csv: Path, split: str) -> list[EvalTrack]:
    labels = load_labels(labels_csv)
    tracks: list[EvalTrack] = []
    for split_dir in sorted(path for path in crops_root.iterdir() if path.is_dir()):
        for video_dir in sorted(path for path in split_dir.iterdir() if path.is_dir()):
            video_id = video_dir.name
            if video_id not in labels:
                raise ValueError(f"{video_dir} has no row in {labels_csv}")
            expected_model_id, expected_split = labels[video_id]
            if split_dir.name != expected_split:
                raise ValueError(
                    f"{video_dir} is under split {split_dir.name!r} but "
                    f"{labels_csv} assigns it to {expected_split!r}"
                )
            if split_dir.name != split:
                continue
            for model_dir in sorted(path for path in video_dir.iterdir() if path.is_dir()):
                if model_dir.name != expected_model_id:
                    raise ValueError(
                        f"{model_dir} does not match model_id {expected_model_id!r} "
                        f"in {labels_csv}"
                    )
                crop_paths = tuple(
                    sorted(
                        path
                        for path in model_dir.iterdir()
                        if path.suffix.lower() in IMAGE_SUFFIXES
                    )
                )
                if crop_paths:
                    tracks.append(EvalTrack(split, video_id, model_dir.name, crop_paths))
    return tracks


# --- Track strategies -------------------------------------------------------


def first_crop_strategy(outputs: Sequence[CropOutput]) -> str:
    """The original runtime behaviour: classify the first crop only."""
    return outputs[0].prediction if outputs else UNKNOWN


def majority_vote_strategy(outputs: Sequence[CropOutput]) -> str:
    """Majority of per-crop predictions; ties go to the earliest crop."""
    if not outputs:
        return UNKNOWN
    counts = Counter(output.prediction for output in outputs)
    best_count = max(counts.values())
    for output in outputs:
        if counts[output.prediction] == best_count:
            return output.prediction
    return UNKNOWN


def aggregate_strategy(outputs: Sequence[CropOutput], config: Any = None) -> str:
    """The runtime's multi-crop aggregation and abstention (agents.drone_identification).

    Crops are taken in order, like the runtime: small crops are skipped, and
    sampling stops once a confident decision is stable or the sample limit is
    reached. Returns UNKNOWN when the runtime would abstain. Crops on disk are
    assumed to be sampled already, so the frame interval isn't applied.
    """
    from agents.drone_identification import AggregationConfig, ScoreAggregator, decide

    config = config or AggregationConfig()
    usable = [
        output
        for output in outputs
        if output.scores is not None and output.short_side >= config.min_crop_px
    ]
    if not usable:
        return UNKNOWN
    labels = sorted({label for output in usable for label in output.scores})
    aggregator = ScoreAggregator(len(labels), getattr(config, "probability_floor", 0.0))
    for output in usable[: config.max_samples_per_track]:
        aggregator.add([output.scores.get(label, 0.0) for label in labels], output.weight)
        if (
            aggregator.stable_count >= config.stable_samples
            and decide(aggregator.distribution(), config) is not None
        ):
            break
    index = decide(aggregator.distribution(), config)
    return UNKNOWN if index is None else labels[index]


TRACK_STRATEGIES: dict[str, TrackStrategy] = {
    "first": first_crop_strategy,
    "vote": majority_vote_strategy,
    "aggregate": aggregate_strategy,
}


# --- Evaluation -------------------------------------------------------------


def size_bucket(short_side: int) -> str:
    for name, low, high in SIZE_BUCKETS:
        if low <= short_side < high:
            return name
    return SIZE_BUCKETS[-1][0]


def evaluate(
    tracks: Iterable[EvalTrack],
    classify_crop: CropClassifier,
    strategies: Mapping[str, TrackStrategy],
    load_image: Callable[[Path], Any],
) -> list[TrackResult]:
    results: list[TrackResult] = []
    for track in tracks:
        outputs = [classify_crop(load_image(path)) for path in track.crop_paths]
        result = TrackResult(track, outputs)
        for name, strategy in strategies.items():
            result.predictions[name] = strategy(outputs)
        results.append(result)
    return results


def _ratio(numerator: int, denominator: int) -> float | None:
    return numerator / denominator if denominator else None


def compute_metrics(results: Sequence[TrackResult], strategy: str) -> dict[str, Any]:
    crop_pairs = [
        (result.track.model_id, output)
        for result in results
        for output in result.crop_outputs
    ]
    crop_correct = sum(truth == output.prediction for truth, output in crop_pairs)

    by_bucket: dict[str, list[int]] = {name: [0, 0] for name, _, _ in SIZE_BUCKETS}
    for truth, output in crop_pairs:
        bucket = by_bucket[size_bucket(output.short_side)]
        bucket[0] += int(truth == output.prediction)
        bucket[1] += 1

    track_pairs = [(result.track.model_id, result.predictions[strategy]) for result in results]
    track_correct = sum(truth == prediction for truth, prediction in track_pairs)
    # Abstaining only counts on tracks whose truth is a real drone model.
    answerable = [(truth, pred) for truth, pred in track_pairs if truth != UNKNOWN]
    abstained = sum(pred == UNKNOWN for _, pred in answerable)
    committed = [(truth, pred) for truth, pred in answerable if pred != UNKNOWN]

    return {
        "strategy": strategy,
        "crops": len(crop_pairs),
        "tracks": len(track_pairs),
        "crop_accuracy": _ratio(crop_correct, len(crop_pairs)),
        "track_accuracy": _ratio(track_correct, len(track_pairs)),
        "abstention_rate": _ratio(abstained, len(answerable)),
        "committed_accuracy": _ratio(
            sum(truth == pred for truth, pred in committed), len(committed)
        ),
        "crop_accuracy_by_size": {
            name: (_ratio(correct, total), total)
            for name, (correct, total) in by_bucket.items()
        },
        "track_confusion": Counter(track_pairs),
        "crop_confusion": Counter((truth, output.prediction) for truth, output in crop_pairs),
    }


DEFAULT_SWEEP_CONFIDENCES = (0.0, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8)
DEFAULT_SWEEP_MARGINS = (0.0, 0.1, 0.2, 0.3)


def sweep_thresholds(
    results: Sequence[TrackResult],
    confidences: Sequence[float] = DEFAULT_SWEEP_CONFIDENCES,
    margins: Sequence[float] = DEFAULT_SWEEP_MARGINS,
) -> list[dict[str, Any]]:
    """Aggregate-strategy metrics for each (min_confidence, min_margin) pair.

    Tune on a validation split, then report the chosen pair on the test split.
    """
    from dataclasses import replace

    from agents.drone_identification import AggregationConfig

    base = AggregationConfig()
    rows = []
    for min_confidence in confidences:
        for min_margin in margins:
            config = replace(base, min_confidence=min_confidence, min_margin=min_margin)
            swept = [
                TrackResult(
                    result.track,
                    result.crop_outputs,
                    {"aggregate": aggregate_strategy(result.crop_outputs, config)},
                )
                for result in results
            ]
            metrics = compute_metrics(swept, "aggregate")
            rows.append({"min_confidence": min_confidence, "min_margin": min_margin, **metrics})
    return rows


def format_sweep(rows: Sequence[Mapping[str, Any]]) -> str:
    lines = [
        "## Abstention threshold sweep (aggregate)",
        "",
        "| min_confidence | min_margin | Per-track acc. | Abstention | Acc. when not abstaining |",
        "| ---: | ---: | ---: | ---: | ---: |",
    ]
    for row in rows:
        lines.append(
            f"| {row['min_confidence']:.2f} | {row['min_margin']:.2f} | "
            f"{_format_ratio(row['track_accuracy'])} | {_format_ratio(row['abstention_rate'])} | "
            f"{_format_ratio(row['committed_accuracy'])} |"
        )
    lines.append("")
    return "\n".join(lines)


def _format_ratio(value: float | None) -> str:
    return "n/a" if value is None else f"{value:.1%}"


def _format_confusion(confusion: Counter) -> list[str]:
    truths = sorted({truth for truth, _ in confusion}, key=lambda label: (label == UNKNOWN, label))
    predictions = sorted(
        {pred for _, pred in confusion} | set(truths),
        key=lambda label: (label == UNKNOWN, label),
    )
    lines = [
        "| truth \\ predicted | " + " | ".join(predictions) + " |",
        "| --- | " + " | ".join("---:" for _ in predictions) + " |",
    ]
    for truth in truths:
        cells = [str(confusion.get((truth, pred), 0)) for pred in predictions]
        lines.append(f"| {truth} | " + " | ".join(cells) + " |")
    return lines


def format_report(metrics_list: Sequence[Mapping[str, Any]], title: str) -> str:
    lines = [f"# {title}", ""]
    if not metrics_list:
        return "\n".join(lines + ["No strategies evaluated.", ""])

    first = metrics_list[0]
    lines += [
        f"{first['tracks']} tracks, {first['crops']} crops.",
        "",
        "| Strategy | Per-crop acc. | Per-track acc. | Abstention | Acc. when not abstaining |",
        "| --- | ---: | ---: | ---: | ---: |",
    ]
    for metrics in metrics_list:
        lines.append(
            f"| {metrics['strategy']} | {_format_ratio(metrics['crop_accuracy'])} | "
            f"{_format_ratio(metrics['track_accuracy'])} | "
            f"{_format_ratio(metrics['abstention_rate'])} | "
            f"{_format_ratio(metrics['committed_accuracy'])} |"
        )

    lines += ["", "## Per-crop accuracy by crop short side", "", "| Short side (px) | Accuracy | Crops |", "| --- | ---: | ---: |"]
    for name, (accuracy, total) in first["crop_accuracy_by_size"].items():
        lines.append(f"| {name} | {_format_ratio(accuracy)} | {total} |")

    lines += ["", "## Per-crop confusion matrix", ""]
    lines += _format_confusion(first["crop_confusion"])
    for metrics in metrics_list:
        lines += ["", f"## Per-track confusion matrix ({metrics['strategy']})", ""]
        lines += _format_confusion(metrics["track_confusion"])
    lines.append("")
    return "\n".join(lines)


# --- CLI --------------------------------------------------------------------


def _load_bgr_image(path: Path) -> Any:
    import cv2

    image = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError(f"Could not read image {path}")
    return image


def build_zero_shot_classifier(
    image_weight: float | None = None,
    backbone: str | None = None,
) -> CropClassifier:
    """Wrap the runtime's DroneIdentifier (downloads CLIP weights on first use).

    `image_weight` overrides how much the reference-image classifier counts
    (0 = text prompts only); `backbone` picks the CLIP preset (default:
    $DRONE_ID_BACKBONE or auto).
    """
    from agents.drone_identification import (
        DEFAULT_IMAGE_WEIGHT,
        AggregationConfig,
        DroneIdentifier,
        crop_sample_weight,
    )

    identifier = DroneIdentifier(
        backbone=backbone,
        image_weight=DEFAULT_IMAGE_WEIGHT if image_weight is None else image_weight,
    )
    labels = [candidate.model_id or UNKNOWN for candidate in identifier.drone_candidates]
    weight_config = AggregationConfig()

    def classify(crop: Any) -> CropOutput:
        scores = identifier.class_scores(crop)
        return CropOutput(
            prediction=labels[int(scores.argmax())],
            short_side=int(min(crop.shape[:2])),
            scores=dict(zip(labels, (float(score) for score in scores))),
            weight=crop_sample_weight(crop, weight_config),
        )

    return classify


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--crops-root", type=Path, default=Path("data/drone_crops"))
    parser.add_argument("--labels", type=Path, default=Path("data/labels.csv"))
    parser.add_argument("--split", default="test")
    parser.add_argument(
        "--strategy",
        nargs="+",
        default=["first", "vote", "aggregate"],
        choices=sorted(TRACK_STRATEGIES),
    )
    parser.add_argument("--title", default="Drone identification evaluation")
    parser.add_argument("--output", type=Path, help="Also write the report to this file")
    parser.add_argument(
        "--sweep",
        action="store_true",
        help="Also tabulate abstention thresholds for the aggregate strategy",
    )
    parser.add_argument(
        "--image-weight",
        type=float,
        help="Weight of the reference-image classifier (0 = text prompts only; default from the runtime)",
    )
    parser.add_argument(
        "--backbone",
        choices=["auto", "fast", "balanced", "accurate"],
        help="CLIP backbone preset (default: $DRONE_ID_BACKBONE or auto)",
    )
    args = parser.parse_args(argv)

    tracks = load_tracks(args.crops_root, args.labels, args.split)
    if not tracks:
        print(f"No tracks found for split {args.split!r} under {args.crops_root}", file=sys.stderr)
        return 1

    strategies = {name: TRACK_STRATEGIES[name] for name in args.strategy}
    results = evaluate(tracks, build_zero_shot_classifier(args.image_weight, args.backbone), strategies, _load_bgr_image)
    report = format_report(
        [compute_metrics(results, name) for name in strategies],
        f"{args.title} (split: {args.split})",
    )
    if args.sweep:
        report += "\n" + format_sweep(sweep_thresholds(results))
    print(report)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(report, encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
