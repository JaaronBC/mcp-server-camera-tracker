"""Cut drone crops into the evaluation layout used by scripts/eval_drone_id.py.

Every video must first have a row in labels.csv (video_id,model_id,split).
Crops are written to <out>/<split>/<video_id>/<model_id>/<frame>.jpg and use the
same padding as the live runtime (agents.drone_identification._crop_detection).

From a YOLO-format dataset (one box file per image), with the video id taken
from the image filename:

    python -m scripts.extract_drone_crops yolo \
        --images datasets/drone_dataset/train/images \
        --yolo-labels datasets/drone_dataset/train/labels \
        --video-id-regex "^([A-Za-z]+)"

From a video file, running the drone detector and keeping its most confident
box every N frames:

    python -m scripts.extract_drone_crops video --video clip.mp4 --video-id flight01 --every 5
"""

from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Iterator, Sequence

from scripts.eval_drone_id import IMAGE_SUFFIXES, load_labels


def _crop(frame: Any, x1: float, y1: float, x2: float, y2: float) -> Any | None:
    from agents.drone_identification import _crop_detection

    return _crop_detection(frame, SimpleNamespace(x1=x1, y1=y1, x2=x2, y2=y2))


def yolo_boxes_to_pixels(
    label_text: str, width: int, height: int
) -> list[tuple[float, float, float, float]]:
    """Convert YOLO `class cx cy w h` lines (normalised) to pixel x1,y1,x2,y2."""
    boxes = []
    for line in label_text.splitlines():
        parts = line.split()
        if len(parts) < 5:
            continue
        cx, cy, bw, bh = (float(value) for value in parts[1:5])
        boxes.append(
            (
                (cx - bw / 2) * width,
                (cy - bh / 2) * height,
                (cx + bw / 2) * width,
                (cy + bh / 2) * height,
            )
        )
    return boxes


def _write_crop(out_root: Path, split: str, video_id: str, model_id: str, name: str, crop: Any) -> None:
    import cv2

    target = out_root / split / video_id / model_id / f"{name}.jpg"
    target.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(target), crop)


def extract_from_yolo(
    images_dir: Path,
    yolo_labels_dir: Path,
    labels: dict[str, tuple[str, str]],
    video_id_regex: str,
    out_root: Path,
) -> tuple[int, set[str]]:
    import cv2

    pattern = re.compile(video_id_regex)
    written = 0
    unlabelled_videos: set[str] = set()
    for image_path in sorted(images_dir.iterdir()):
        if image_path.suffix.lower() not in IMAGE_SUFFIXES:
            continue
        match = pattern.search(image_path.stem)
        if match is None:
            continue
        video_id = match.group(1)
        if video_id not in labels:
            unlabelled_videos.add(video_id)
            continue
        label_path = yolo_labels_dir / f"{image_path.stem}.txt"
        if not label_path.exists():
            continue
        frame = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
        if frame is None:
            continue
        model_id, split = labels[video_id]
        height, width = frame.shape[:2]
        boxes = yolo_boxes_to_pixels(label_path.read_text(encoding="utf-8"), width, height)
        for index, box in enumerate(boxes):
            crop = _crop(frame, *box)
            if crop is not None:
                _write_crop(out_root, split, video_id, model_id, f"{image_path.stem}_{index}", crop)
                written += 1
    return written, unlabelled_videos


def _iter_video_frames(video_path: Path, every: int) -> Iterator[tuple[int, Any]]:
    import cv2

    capture = cv2.VideoCapture(str(video_path))
    try:
        index = 0
        while True:
            ok, frame = capture.read()
            if not ok:
                return
            if index % every == 0:
                yield index, frame
            index += 1
    finally:
        capture.release()


def extract_from_video(
    video_path: Path,
    video_id: str,
    labels: dict[str, tuple[str, str]],
    out_root: Path,
    every: int,
    detector_path: str,
    conf: float,
) -> int:
    from ultralytics import YOLO

    model_id, split = labels[video_id]
    detector = YOLO(detector_path)
    written = 0
    for frame_index, frame in _iter_video_frames(video_path, max(1, every)):
        result = detector.predict(frame, conf=conf, imgsz=640, verbose=False)[0]
        if result.boxes is None or len(result.boxes) == 0:
            continue
        best = int(result.boxes.conf.argmax().item())
        x1, y1, x2, y2 = (float(value) for value in result.boxes.xyxy[best].tolist())
        crop = _crop(frame, x1, y1, x2, y2)
        if crop is not None:
            _write_crop(out_root, split, video_id, model_id, f"{frame_index:06d}", crop)
            written += 1
    return written


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--labels", type=Path, default=Path("data/labels.csv"))
    parser.add_argument("--out", type=Path, default=Path("data/drone_crops"))
    sources = parser.add_subparsers(dest="source", required=True)

    yolo = sources.add_parser("yolo", help="Crop boxes from a YOLO-format dataset")
    yolo.add_argument("--images", type=Path, required=True)
    yolo.add_argument("--yolo-labels", type=Path, required=True)
    yolo.add_argument(
        "--video-id-regex",
        default=r"^([A-Za-z]+)",
        help="Regex whose first group extracts the video id from an image filename",
    )

    video = sources.add_parser("video", help="Detect and crop drones in a video file")
    video.add_argument("--video", type=Path, required=True)
    video.add_argument("--video-id", required=True)
    video.add_argument("--every", type=int, default=5, help="Use every Nth frame")
    video.add_argument("--conf", type=float, default=0.1)
    video.add_argument("--detector", default=None, help="YOLO checkpoint (default: runtime model)")

    args = parser.parse_args(argv)
    labels = load_labels(args.labels)

    if args.source == "yolo":
        written, unlabelled = extract_from_yolo(
            args.images, args.yolo_labels, labels, args.video_id_regex, args.out
        )
        if unlabelled:
            print(
                f"Skipped videos with no row in {args.labels}: {', '.join(sorted(unlabelled))}",
                file=sys.stderr,
            )
    else:
        if args.video_id not in labels:
            print(f"{args.video_id!r} has no row in {args.labels}", file=sys.stderr)
            return 1
        detector = args.detector
        if detector is None:
            from agents.dashboard.tracking_loop import resolve_model_path

            detector = resolve_model_path()
        written = extract_from_video(
            args.video, args.video_id, labels, args.out, args.every, detector, args.conf
        )

    print(f"Wrote {written} crops to {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
