# Drone identification: evaluation baseline

## Status: not yet measured

There is no labelled evaluation data yet, so there are no baseline numbers.
The only local dataset, `datasets/drone_dataset`, is labelled for detection
only (a single `drone` class). It has no drone-model labels, so it can't
measure identification accuracy.

To record the baseline, label some videos as described below, run the
harness, and replace this section with the report.

### Smoke check (not a measurement)

On 2026-12-08 the zero-shot classifier (OpenCLIP ViT-B-32, `laion2b_s34b_b79k`)
ran offline over the first 46 box crops from `datasets/drone_dataset/train`.
The crops came from two sources (`scene*` and `yoto*`), and their short sides
ranged from 154 to 1555 px (median 358). The predictions were spread across
all eight drone classes plus `unknown`. That is consistent with unstable
per-crop predictions, but without labels it says nothing about accuracy.

## Dataset layout

```text
data/labels.csv                                       video_id,model_id,split
data/drone_crops/<split>/<video_id>/<model_id>/<frame>.jpg
```

- `labels.csv` has one row per video or flight (see `data/labels.example.csv`).
  The harness rejects a `video_id` that is listed twice, a video directory
  stored under a different split from the one in `labels.csv`, and a model
  directory that doesn't match the video's `model_id`.
- **Split by video, never by frame.** Neighbouring frames are near-duplicates,
  so a frame-level split inflates accuracy.
- Use `model_id` values from `_DRONE_CANDIDATES`. Use `unknown` for
  non-target objects (birds, planes, other quadcopters) that should be
  rejected.
- `data/drone_crops/` is git-ignored. `labels.csv` can be committed.

## Building crops

Crops get the same 15 % context padding as the live runtime.

```powershell
# From YOLO-labelled frames; the video id comes from the filename prefix.
python -m scripts.extract_drone_crops yolo `
    --images datasets/drone_dataset/train/images `
    --yolo-labels datasets/drone_dataset/train/labels `
    --video-id-regex "^([A-Za-z]+)"

# From a video file, using the runtime drone detector on every 5th frame.
python -m scripts.extract_drone_crops video --video clip.mp4 --video-id flight01 --every 5
```

## Running the evaluation

```powershell
python -m scripts.eval_drone_id --split test --strategy first vote aggregate --output docs/eval_baseline_run.md
```

The report includes:

- per-crop and per-track accuracy;
- abstention rate and accuracy on the tracks where the classifier didn't abstain;
- per-crop accuracy by crop short side (`<32`, `32-64`, `64-128`, `>128` px);
- per-crop and per-track confusion matrices.

Track strategies:

| Name | Behaviour |
| --- | --- |
| `first` | Classify the first crop only. This is what the original runtime did. |
| `vote` | Majority vote over the per-crop predictions. |
| `aggregate` | The runtime's multi-crop aggregation: a weighted geometric mean of class probabilities. Each crop is weighted by size and sharpness, small crops are skipped, and it stops early once the top class is stable (`AggregationConfig`). |

Each track is one `<split>/<video_id>/<model_id>` directory.
