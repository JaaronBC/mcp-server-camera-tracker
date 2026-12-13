# Partner identification evaluation baseline

This document preserves the partner's offline evaluation context in an isolated,
non-operational integration area.

## Status

No labelled baseline is recorded in this integration checkpoint.

## Dataset layout

```text
data/partner_identification/labels.csv
data/partner_identification/drone_crops/<split>/<video_id>/<model_id>/<frame>.jpg
```

## Offline crop building

```zsh
python -m scripts.partner_extract_drone_crops yolo \
  --images datasets/drone_dataset/train/images \
  --yolo-labels datasets/drone_dataset/train/labels \
  --video-id-regex "^([A-Za-z]+)"

python -m scripts.partner_extract_drone_crops video \
  --video clip.mp4 \
  --video-id flight01 \
  --every 5
```

## Offline evaluation

```zsh
python -m scripts.partner_eval_drone_id \
  --split test \
  --strategy first vote aggregate \
  --output docs/experiments/partner_identification_eval.md
```

Optional abstention sweep:

```zsh
python -m scripts.partner_eval_drone_id --split val --strategy aggregate --sweep
```
