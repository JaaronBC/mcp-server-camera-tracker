# Reference images (few-shot gallery for OpenCLIP)

These images are used to improve the classifier. They are separate from the
evaluation set (`data/partner_identification/labels.csv` +
`data/partner_identification/drone_crops/`), which only measures it.

## Layout

```text
data/partner_identification/reference/
  manifest.csv                     one row per image (copy manifest.example.csv)
  images/<model_id>/<file>.jpg     the images
```

`<model_id>` must be a `model_id` from `_DRONE_CANDIDATES` in
`src/camera_tracker/research/partner_identification/drone_identification.py`.
Use `unknown` for negatives if you train a reject class.

## manifest.csv columns

| Column       | Required | Meaning                                                          |
| ------------ | -------- | ---------------------------------------------------------------- |
| `image_path` | yes      | Path relative to `data/partner_identification/reference/images/` |
| `model_id`   | yes      | Must match the folder name                                       |
| `view`       | yes      | `front`, `side`, `top`, `below`, `three_quarter`                 |
| `background` | yes      | `sky`, `ground`, `studio`, `indoor`                              |
| `in_flight`  | yes      | `true` if photographed flying / unfolded                         |
| `source`     | yes      | `own_footage`, `wikimedia`, `roboflow`, `zenodo`, `manufacturer` |
| `source_url` | yes      | Where it came from (blank for own footage)                       |
| `license`    | yes      | e.g. `CC-BY-SA-4.0`, `CC-BY-4.0`, `own`                          |
