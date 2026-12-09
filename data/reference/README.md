# Reference images (few-shot gallery for OpenCLIP)

These images are used to *improve* the classifier. They are separate from the
evaluation set (`data/labels.csv` + `data/drone_crops/`), which only *measures*
it. Never put an image or video from a `test` flight in here.

## Layout

```text
data/reference/
  manifest.csv                     one row per image (copy manifest.example.csv)
  images/<model_id>/<file>.jpg     the images (git-ignored; .gitkeep keeps the folders)
```

`<model_id>` must be a `model_id` from `_DRONE_CANDIDATES` in
`agents/drone_identification.py`. Use `unknown` for negatives (birds, planes,
other quadcopters) if you later train a linear probe with a reject class.

## Airframe types (optional)

Unknown drones are described by general type (multi-rotor, fixed-wing,
single-rotor, hybrid VTOL) and a rough size class. This works from text
prompts alone. To make the type more accurate, add 5-10 in-flight images per
type:

```text
data/reference/airframes/multirotor/     quadcopters, hexacopters (not only DJI)
data/reference/airframes/fixed_wing/     small UAV planes, flying wings
data/reference/airframes/single_rotor/   unmanned / RC helicopters
data/reference/airframes/hybrid_vtol/    quadplanes, tiltrotors
```

It is all-or-nothing: the classifier is only trained once **every** type
folder has images. It is cached as `cache/probe_airframe_<backbone>.pt` and
retrained automatically when the images change.

## manifest.csv columns

| Column | Required | Meaning |
| --- | --- | --- |
| `image_path` | yes | Path relative to `data/reference/images/` |
| `model_id` | yes | Must match the folder name |
| `view` | yes | `front`, `side`, `top`, `below`, `three_quarter` |
| `background` | yes | `sky`, `ground`, `studio`, `indoor` |
| `in_flight` | yes | `true` if photographed flying / unfolded |
| `source` | yes | `own_footage`, `wikimedia`, `roboflow`, `zenodo`, `manufacturer` |
| `source_url` | yes | Where it came from (blank for own footage) |
| `license` | yes | e.g. `CC-BY-SA-4.0`, `CC-BY-4.0`, `own` |

## Guidelines for a small dataset

- 10-30 images per model is enough for prototype averaging.
- Crop tightly around the drone with ~15 % padding, like the runtime does
  (`scripts/extract_drone_crops.py` produces crops in that format).
- Prefer in-flight shots against sky: that is what the camera sees. A few
  studio product shots are fine but shouldn't dominate a class.
- Mix views and distances. Include small/blurry crops, not only hero shots.
- Keep the class sizes roughly balanced.
