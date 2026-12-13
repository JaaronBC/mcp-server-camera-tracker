# Deferred partner assets

These assets are intentionally deferred during controlled integration because
their licensing/provenance and operational necessity are not fully verified in
this checkpoint.

## Source provenance

- Partner branch snapshot: `origin/main` at `bf1b87d`
- Net diff base: `8894a3f`

## Deferred files from partner snapshot

- `YoloModels/yolov8n.pt`
- `data/reference/images/dji_fpv/dji-fpv-droneflying-1643216993.avif`
- `data/reference/images/dji_mavic_3/6587a263b22f714567c006599ac742a5_ultra.avif`
- `data/reference/images/dji_mavic_3/Mavic3Multispectral.avif`
- `data/reference/images/dji_mavic_3/dji-mavic-3-pro-36.avif`
- `data/reference/images/dji_mini_4_pro/dji-mini-4-pro-cover.avif`
- `data/reference/images/dji_phantom_4/d4afdeec-2a5e-45c8-84a0-45f8bf9bfd64.avif`

## Recovery commands

```zsh
git show bf1b87d:YoloModels/yolov8n.pt > YoloModels/yolov8n.pt
git show bf1b87d:data/reference/images/dji_fpv/dji-fpv-droneflying-1643216993.avif > data/reference/images/dji_fpv/dji-fpv-droneflying-1643216993.avif
git show bf1b87d:data/reference/images/dji_mavic_3/6587a263b22f714567c006599ac742a5_ultra.avif > data/reference/images/dji_mavic_3/6587a263b22f714567c006599ac742a5_ultra.avif
git show bf1b87d:data/reference/images/dji_mavic_3/Mavic3Multispectral.avif > data/reference/images/dji_mavic_3/Mavic3Multispectral.avif
git show bf1b87d:data/reference/images/dji_mavic_3/dji-mavic-3-pro-36.avif > data/reference/images/dji_mavic_3/dji-mavic-3-pro-36.avif
git show bf1b87d:data/reference/images/dji_mini_4_pro/dji-mini-4-pro-cover.avif > data/reference/images/dji_mini_4_pro/dji-mini-4-pro-cover.avif
git show bf1b87d:data/reference/images/dji_phantom_4/d4afdeec-2a5e-45c8-84a0-45f8bf9bfd64.avif > data/reference/images/dji_phantom_4/d4afdeec-2a5e-45c8-84a0-45f8bf9bfd64.avif
```
