from __future__ import annotations

from typing import TypedDict


class DroneSpecifications(TypedDict):
    length_mm: float
    width_mm: float
    height_mm: float
    flying_configuration: bool
    source: str
    source_url: str


DRONE_SPECS: dict[str, DroneSpecifications] = {
    "dji_mini_4_pro": {
        "length_mm": 298,
        "width_mm": 373,
        "height_mm": 101,
        "flying_configuration": True,
        "source": "official_manufacturer_specs",
        "source_url": "https://www.dji.com/mini-4-pro/specs",
    },
    "dji_air_3": {
        "length_mm": 258.8,
        "width_mm": 326,
        "height_mm": 105.8,
        "flying_configuration": True,
        "source": "official_manufacturer_specs",
        "source_url": "https://www.dji.com/air-3/specs",
    },
    "dji_mavic_3": {
        "length_mm": 347.5,
        "width_mm": 283,
        "height_mm": 107.7,
        "flying_configuration": True,
        "source": "official_manufacturer_specs",
        "source_url": "https://www.dji.com/support/product/mavic-3",
    },
    "dji_mavic_3_pro": {
        "length_mm": 289.5,
        "width_mm": 289.5,
        "height_mm": 196,
        "flying_configuration": True,
        "source": "product_manual_listing",
        "source_url": "https://www.manuals.co.uk/dji/phantom-4/manual",
    },
    "dji_phantom_4": {
        "length_mm": 289.5,
        "width_mm": 289.5,
        "height_mm": 196,
        "flying_configuration": True,
        "source": "product_manual_listing",
        "source_url": "https://www.manuals.co.uk/dji/phantom-4/manual",
    },
    "dji_fpv": {
        "length_mm": 255,
        "width_mm": 312,
        "height_mm": 127,
        "flying_configuration": True,
        "source": "official_manufacturer_specs",
        "source_url": "https://www.dji.com/support/product/dji-fpv",
    },
    "autel_evo": {
        "length_mm": 380,
        "width_mm": 305,
        "height_mm": 100,
        "flying_configuration": True,
        "source": "autel_evo_manual_via_autelpilot",
        "source_url": "https://autelpilot.com/blogs/faq/weight-and-dimensions-of-my-evo-evo-ii-drone",
    },
    "parrot_anafi": {
        "length_mm": 244,
        "width_mm": 67,
        "height_mm": 65,
        "flying_configuration": False,
        "source": "new_atlas_product_article",
        "source_url": "https://newatlas.com/parrot-anafi-4k-folding-camera-drone/54955/",
    },
}


def get_drone_specs(model_id: str) -> DroneSpecifications | None:
    specs = DRONE_SPECS.get(model_id)
    return dict(specs) if specs is not None else None
