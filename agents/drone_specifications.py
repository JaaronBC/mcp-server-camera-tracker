from __future__ import annotations

from typing import NotRequired, TypedDict


class DroneSpecifications(TypedDict):
    # Primary dimensions. Use the flying (unfolded) configuration whenever the
    # source publishes it, because that is how drones appear on camera.
    length_mm: float
    width_mm: float
    height_mm: float
    # True when the primary dimensions above are the flying configuration.
    flying_configuration: bool
    source: str
    source_url: str
    # Folded length, for foldable drones whose source also publishes it.
    folded_length_mm: NotRequired[float]


# Identification candidates that deliberately have no DRONE_SPECS entry, with
# the reason. Every other candidate model_id must have a spec entry.
SPEC_EXEMPT_MODEL_IDS: dict[str, str] = {
    # DJI's official Phantom 3 Professional page (https://www.dji.com/phantom-3-pro)
    # only publishes "Diagonal Size (Propellers Excluded) 350 mm" and no
    # length/width/height.
    "dji_phantom_3_pro": "no official length/width/height published",
}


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
        # Parrot lists "Size unfolded: 175x240x65mm" and "Size folded: 244x67x65mm".
        "length_mm": 175,
        "width_mm": 240,
        "height_mm": 65,
        "flying_configuration": True,
        "folded_length_mm": 244,
        "source": "official_manufacturer_specs",
        "source_url": "https://www.parrot.com/en/drones/anafi/technical-specifications",
    },
}


def get_drone_specs(model_id: str) -> DroneSpecifications | None:
    specs = DRONE_SPECS.get(model_id)
    return dict(specs) if specs is not None else None
