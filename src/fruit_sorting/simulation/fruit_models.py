"""Rigid fruit geometry, contact parameters, and reusable MJCF construction."""
from copy import deepcopy
import json
from pathlib import Path
import xml.etree.ElementTree as ET

import numpy as np

ROOT = Path(__file__).resolve().parents[3]


def catalog():
    return json.loads((ROOT/"configs/fruits/catalog.json").read_text())


def vector(values):
    return " ".join(str(float(value)) for value in values)


def physical_parameters(spec):
    axes = np.asarray(spec["axes_m"])
    mass = spec["mass_kg"]
    return {
        **spec,
        "density_kg_m3": float(mass / (4 * np.pi * np.prod(axes) / 3)),
        "principal_inertia_kg_m2": (mass / 5 * (np.sum(axes**2) - axes**2)).tolist(),
    }


def set_shape(geom, axes):
    spherical = np.ptp(axes) < 1e-12
    geom.set("type", "sphere" if spherical else "ellipsoid")
    geom.set("size", vector(axes[:1] if spherical else axes))


def add_fruit_properties(body, geom, label, spec):
    profiles = ET.parse(ROOT/"assets/fruits/appearance.xml").getroot()
    profile = profiles.find(label)
    set_shape(geom, spec["axes_m"])
    geom.set("mass", str(spec["mass_kg"]))
    geom.set("friction", vector(spec["pad_friction"]))
    geom.set("rgba", profile.get("rgba"))
    for template in profile:
        decoration = deepcopy(template)
        decoration.attrib.update(mass="0", contype="0", conaffinity="0")
        body.append(decoration)
