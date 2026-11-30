"""Apply shared physical challenges to an MJCF before a new trial starts."""

from pathlib import Path
import xml.etree.ElementTree as ET

import numpy as np


def scale_grasp_contacts(path: Path, model, fruit_geoms, pad_ids, settings):
    if not settings:
        return False
    physics = {"sliding_scale", "compliance_time_scale", "digit_sliding_scale"}
    if set(settings) - physics:
        raise ValueError("Unrecognized grasp challenge setting")
    friction = float(settings.get("sliding_scale", 1.))
    softness = float(settings.get("compliance_time_scale", 1.))
    local = dict(settings.get("digit_sliding_scale", {}))
    digits = ("thumb", "index", "middle", "ring", "pinky")
    if (set(local) - set(digits) or not np.isfinite([friction, softness, *local.values()]).all()
            or min(friction, softness, *local.values()) <= 0.):
        raise ValueError("Contact challenge scales must be positive and refer to calibrated digits")
    tree = ET.parse(path)
    contact = tree.find("contact")
    for idx in fruit_geoms:
        name = model.geom(idx).name
        node = tree.find(f".//geom[@name='{name}']")
        parameters = model.geom_friction[idx].copy()
        parameters[0] *= friction
        solver = model.geom_solref[idx].copy()
        if solver[0] <= 0. and softness != 1.:
            raise ValueError("Contact compliance scale requires positive-format solref")
        solver[0] *= softness
        node.set("friction", " ".join(map(str, parameters)))
        node.set("solref", " ".join(map(str, solver)))
        for digit, pad in zip(digits, pad_ids):
            pad_name = model.geom(pad).name
            # The sensor-pair override preserves fruit/table contact and all other collision pairs.
            if digit not in local:
                continue
            pair = next((p for p in contact.findall("pair")
                         if {p.get("geom1"), p.get("geom2")} == {name, pad_name}), None)
            if pair is None:
                pair = ET.SubElement(contact, "pair", geom1=name, geom2=pad_name)
            slide = parameters[0] * local[digit]
            pad_parameters = [slide, slide, parameters[1], parameters[2], parameters[2]]
            pair.attrib.update(condim=str(model.geom_condim[idx]), friction=" ".join(map(str, pad_parameters)),
                               solref=node.get("solref"), solimp=" ".join(map(str, model.geom_solimp[idx])))
    tree.write(path, encoding="utf-8", xml_declaration=True)
    return True
