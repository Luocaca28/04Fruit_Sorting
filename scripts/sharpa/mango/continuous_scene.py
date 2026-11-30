"""Compose independent free scan bodies and reuse the calibrated wood workcell."""

from copy import deepcopy
import os
import xml.etree.ElementTree as ET

import numpy as np

from fruit_sorting.simulation.fruit_models import ROOT, vector

from single_scan_scene import add_bins, load_specimen, synthetic_texture


def make_scene(output, config):
    source = ROOT / config["reference_scene"]
    path = output / "scene.xml"
    tree = ET.parse(source)
    asset, world, contacts = (tree.find(tag) for tag in ("asset", "worldbody", "contact"))
    table = world.find("geom[@name='grasp_table']")
    top = float(table.get("pos").split()[2]) + float(table.get("size").split()[2])
    original = world.find("body[@name='test_fruit']")
    base_pair = contacts.find("pair[@geom1='fruit_collision']")
    world.remove(original)
    contacts.remove(base_pair)
    for geom in world.findall("geom"):
        if geom.get("name", "").startswith("bin_"):
            world.remove(geom)
    add_bins(world, top, config)
    for element in list(asset):
        if element.get("name", "").startswith("mango_"):
            asset.remove(element)
            continue
        for attr, value in element.attrib.copy().items():
            if attr.startswith("file") and value:
                element.set(attr, os.path.relpath((source.parent / value).resolve(strict=True), output))

    registered = set()
    home = tree.find("./keyframe/key[@name='home']")
    qpos = list(map(float, home.get("qpos").split()[:29]))
    instance_names = []
    for index, record in enumerate(config["initial_scene"], 1):
        specimen = record["specimen"]
        mesh_dir, meta = load_specimen(specimen)
        if len(meta["collision_files"]) != 1:
            raise ValueError(f"{specimen} requires a multi-hull tactile adapter")
        if specimen not in registered:
            ET.SubElement(asset, "mesh", name=f"{specimen}_collision",
                          file=os.path.relpath(mesh_dir / meta["collision_files"][0], output))
            ET.SubElement(asset, "mesh", name=f"{specimen}_visual",
                          file=os.path.relpath(mesh_dir / "visual.obj", output))
            registered.add(specimen)

        name = f"fruit_{index:02d}"
        instance_names.append(name)
        texture = mesh_dir / "base_color.png"
        if record["appearance"] == "synthetic_defect":
            texture = synthetic_texture(mesh_dir, output / f"{name}_synthetic_defect.png")
        ET.SubElement(asset, "texture", name=f"{name}_skin", type="2d",
                      file=os.path.relpath(texture, output))
        ET.SubElement(asset, "material", name=f"{name}_skin", texture=f"{name}_skin", specular=".12")

        body = deepcopy(original)
        body.set("name", name)
        angle = np.deg2rad(record["yaw_deg"]) / 2
        pos = [*record["xy_m"], top - meta["mesh_bounds_m"][0][2] + .0004]
        quat = [np.cos(angle), 0., 0., np.sin(angle)]
        body.set("pos", vector(pos))
        body.set("quat", vector(quat))
        qpos.extend((*pos, *quat))
        body.find("freejoint").set("name", f"{name}_free")
        collision = body.find("geom[@name='fruit_collision']")
        collision.attrib.update(name=f"{name}_collision", mesh=f"{specimen}_collision")
        body.find("geom[@name='mango_visual_geom']").attrib.update(
            name=f"{name}_visual", mesh=f"{specimen}_visual", material=f"{name}_skin")
        inertia = np.array(meta["estimated_inertia_kg_m2"])
        matrix = inertia[[0, 1, 2, 0, 0, 1], [0, 1, 2, 1, 2, 2]]
        body.find("inertial").attrib.update(mass=str(meta["estimated_mass_kg"]),
                                           fullinertia=vector(matrix),
                                           pos=vector(meta["estimated_center_of_mass_m"]))
        world.append(body)
        ET.SubElement(contacts, "pair", {**base_pair.attrib, "geom1": f"{name}_collision"})

    home.set("qpos", vector(qpos))
    ET.indent(tree)
    tree.write(path, encoding="utf-8", xml_declaration=True)
    return path, top, instance_names
