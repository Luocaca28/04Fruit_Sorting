"""Single-free-body scene setup and offline RGB-D verification for scanned mangoes."""
import json
import os
from pathlib import Path
import xml.etree.ElementTree as ET

import cv2
import mujoco
import numpy as np
from PIL import Image
import trimesh

from fruit_sorting.perception.mango_rgbd import measure, classify_route
from fruit_sorting.simulation.fruit_models import ROOT, vector
from fruit_sorting.simulation.mango_assets import atlas_coordinates
from fruit_sorting.simulation.real_mango_scans import write_json
from fruit_sorting.simulation.workbench_camera import add_camera, capture

ASSETS = ROOT / "assets/fruits/mango/real_scans"
CONFIG = ROOT / "configs/fruits/mango/single_scan_grasp.json"
BASE_SCENE = ROOT / "outputs/sharpa/fruit_grasp_v2/day4_day5_combined/grasp_trials/orange_03/grasp.xml"


def load_specimen(name):
    folder = ASSETS / name
    meta = json.loads((folder / "metadata.json").read_text())
    return folder / "mujoco", meta


def bin_centers(config):
    width, _ = config["bin_inner_xy_m"]
    return {label: np.array([config["bin_outer_x_m"] + width/2, record["y_m"]])
            for label, record in config["bins"].items()}


def add_bins(world, top, config):
    half = np.array(config["bin_inner_xy_m"])/2
    rim = config["bin_rim_height_m"]
    thickness = .003
    for label, center in bin_centers(config).items():
        color = vector(config["bins"][label]["rgba"])
        x, y = center
        # The wooden tabletop is the load-bearing bottom of each bounded bin.
        for i, sign in enumerate((-1, 1)):
            ET.SubElement(world, "geom", name=f"bin_{label}_x{i}", type="box",
                          pos=vector([x+sign*(half[0]+thickness), y, top+rim/2]),
                          size=vector([thickness, half[1]+thickness, rim/2]), rgba=color)
            ET.SubElement(world, "geom", name=f"bin_{label}_y{i}", type="box",
                          pos=vector([x, y+sign*(half[1]+thickness), top+rim/2]),
                          size=vector([half[0], thickness, rim/2]), rgba=color)


def synthetic_texture(mesh_dir, target):
    mesh = trimesh.load_mesh(mesh_dir/"visual.obj", process=False)
    texture = np.array(Image.open(mesh_dir/"base_color.png").convert("RGB"))
    vertices = np.asarray(mesh.vertices)
    uv = np.asarray(mesh.visual.uv)
    faces = np.asarray(mesh.faces)
    coords, area = atlas_coordinates(vertices, uv, np.stack((faces, faces), axis=-1), texture.shape[:2])
    x, y, z = coords.transpose(2, 0, 1)
    a = ((x+.009)/.013)**2 + ((y-.005)/.011)**2
    a += .10*np.sin(1170*x+620*y) + .09*np.cos(990*y)
    blend = np.clip((1.09-a)/.22, 0., .98) * (area > 0) * (z > .012)
    if np.count_nonzero(blend > .5) < 100:
        raise ValueError("The synthetic marker did not project onto the texture atlas")
    color = np.array([106, 24, 124], dtype=float)
    output = texture*(1-blend[..., None])+color*blend[..., None]
    Image.fromarray(np.uint8(np.clip(output, 0, 255))).save(target)
    return target


def install_specimen(source, target, mesh_dir, meta, config, *, textured_variant=False,
                     physical_bins=False, yaw_deg=None):
    tree = ET.parse(source)
    asset, world = tree.find("asset"), tree.find("worldbody")
    for element in asset:
        for attr, value in list(element.attrib.items()):
            if attr.startswith("file") and value:
                element.set(attr, os.path.relpath((source.parent / value).resolve(strict=True), target.parent))
    table = world.find("geom[@name='grasp_table']")
    top = float(table.get("pos").split()[2])+float(table.get("size").split()[2])
    body = world.find("body[@name='test_fruit']")
    existing = body.find("geom[@name='fruit_collision']")
    existing.attrib.clear()
    existing.attrib.update(name="fruit_collision", type="mesh", mesh="mango_collision_0",
                           priority="1", condim="6", friction="1 .006 .0004", solref=".009 1",
                           solimp=".95 .99 .001", group="3", rgba="0 0 0 0", mass="0")
    for inertial in body.findall("inertial"):
        body.remove(inertial)
    inertia = np.array(meta["estimated_inertia_kg_m2"])
    matrix = inertia[[0, 1, 2, 0, 0, 1], [0, 1, 2, 1, 2, 2]]
    ET.SubElement(body, "inertial", mass=str(meta["estimated_mass_kg"]),
                  fullinertia=vector(matrix), pos=vector(meta["estimated_center_of_mass_m"]))
    relative = lambda path: os.path.relpath(path, target.parent)
    pairs = tree.find("contact")
    pair = pairs.find("pair[@geom1='fruit_collision']")
    pair.set("friction", ".97 .97 .006 .00065 .00065")
    for i, filename in enumerate(meta["collision_files"]):
        ET.SubElement(asset, "mesh", name=f"mango_collision_{i}", file=relative(mesh_dir/filename))
        if i:
            geom = ET.SubElement(body, "geom", existing.attrib)
            geom.set("name", f"fruit_collision_{i}")
            geom.set("mesh", f"mango_collision_{i}")
            ET.SubElement(pairs, "pair", {**pair.attrib, "geom1": f"fruit_collision_{i}"})
    tex = mesh_dir/"base_color.png"
    if textured_variant:
        tex = synthetic_texture(mesh_dir, target.parent/"synthetic_defect.png")
    ET.SubElement(asset, "texture", name="mango_skin", type="2d", file=relative(tex))
    ET.SubElement(asset, "material", name="mango_skin", texture="mango_skin", specular=".12")
    ET.SubElement(asset, "mesh", name="mango_visual", file=relative(mesh_dir/"visual.obj"))
    ET.SubElement(body, "geom", name="mango_visual_geom", type="mesh", mesh="mango_visual",
                  material="mango_skin", group="2", contype="0", conaffinity="0", mass="0")
    if yaw_deg is None:
        yaw_deg = config["specimen_yaw_deg"][meta["id"]]
    angle = np.deg2rad(yaw_deg)/2
    quat = [np.cos(angle), 0., 0., np.sin(angle)]
    pos = [*config["infeed_xy_m"], top-meta["mesh_bounds_m"][0][2]+.0004]
    body.set("pos", vector(pos))
    body.set("quat", vector(quat))
    home = tree.find("./keyframe/key[@name='home']")
    home.set("qpos", vector([*map(float, home.get("qpos").split()[:29]), *pos, *quat]))
    if world.find("camera[@name='workbench_rgbd']") is None:
        add_camera(tree)
    if physical_bins:
        add_bins(world, top, config)
    ET.indent(tree)
    tree.write(target, encoding="utf-8", xml_declaration=True)
    return top


def world_vertices(model, data, geom_name="mango_visual_geom"):
    geom = model.geom(geom_name).id
    mesh = model.geom_dataid[geom]
    start = model.mesh_vertadr[mesh]
    local = model.mesh_vert[start:start+model.mesh_vertnum[mesh]]
    return local @ data.geom_xmat[geom].reshape(3, 3).T + data.geom_xpos[geom]


def measure_and_save(model, data, folder, config, top):
    rgb, depth, camera = capture(model, data, folder)
    result, mask = measure(rgb, depth, camera, top, config["infeed_roi_world_xy_m"])
    decision = classify_route(result, config["long_axis_cutoffs_m"], config["grading_guard_band_m"])
    annotated = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
    contours, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cv2.drawContours(annotated, contours, -1, (75,235,220), 2)
    if result["status"] == "ok":
        point = tuple(np.round(result["center_pixel"]).astype(int))
        cv2.drawMarker(annotated, point, (90,235,230), cv2.MARKER_CROSS, 18, 2)
        caption = (f'{result["long_axis_m"]*1000:.1f} x {result["short_axis_m"]*1000:.1f} mm'
                   f'  |  {decision["bin"].upper()}')
    else:
        caption = "MEASUREMENT FAILED  |  REVIEW"
    cv2.rectangle(annotated, (13, 13), (510, 58), (31,31,31), -1)
    cv2.putText(annotated, caption, (23, 45), cv2.FONT_HERSHEY_SIMPLEX, .72, (251,252,248), 2)
    cv2.imwrite(str(folder/"annotated.png"), annotated)
    cv2.imwrite(str(folder/"object_mask.png"), mask.astype(np.uint8)*255)
    write_json(folder/"measurement.json", result)
    write_json(folder/"decision.json", decision)
    return result, decision


def evaluate_measurement(model, data, result, metadata):
    truth = world_vertices(model, data)
    answer = {"specimen": metadata["id"], "status": result["status"], "cultivar": "unknown_cultivar"}
    if result["status"] != "ok":
        return {**answer, "reason": result["reason"]}
    direction = np.array(result["long_axis_world_xy"])
    axes = np.column_stack((direction, [-direction[1], direction[0]]))
    oriented = truth[:, :2] @ axes
    truth_axes = np.r_[np.ptp(oriented, axis=0), np.ptp(truth[:, 2])]
    truth_center = np.r_[axes @ ((oriented.min(axis=0)+oriented.max(axis=0))/2),
                         (truth[:, 2].min()+truth[:, 2].max())/2]
    vision_axes = np.array([result[k] for k in ("long_axis_m", "short_axis_m", "thickness_m")])
    error = vision_axes-truth_axes
    return {**answer, "long_axis_mm": float(1000*vision_axes[0]), "short_axis_mm": float(1000*vision_axes[1]),
            "thickness_mm": float(1000*vision_axes[2]), "true_projected_axes_mm": (1000*truth_axes).tolist(),
            "error_mm": (1000*error).tolist(), "error_pct": (100*error/truth_axes).tolist(),
            "center_error_mm": float(1000*np.linalg.norm(truth_center-result["center_world_m"])),
            "reference_definition": "compiled visual vertices projected onto measured XY axes and world Z; evaluation only"}
