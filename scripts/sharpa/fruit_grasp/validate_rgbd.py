"""Capture single and simultaneous fruit scenes and score detections after inference."""
import argparse
from itertools import permutations
from pathlib import Path
import shutil
import xml.etree.ElementTree as ET

import numpy as np

from fruit_sorting.simulation.fruit_models import add_fruit_properties, catalog
from fruit_sorting.simulation.workbench_camera import add_camera
from grasp_approach_scene import fmt
from grasp_roll_v2 import home_data, mujoco, write_rows
from multifruit_grasp import observe, save_json

POSITIONS = ((.5435574, .1032927), (.70, -.09), (.91, .25))
MIXED = ((.61, -.09), (.82, .06), (1.04, .24))


def build_scene(template, folder, placements, specs):
    folder.mkdir(parents=True, exist_ok=False)
    path = folder/"scene.xml"
    tree = ET.parse(template)
    for mesh in tree.findall("./asset/mesh[@file]"):
        mesh.set("file", str((template.parent/mesh.get("file")).resolve(strict=True)))
    for texture in tree.findall("./asset/texture"):
        for key, value in texture.attrib.items():
            if key.startswith("file"):
                source = template.parent/value
                destination = folder/source.name
                if not destination.exists():
                    shutil.copyfile(source, destination)
                texture.set(key, destination.name)
    world = tree.find("worldbody")
    world.remove(world.find("body[@name='test_fruit']"))
    camera = world.find("camera[@name='workbench_rgbd']")
    if camera is None:
        add_camera(tree)
    contacts = tree.find("contact")
    contacts.remove(contacts.find("pair[@geom1='fruit_collision']"))
    xy_table = world.find("geom[@name='grasp_table']")
    top = float(xy_table.get("pos").split()[2])+float(xy_table.get("size").split()[2])
    home = tree.find("./keyframe/key[@name='home']")
    qpos = list(map(float, home.get("qpos").split()[:29]))
    for label, xy in placements:
        spec = specs[label]
        center = [*xy, top+spec["axes_m"][2]+.00003]
        body = ET.SubElement(world, "body", name=f"fruit_{label}", pos=fmt(center))
        ET.SubElement(body, "freejoint")
        geom_name = f"collision_{label}"
        geom = ET.SubElement(body, "geom", name=geom_name, priority="1",
                             solref=".009 1", solimp=".95 .99 .001")
        add_fruit_properties(body, geom, label, spec)
        ET.SubElement(contacts, "pair", geom1=geom_name, geom2="grasp_table",
                      condim="6", friction=fmt(spec["table_friction"]), solref=".009 1", solimp=".95 .99 .001")
        qpos.extend([*center, 1., 0., 0., 0.])
    home.set("qpos", fmt(qpos))
    tree.write(path, encoding="utf-8", xml_declaration=True)
    model = mujoco.MjModel.from_xml_path(str(path))
    data = home_data(model)
    for _ in range(100):
        mujoco.mj_step(model, data)
    mujoco.mj_forward(model, data)
    return model, data, top


def score(case, truth, detections):
    # Match by independently evaluated 3D distance, irrespective of reported label.
    count = min(len(truth), len(detections))
    candidates = ((list(zip(i, j)), sum(np.linalg.norm(
        np.asarray(truth[a][1])-detections[b]["center_world_m"]) for a, b in zip(i, j)))
        for i in permutations(range(len(truth)), count)
        for j in permutations(range(len(detections)), count))
    assignments = dict(min(candidates, key=lambda item: item[1])[0])
    rows = []
    for i, (label, center, diameter) in enumerate(truth):
        det = detections[assignments[i]] if i in assignments else None
        error = float(1000*np.linalg.norm(np.asarray(center)-det["center_world_m"])) if det else None
        size_error = 100*abs(det["diameter_m"]-diameter)/diameter if det else None
        localized = error is not None and error <= 10.
        classified = localized and det["label"] == label
        rows.append(dict(case=case, expected=label, predicted=det["label"] if det else "",
                         center_error_mm=error, size_error_pct=size_error,
                         detected=localized, classified=classified,
                         within_targets=classified and size_error <= 15.))
    matched = {j for i, j in assignments.items() if rows[i]["detected"]}
    return rows, len(detections)-len(matched)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--template", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    specs = catalog()
    cases = {f"{label}_{i+1}": [(label, xy)] for label in specs for i, xy in enumerate(POSITIONS)}
    cases["mixed"] = list(zip(specs, MIXED, strict=True))
    cases["empty"] = []
    records, false_positives = [], 0
    for case, placements in cases.items():
        folder = args.output/case
        model, data, top = build_scene(args.template, folder, placements, specs)
        observations = observe(model, data, folder, top)
        truth = [(label, data.body(f"fruit_{label}").xpos.tolist(), 2*specs[label]["axes_m"][0])
                 for label, _ in placements]
        save_json(folder/"evaluation_truth.json", truth)
        rows, extras = score(case, truth, observations["detections"])
        false_positives += extras
        records.extend(rows)
        print(case, rows or f"{extras} false positives", flush=True)
    write_rows(args.output/"scores.csv", records)
    localized = [r for r in records if r["detected"]]
    summary = dict(expected=len(records), detected=sum(r["detected"] for r in records),
                   classified=sum(r["classified"] for r in records),
                   within_targets=sum(r["within_targets"] for r in records),
                   false_positives=false_positives,
                   mean_position_error_mm=float(np.mean([r["center_error_mm"] for r in localized])) if localized else None,
                   mean_size_error_pct=float(np.mean([r["size_error_pct"] for r in localized])) if localized else None)
    save_json(args.output/"summary.json", summary)
    return int(summary["within_targets"] != len(records) or false_positives != 0)


if __name__ == "__main__":
    raise SystemExit(main())
