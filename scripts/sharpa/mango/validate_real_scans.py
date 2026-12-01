"""Build and validate a private library of independent real mango scans."""
import argparse
import csv
import json
import os
from pathlib import Path
import shutil
import sys
import xml.etree.ElementTree as ET
import zipfile

import mujoco

from fruit_sorting.simulation.mango_assets import ASSETS, ROOT
from fruit_sorting.simulation.real_mango_scans import (
    export_specimen, sha256, shape_comparisons, stats, write_json,
)
from fruit_sorting.simulation.real_mango_scene import compose, inspect_hull, portraits, workbench

CONFIG = ROOT / "configs/fruits/mango/real_scans.json"
TEMPLATE = ROOT / "outputs/sharpa/fruit_grasp_v2/day4_day5_combined/grasp_trials/orange_03/grasp.xml"


def copy_release(source, destination):
    if destination.exists() and sha256(source) != sha256(destination):
        raise ValueError(f"Refusing to replace archived source: {destination}")
    if not destination.exists():
        shutil.copy2(source, destination)


def extract_release(archive, destination):
    destination.mkdir(exist_ok=True)
    with zipfile.ZipFile(archive) as content:
        for member in content.namelist():
            if member == Path(member).name and not member.endswith("/"):
                target = destination / member
                data = content.read(member)
                if target.exists() and target.read_bytes() != data:
                    raise ValueError(f"Archived extraction differs: {target}")
                if not target.exists():
                    target.write_bytes(data)


def release_path(downloads, index, kind, spec):
    prefix = f"{index}_{kind}" if kind in ("gltf", "blend") else str(index)
    path = downloads / f"{prefix}_{spec['filename']}"
    if not path.is_file() or path.stat().st_size != spec["bytes"]:
        raise ValueError(f"Source not fully downloaded: {path}")
    if sha256(path) != spec["sha256"]:
        raise ValueError(f"Bundle does not match the archived release hash: {path}")
    return path


def stage(downloads, library, entries):
    for index, entry in enumerate(entries, 1):
        folder = library / entry["id"] / "original"
        folder.mkdir(parents=True, exist_ok=True)
        kind = "compatible" if index == 1 else "gltf"
        spec = entry["downloads"][kind]
        source = release_path(downloads, index, kind, spec)
        target = folder / spec["filename"]
        copy_release(source, target)
        if index == 1:
            extract_release(target, folder / "visual_release")


def archive_source_downloads(downloads, library, entries):
    """Archive higher-resolution/native originals after download completion."""
    releases = []
    for index, entry in enumerate(entries, 1):
        kind = "native" if index == 1 else "blend"
        spec = entry["downloads"][kind]
        source = release_path(downloads, index, kind, spec)
        releases.append((entry, source, spec["filename"]))
    for entry, source, name in releases:
        folder = library / entry["id"] / "original"
        copy_release(source, folder / name)
        if name.endswith(".zip"):
            extract_release(folder / name, folder / "native_release")
        metadata_file = folder.parent / "metadata.json"
        if metadata_file.exists():
            metadata = json.loads(metadata_file.read_text())
            metadata["original_hashes_sha256"] = {
                str(path.relative_to(folder.parent)): sha256(path)
                for path in sorted(folder.rglob("*")) if path.is_file()
            }
            metadata["native_archive_preserved"] = name
            write_json(metadata_file, metadata)


def csv_rows(path, rows):
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def record_inputs(output, template, entries):
    dependencies = {}
    for xml in (output / "scene").glob("*.xml"):
        for asset in ET.parse(xml).findall("./asset/*"):
            for name, value in asset.attrib.items():
                if name.startswith("file") and value:
                    dependency = (xml.parent / value).resolve(strict=True)
                    if not dependency.is_relative_to(output):
                        dependencies[os.path.relpath(dependency, ROOT)] = sha256(dependency)
    write_json(output / "run_inputs.json", dict(
        python=sys.version.split()[0], mujoco=mujoco.__version__,
        config_sha256=sha256(CONFIG), template_path=os.path.relpath(template, ROOT),
        template_sha256=sha256(template), external_scene_asset_hashes_sha256=dependencies,
        specimens=entries,
    ))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--template", type=Path, default=TEMPLATE)
    parser.add_argument("--downloads", type=Path)
    parser.add_argument("--archive-native-only", action="store_true")
    args = parser.parse_args()
    config = json.loads(CONFIG.read_text())
    library = ASSETS / "real_scans"
    if args.archive_native_only:
        if args.downloads is None:
            parser.error("--archive-native-only requires --downloads")
        archive_source_downloads(args.downloads, library, config["specimens"])
        return
    if args.output is None:
        parser.error("--output is required to build the validation evidence")
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=False)
    if args.downloads:
        stage(args.downloads, library, config["specimens"])
        archive_source_downloads(args.downloads, library, config["specimens"])
    snapshot = output / "scene" / "scan_assets"
    entries, meshes = [], {}
    probe_rows = []
    for entry in config["specimens"]:
        name = entry["id"]
        folder = library / name
        for bundle in entry["downloads"].values():
            if sha256(folder / "original" / bundle["filename"]) != bundle["sha256"]:
                raise ValueError(f"Bundle hash differs for {name}: {bundle['filename']}")
        mesh, metadata = export_specimen(entry, folder, config["density_kg_m3_estimate"])
        entries.append(metadata)
        meshes[name] = mesh
        copy_dir = snapshot / name
        for relative in metadata["mujoco_hashes_sha256"]:
            target = copy_dir / relative
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(folder / relative, target)
        probes = inspect_hull(output / "probes" / name / "scene.xml", copy_dir / "mujoco", mesh, metadata)
        metadata["mujoco_pad_probe_mm"] = stats([row["visual_gap_mm"] for row in probes])
        metadata["pass_selected_grip_fit"] = (metadata["fit"]["grip_side_visual_to_collision_mm"]["p95"] <= 1.5
                                              and metadata["mujoco_pad_probe_mm"]["max"] <= 2.)
        write_json(folder / "metadata.json", metadata)
        write_json(copy_dir / "metadata.json", metadata)
        probe_rows.extend(probes)
        print(f"{name}: {metadata['triangles']} triangles, size {mesh.extents * 1000} mm", flush=True)
    write_json(output / "normalized_shape_pairs.json", shape_comparisons(meshes))
    csv_rows(output / "contact_probe.csv", probe_rows)
    csv_rows(output / "dimensions.csv", [{
        "specimen": e["id"], "length_mm": e["dimensions_m"][0] * 1000,
        "width_mm": e["dimensions_m"][1] * 1000, "thickness_mm": e["dimensions_m"][2] * 1000,
        "visual_triangles": e["triangles"], "collision_triangles": e["collision_triangles"],
        "mass_estimate_g": e["estimated_mass_kg"] * 1000,
        "source_scale_multiplier": e["conversion"]["uniform_scale_m_per_source_unit"],
        "grip_sample_p95_mm": e["fit"]["grip_side_visual_to_collision_mm"]["p95"],
        "grip_probe_max_mm": e["mujoco_pad_probe_mm"]["max"],
    } for e in entries])
    scene = output / "scene" / "workbench.xml"
    template = args.template.resolve(strict=True)
    compose(template, scene, snapshot, entries)
    check, trace = workbench(scene, output, entries)
    write_json(output / "workbench_checks.json", check)
    csv_rows(output / "table_contact_window.csv", trace)
    portraits(output, snapshot, ASSETS / "derived", entries, config["historical_controls"])
    record_inputs(output, template, entries)
    results = {
        "selected_grip_fit": all(e["pass_selected_grip_fit"] for e in entries),
        "table_support": all(e["pass_table_support"] for e in check["specimens"]),
        "rgbd_visibility_and_depth_range": all(e["pass_rgbd"] for e in check["specimens"]),
    }
    write_json(output / "acceptance.json", dict(
        **results, passed=all(results.values()), specimens=len(entries),
        grip_limits_mm={"visual_side_p95": 1.5, "compiled_sphere_probe_max": 2.},
    ))
    print(f"Validation evidence: {output}", flush=True)
    print(f"Acceptance: {results}", flush=True)
    return 0 if all(results.values()) else 1


if __name__ == "__main__":
    raise SystemExit(main())
