"""Restore the pinned Day 6 scans and generate their calibrated reference scene."""

import argparse
import json
import os
from pathlib import Path
import shutil
import sys
import tempfile
from urllib.parse import urlencode, urlsplit
from urllib.request import Request, urlopen
from uuid import uuid4

from fruit_sorting.simulation.real_mango_scans import export_specimen, sha256

ROOT = Path(__file__).resolve().parents[1]
LIBRARY = ROOT / "assets/fruits/mango/real_scans"
SCANS = ROOT / "configs/fruits/mango/real_scans.json"
DAY6 = ROOT / "configs/fruits/mango/day6_continuous.json"
REQUIRED_SCANS = ("mango_scan_003", "mango_scan_004")
MODEL = ROOT / "outputs/sharpa/panda_sharpa.xml"
USER_AGENT = "fruit-sorting/0.1 (Day 6 asset recovery)"


def check_scan(folder):
    metadata = json.loads((folder / "metadata.json").read_text(encoding="utf-8"))
    hashes = metadata["mujoco_hashes_sha256"]
    missing = []
    for relative, expected in hashes.items():
        path = folder / relative
        if not path.is_file():
            missing.append(relative)
        elif sha256(path) != expected:
            raise ValueError(f"SHA256 mismatch for {path.relative_to(folder)} in {folder.name}")
    return hashes, missing


def download_release(release, target):
    query = urlencode({"scene_uuid": str(uuid4())})
    requested_release = Request(f"{release['endpoint']}?{query}", headers={"User-Agent": USER_AGENT})
    with urlopen(requested_release, timeout=60) as response:
        url = json.loads(response.read(65537)).get("filePath")
    if not isinstance(url, str) or urlsplit(url).scheme != "https":
        raise ValueError("Blendkit returned a non-HTTPS download URL")
    signed_asset = Request(url, headers={"User-Agent": USER_AGENT, "Accept": "*/*"})
    with urlopen(signed_asset, timeout=60) as response:
        target.write_bytes(response.read(release["bytes"] + 1))


def restore_scan(entry, folder, density, downloads=None):
    hashes, missing = check_scan(folder)
    if not missing:
        return
    release = entry["downloads"]["gltf"]
    with tempfile.TemporaryDirectory(prefix=".restore-", dir=folder) as scratch:
        stage = Path(scratch)
        original = stage / "original"
        original.mkdir()
        target = original / release["filename"]
        if downloads is None:
            download_release(release, target)
        else:
            shutil.copyfile(downloads / release["filename"], target)
        if target.stat().st_size != release["bytes"] or sha256(target) != release["sha256"]:
            raise ValueError(f"Size or SHA256 mismatch for pinned GLB {release['filename']}")

        _, converted = export_specimen(entry, stage, density)
        if converted["mujoco_hashes_sha256"] != hashes:
            raise ValueError(f"Conversion of {entry['id']} differs from the frozen runtime SHA256 values")
        for relative in missing:
            destination = folder / relative
            destination.parent.mkdir(parents=True, exist_ok=True)
            os.replace(stage / relative, destination)


def build_reference(reference):
    from multifruit_grasp import load_configuration
    from single_scan_scene import CONFIG, install_specimen, load_specimen
    from workbench_presentation import WorkbenchScene

    if not MODEL.is_file():
        raise ValueError("The Panda–Sharpa model is missing. Run scripts/sharpa/build_panda_sharpa.py first.")
    controller, plan = load_configuration()
    experiment = json.loads(CONFIG.read_text(encoding="utf-8"))
    experiment["infeed_xy_m"] = [.512, .1033]
    mesh, metadata = load_specimen("mango_scan_004")
    reference.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".day6-build-", dir=reference.parent.parent) as scratch:
        stage = Path(scratch)
        WorkbenchScene(plan, stage, controller)
        xml = stage / "grasp.xml"
        install_specimen(xml, xml, mesh, metadata, experiment, physical_bins=True, yaw_deg=72)
        for texture in stage.glob("wood_*.png"):
            os.replace(texture, reference.parent / texture.name)
        os.replace(xml, reference)


def verify_reference(reference):
    import mujoco

    model = mujoco.MjModel.from_xml_path(str(reference))
    if (model.nu, model.nsensor, model.nq) != (29, 5, 36):
        raise ValueError(f"Unexpected Panda–Sharpa workcell dimensions in {reference}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--check", action="store_true", help="Validate restored assets without changing files")
    mode.add_argument("--downloads", type=Path, help="Use pinned official GLBs in this directory, offline")
    args = parser.parse_args()
    config = json.loads(SCANS.read_text(encoding="utf-8"))
    reference = ROOT / json.loads(DAY6.read_text(encoding="utf-8"))["reference_scene"]
    for entry in config["specimens"]:
        if entry["id"] not in REQUIRED_SCANS:
            continue
        folder = LIBRARY / entry["id"]
        try:
            if not args.check:
                restore_scan(entry, folder, config["density_kg_m3_estimate"], args.downloads)
            _, missing = check_scan(folder)
            if missing:
                raise ValueError(f"missing {', '.join(missing)}")
        except (OSError, ValueError) as error:
            parser.exit(1, f"{entry['id']}: {error}\nSee the Day 6 resource instructions in README_QUICKSTART.md.\n")
        print(f"{entry['id']}: runtime SHA256 verified", flush=True)

    try:
        if not args.check:
            sys.path[:0] = [str(ROOT / "scripts/sharpa" / name) for name in ("mango", "fruit_grasp")]
            build_reference(reference)
        verify_reference(reference)
    except (OSError, ValueError) as error:
        parser.exit(1, f"Day 6 reference: {error}\n")
    print(f"Day 6 reference verified: {reference.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
