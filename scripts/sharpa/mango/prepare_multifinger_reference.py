"""Rebuild the local scanned-mango reference fixture without simulating a grasp."""

import argparse
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "fruit_grasp"))

from adaptive_grasp import SUITE, load, make_config
from multifruit_grasp import MultiFruitScene, load_configuration
from single_scan_scene import install_specimen, load_specimen


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=False)
    suite = load(SUITE)
    case = next(item for item in suite["cases"] if item["id"] == "scan004_nominal")
    config = make_config(suite, case)
    controller, plan = load_configuration()
    MultiFruitScene(plan, output, controller, "orange", "ground_truth")
    mesh_dir, metadata = load_specimen(case["specimen"])
    scene = output / "grasp.xml"
    install_specimen(scene, scene, mesh_dir, metadata, config, physical_bins=True, yaw_deg=case["yaw_deg"])
    print(scene)


if __name__ == "__main__":
    main()
