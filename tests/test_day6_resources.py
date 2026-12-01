"""Day 6 setup must reject changed inputs before simulation starts."""

import json
from pathlib import Path
import sys

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))


def test_offline_glb_with_correct_size_and_wrong_hash_is_rejected(tmp_path):
    from prepare_day6 import restore_scan

    config = json.loads((ROOT / "configs/fruits/mango/real_scans.json").read_text())
    scan = next(entry for entry in config["specimens"] if entry["id"] == "mango_scan_003")
    folder = tmp_path / scan["id"]
    folder.mkdir()
    source_meta = ROOT / "assets/fruits/mango/real_scans" / scan["id"] / "metadata.json"
    metadata = source_meta.read_bytes()
    (folder / "metadata.json").write_bytes(metadata)
    release = scan["downloads"]["gltf"]
    downloads = tmp_path / "downloads"
    downloads.mkdir()
    (downloads / release["filename"]).write_bytes(bytes(release["bytes"]))

    with pytest.raises(ValueError, match="SHA256 mismatch"):
        restore_scan(scan, folder, config["density_kg_m3_estimate"], downloads)

    assert not (folder / "mujoco").exists()
    assert (folder / "metadata.json").read_bytes() == metadata
