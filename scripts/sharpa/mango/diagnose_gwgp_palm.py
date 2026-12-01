#!/usr/bin/env python3
"""Replay the archived scan003 palm-guard event with the physical and RGB-D models."""

import argparse
import csv
from pathlib import Path

import mujoco
import numpy as np


def mesh_world(model, data, geom):
    mesh = model.geom_dataid[geom]
    start = model.mesh_vertadr[mesh]
    vertices = model.mesh_vert[start:start+model.mesh_vertnum[mesh]]
    return vertices @ data.geom_xmat[geom].reshape(3, 3).T + data.geom_xpos[geom]


def projected_separation(model, data, palm, fruit):
    center = data.geom_xpos[fruit]
    palm_rotation = data.geom_xmat[palm].reshape(3, 3)
    fruit_rotation = data.geom_xmat[fruit].reshape(3, 3)
    axes = np.vstack((np.eye(3), palm_rotation.T, fruit_rotation.T, data.geom_xpos[palm]-center))
    axes /= np.linalg.norm(axes, axis=1)[:, None]
    shape = (mesh_world(model, data, palm)-center) @ axes.T
    if model.geom_type[fruit] == mujoco.mjtGeom.mjGEOM_ELLIPSOID:
        hi = np.linalg.norm((axes @ fruit_rotation) * model.geom_size[fruit], axis=1)
        lo = -hi
    else:
        mesh = (mesh_world(model, data, fruit)-center) @ axes.T
        lo, hi = mesh.min(axis=0), mesh.max(axis=0)
    return float(max(np.max(lo-shape.max(axis=0)), np.max(shape.min(axis=0)-hi)))


def replay(folder):
    with np.load(folder / "physics.npz") as physics:
        times, qpos = physics["times"][-5:], physics["qpos"][-5:]
    for flavor, filename in (("physical_mesh", "scene.xml"), ("rgbd_ellipsoid", "rgbd_proxy_track_01.xml")):
        model = mujoco.MjModel.from_xml_path(str(folder / filename))
        data = mujoco.MjData(model)
        palms = [i for i in range(model.ngeom) if model.geom(i).name.startswith("wave_palm")]
        fruit = model.geom("fruit_01_collision").id
        for stamp, state in zip(times, qpos, strict=True):
            data.qpos[:] = state if flavor == "physical_mesh" else model.qpos0
            data.qpos[:29] = state[:29]
            mujoco.mj_kinematics(model, data)
            for palm in palms:
                distance = mujoco.mj_geomDistance(model, data, palm, fruit, .2, np.empty(6))
                lower = projected_separation(model, data, palm, fruit)
                yield dict(model=flavor, time_s=stamp, palm=model.geom(palm).name,
                           mujoco_distance_mm=distance*1e3, certified_separation_lower_mm=lower*1e3)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("episode", type=Path, help="V2 scan003 seed 170210 episode's D folder")
    parser.add_argument("output", type=Path, help="Write a new CSV outside the archive")
    args = parser.parse_args()
    rows = list(replay(args.episode))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(f"Replayed {len(rows)} palm/fruit pairs across both models")


if __name__ == "__main__":
    main()
