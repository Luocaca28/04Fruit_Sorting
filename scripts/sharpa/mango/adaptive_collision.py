"""Contact ownership for whole scanned fruit and offline collision seam checks."""

from dataclasses import dataclass

import mujoco
import numpy as np


@dataclass(frozen=True)
class ContactSummary:
    normal_n: np.ndarray
    force_n: np.ndarray
    moment_nm: np.ndarray
    inward_n: np.ndarray
    pad_contacts: np.ndarray
    pad_geom_ids: tuple
    table_n: float
    table_contacts: int


def summarize_contacts(model, data, fruit_ids, pad_ids, table_id, center):
    """Aggregate one solver row once, in the frame of the force acting on the fruit."""
    fruit_ids = frozenset(fruit_ids)
    pad_index = {geom: index for index, geom in enumerate(pad_ids)}
    normals = np.zeros(len(pad_ids))
    forces = np.zeros((len(pad_ids), 3))
    moments = np.zeros_like(forces)
    inward = np.zeros_like(forces)
    count = np.zeros(len(pad_ids), dtype=int)
    ownership = [set() for _ in pad_ids]
    table_n, table_count = 0., 0
    wrench = np.zeros(6)
    for index, contact in enumerate(data.contact):
        a, b = map(int, contact.geom)
        if (a in fruit_ids) == (b in fruit_ids):
            continue
        held, other, sign = (a, b, -1.) if a in fruit_ids else (b, a, 1.)
        pad = pad_index.get(other)
        if pad is None and other != table_id:
            continue
        mujoco.mj_contactForce(model, data, index, wrench)
        normal = float(wrench[0])
        if normal <= 0:
            continue
        if other == table_id:
            table_n += normal
            table_count += 1
        else:
            frame = contact.frame.reshape(3, 3)
            force = sign * (frame.T @ wrench[:3])
            normals[pad] += normal
            forces[pad] += force
            moments[pad] += np.cross(contact.pos - center, force)
            inward[pad] += sign * normal * frame[0]
            count[pad] += 1
            ownership[pad].add(held)
    return ContactSummary(normals, forces, moments, inward, count,
                          tuple(frozenset(ids) for ids in ownership), table_n, table_count)


@dataclass(eq=False)
class _FruitCollisionIDs:
    """Comparison-only owner used by the inherited single-ID telemetry loops."""

    ids: frozenset

    def __eq__(self, other):
        return isinstance(other, (int, np.integer)) and other in self.ids

    def __ne__(self, other):
        return not self == other

    __hash__ = None


class MultipartGraspMixin:
    """Run existing force guards against the whole fruit without altering the physics model."""

    def __init__(self, episode, body, observation, folder):
        super().__init__(episode, body, observation, folder)
        self.fruit_geom_ids = tuple(int(i) for i in episode.fruit_geom_ids[body])
        if len(self.fruit_geom_ids) > 1:
            self._fruit_owner = _FruitCollisionIDs(frozenset(self.fruit_geom_ids))
            self._fruit_labels = frozenset(self.label(i) for i in self.fruit_geom_ids)
            meshes = self.model.geom_dataid[list(self.fruit_geom_ids)]
            self._fruit_vertices = []
            for mesh in meshes:
                start = self.model.mesh_vertadr[mesh]
                stop = start + self.model.mesh_vertnum[mesh]
                self._fruit_vertices.append(np.asarray(self.model.mesh_vert[start:stop], dtype=float))

    def sample(self, phase):
        if len(self.fruit_geom_ids) == 1:
            return super().sample(phase)
        # Trial.sample, HumanlikeGrasp.sample and ScanGrasp.sample compare int
        # pair IDs. Preserve physical IDs in CSV and reuse their complete guards.
        # The alias never reaches IK, MuJoCo's C API or indexed geometry arrays.
        primary = self.ball
        self.ball = self._fruit_owner
        try:
            return super().sample(phase)
        finally:
            self.ball = primary

    def stable(self):
        if len(self.fruit_geom_ids) == 1:
            return super().stable()
        # The inherited opposing-normal check also compares int pair IDs.
        primary = self.ball
        self.ball = self._fruit_owner
        try:
            return super().stable()
        finally:
            self.ball = primary

    def height(self):
        if len(self.fruit_geom_ids) == 1:
            return super().height()
        return float(min(
            self.data.geom_xpos[geom, 2]
            + np.min(vertices @ self.data.geom_xmat[geom].reshape(3, 3)[2])
            for geom, vertices in zip(self.fruit_geom_ids, self._fruit_vertices, strict=True)
        ) - self.top)

    def pose_gaps(self, data, colliders):
        if len(self.fruit_geom_ids) == 1:
            return super().pose_gaps(data, colliders)
        # Approach uses only the visible estimate. During force-controlled
        # motion the physical palm-gap guard must see all active hull parts.
        if data is self.scratch:
            model, fruit_ids = self.planning_model, self.fruit_geom_ids[:1]
        else:
            model, fruit_ids = self.model, self.fruit_geom_ids
        return np.array([
            min(mujoco.mj_geomDistance(model, data, int(geom), fruit_id, .3, None) for fruit_id in fruit_ids)
            for geom in colliders
        ])

    def table_force(self):
        if len(self.fruit_geom_ids) == 1:
            return super().table_force()
        return summarize_contacts(
            self.model, self.data, self.fruit_geom_ids, self.pad_ids,
            self.table, self.data.xpos[self.fruit]).table_n

    def table_contact_stable(self, window_s, max_range_m):
        if len(self.fruit_geom_ids) == 1:
            return super().table_contact_stable(window_s, max_range_m)
        start = self.trace[-1]["time_s"] - window_s
        table = self.label(self.table)
        samples = {}
        for row in reversed(self.contacts):
            if row["time_s"] < start:
                break
            a, b = row["geom_a"], row["geom_b"]
            other = b if a == table else a if b == table else None
            weight = row["normal_n"]
            if other not in self._fruit_labels or weight <= 0:
                continue
            moment, total = samples.get(row["time_s"], (np.zeros(2), 0.))
            xy = np.array([row[f"point_m_{axis}"] for axis in "xy"])
            samples[row["time_s"]] = (moment + weight * xy, total + weight)
        if len(samples) < round(window_s / self.dt) - 2:
            return False
        xy = [moment / total for moment, total in samples.values()]
        return np.linalg.norm(np.ptp(xy, axis=0)) < max_range_m


def scan002_seams(output):
    """Probe archived and alternative hulls in isolated identical contact fixtures."""
    import csv
    import json
    from pathlib import Path
    import xml.etree.ElementTree as ET

    import trimesh
    from scipy.spatial.transform import Rotation

    from fruit_sorting.simulation.real_mango_scans import collision_shapes, contact_geometry, stats

    project = Path(__file__).resolve().parents[3]
    asset_dir = project / "assets/fruits/mango/real_scans/mango_scan_002"
    mesh_dir = asset_dir / "mujoco"
    meta = json.loads((asset_dir / "metadata.json").read_text())
    output = output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    visual = trimesh.load_mesh(mesh_dir / "visual.obj", process=True)
    ground_height = .72
    physical_geom = dict(priority="1", condim="6", friction="1 .006 .0004", solref=".009 1",
                         solimp=".95 .99 .001", mass="0")

    def fixture(files, table):
        root = ET.Element("mujoco", model="scan002 offline collision fixtures")
        ET.SubElement(root, "option", timestep=".002", gravity="0 0 -9.81" if table else "0 0 0",
                      impratio="10", integrator="implicitfast", cone="elliptic")
        assets = ET.SubElement(root, "asset")
        world = ET.SubElement(root, "worldbody")
        pos = [0, 0, ground_height - visual.bounds[0, 2] + .0004] if table else [0, 0, 0]
        fruit = ET.SubElement(world, "body", name="fruit", pos=" ".join(map(str, pos)))
        if table:
            ET.SubElement(world, "geom", name="table", type="box", size=".62 .44 .03",
                          pos=f"0 0 {ground_height - .03}", friction="1 .008 .0004", solref=".006 1")
            ET.SubElement(fruit, "freejoint")
            tensor = np.asarray(meta["estimated_inertia_kg_m2"])
            full = tensor[[0, 1, 2, 0, 0, 1], [0, 1, 2, 1, 2, 2]]
            ET.SubElement(fruit, "inertial", mass=str(meta["estimated_mass_kg"]),
                          fullinertia=" ".join(map(str, full)),
                          pos=" ".join(map(str, meta["estimated_center_of_mass_m"])))
        pairs = ET.SubElement(root, "contact")
        for i, file in enumerate(files):
            name = f"fruit_hull_{i}"
            ET.SubElement(assets, "mesh", name=name, file=str(file.resolve()))
            ET.SubElement(fruit, "geom", name=name, type="mesh", mesh=name, **physical_geom)
            if table:
                ET.SubElement(pairs, "pair", geom1=name, geom2="table", condim="6",
                              friction=".97 .97 .006 .00065 .00065", solref=".009 1", solimp=".95 .99 .001")
        if not table:
            probe = ET.SubElement(world, "body", name="probe")
            ET.SubElement(probe, "freejoint")
            ET.SubElement(probe, "geom", name="pad", type="sphere", size=".008", mass=".02")
        return mujoco.MjModel.from_xml_string(ET.tostring(root, encoding="unicode"))

    def pad_sweep(label, files, seams):
        model = fixture(files, False)
        data = mujoco.MjData(model)
        fruit_ids = [model.geom(f"fruit_hull_{i}").id for i in range(len(files))]
        pad = model.geom("pad").id
        sweep = []
        buffer = np.zeros(6)
        for angle in (-35, 0, 35, 145, 180, 215):
            theta = np.deg2rad(angle)
            radial = np.array([0., np.cos(theta), np.sin(theta)])
            for x in sweep_xs:
                axis = np.array([x, 0., 0.])

                def distance(radius):
                    data.qpos[:3] = axis + radius * radial
                    mujoco.mj_kinematics(model, data)
                    mujoco.mj_comPos(model, data)
                    return min(mujoco.mj_geomDistance(model, data, geom, pad, .2, None) for geom in fruit_ids)

                lo, hi = 0., .08
                if distance(lo) >= 0 or distance(hi) <= 0:
                    raise RuntimeError(f"Invalid radial crossing {label}: {x:.5f} m, {angle}°")
                for _ in range(23):
                    midpoint = (hi + lo) / 2
                    if distance(midpoint) <= 0:
                        lo = midpoint
                    else:
                        hi = midpoint

                clearance = .00030
                data.qpos[:3] = axis + (hi - clearance) * radial
                mujoco.mj_forward(model, data)
                sample = summarize_contacts(model, data, fruit_ids, (pad,), -1, np.zeros(3))
                loaded = []
                for i, contact in enumerate(data.contact):
                    if pad not in contact.geom:
                        continue
                    mujoco.mj_contactForce(model, data, i, buffer)
                    if buffer[0] > 0:
                        direction = contact.frame[:3].copy()
                        loaded.append((-direction if contact.geom[0] == pad else direction, contact.pos.copy()))
                normals = np.asarray([entry[0] for entry in loaded])
                sweep.append(dict(proxy=label, x_mm=x * 1000, radial_deg=angle, touch_radius_mm=hi * 1000,
                                  applied_penetration_mm=clearance * 1000,
                                  nearest_seam_mm=float(min(abs(x - seams)) * 1000) if len(seams) else None,
                                  loaded_hulls=len(sample.pad_geom_ids[0]), loaded_contacts=int(sample.pad_contacts[0]),
                                  normal_n=float(sample.normal_n[0]),
                                  max_axial_normal=float(np.max(np.abs(normals[:, 0]))) if len(normals) else None,
                                  min_pair_normal_cosine=float(np.min(normals @ normals.T)) if len(normals) > 1 else None,
                                  minimum_pair_separation_mm=min(
                                      (1000 * float(np.linalg.norm(a[1] - b[1]))
                                       for i, a in enumerate(loaded) for b in loaded[i+1:]), default=None)))
        return sweep

    def table_settle(label, files):
        model = fixture(files, True)
        fruit = model.body("fruit").id
        table = model.geom("table").id
        fruit_ids = [model.geom(f"fruit_hull_{i}").id for i in range(len(files))]
        expected = float(meta["estimated_mass_kg"] * 9.81)
        table_rows = []
        for roll, pitch in ((0, 0), (-12, 0), (12, 0), (0, -10), (0, 10)):
            data = mujoco.MjData(model)
            rotation = Rotation.from_euler("xy", (roll, pitch), degrees=True)
            data.qpos[3:7] = rotation.as_quat(scalar_first=True)
            data.qpos[2] = ground_height - np.min(rotation.apply(visual.vertices)[:, 2]) + .0004
            initial_pos = data.qpos[:3].copy()
            forces, count, positions = [], [], []
            for _ in range(500):
                mujoco.mj_step(model, data)
                if data.time > .75:
                    mujoco.mj_forward(model, data)
                    support = summarize_contacts(model, data, fruit_ids, (), table, data.xpos[fruit])
                    forces.append(support.table_n)
                    count.append(support.table_contacts)
                    positions.append(data.qpos[:3].copy())
            table_rows.append(dict(proxy=label, roll_deg=roll, pitch_deg=pitch,
                                   table_normal_median_n=float(np.median(forces)),
                                   support_ratio=float(np.median(forces) / expected),
                                   loaded_contacts_min=min(count), loaded_contacts_max=max(count),
                                   settle_shift_mm=float(1000 * np.linalg.norm(data.qpos[:3] - initial_pos)),
                                   final_window_drift_mm=float(1000 * max(np.linalg.norm(np.asarray(positions) - positions[0], axis=1)))))
        return table_rows

    variants = [(5, "archived_five"), (3, "offline_three"), (1, "offline_single")]
    sections_to_seams = {
        sections: np.linspace(visual.bounds[0, 0], visual.bounds[1, 0], sections + 1)[1:-1]
        for sections, _ in variants
    }
    sweep_xs = np.unique(np.round(np.r_[np.linspace(-.054, .054, 109), *sections_to_seams.values()], decimals=7))
    sweep_rows, table_rows, variant_records = [], [], {}
    for sections, label in variants:
        parts, shell = collision_shapes(visual, sections)
        if sections == 5:
            files = tuple(mesh_dir / filename for filename in meta["collision_files"])
            fit = meta["fit"]  # Historical archived exterior, with an identical seeded audit method.
        else:
            folder = output / label
            folder.mkdir(exist_ok=True)
            files = tuple(folder / f"hull_{i}.obj" for i in range(len(parts)))
            for part, file in zip(parts, files, strict=True):
                part.export(file)
            fit = contact_geometry(visual, shell, sections)
        seams = sections_to_seams[sections]
        sweep = pad_sweep(label, files, seams)
        table_rows.extend(table_settle(label, files))
        sweep_rows.extend(sweep)
        adjacent = [abs(b["touch_radius_mm"] - a["touch_radius_mm"])
                    for a, b in zip(sweep, sweep[1:]) if a["radial_deg"] == b["radial_deg"]
                    and .99 < b["x_mm"] - a["x_mm"] < 1.01]
        firm = [r for r in sweep if r["loaded_hulls"] > 1]
        separation = [r["minimum_pair_separation_mm"] for r in firm if r["minimum_pair_separation_mm"] is not None]
        variant_records[label] = dict(
            sections=sections, seam_x_mm=(seams * 1000).tolist(), fit=fit, fixture_radial_positions=len(sweep),
            multi_hull_pad_rows=len(firm), multi_hull_near_seam_under_4mm=sum(
                r["nearest_seam_mm"] < 4 for r in firm if r["nearest_seam_mm"] is not None),
            mutual_normal_min_cosine=min((row["min_pair_normal_cosine"] for row in firm
                                          if row["min_pair_normal_cosine"] is not None), default=None),
            minimum_multi_hull_contact_distance_mm=min(separation, default=None),
            adjacent_1mm_step_touch_radius_change_mm=stats(adjacent))
    for name, rows in (("pad_sweep.csv", sweep_rows), ("table_settle.csv", table_rows)):
        with (output / name).open("w", newline="") as file:
            writer = csv.DictWriter(file, fieldnames=rows[0])
            writer.writeheader()
            writer.writerows(rows)
    manifest = dict(
        specimen=meta["id"], selected_pair_proxy="archived_five",
        estimated_mass_kg=meta["estimated_mass_kg"], estimated_inertia_kg_m2=meta["estimated_inertia_kg_m2"],
        variants=variant_records, metadata_path=str((asset_dir / "metadata.json").relative_to(project)),
        rationale="Keep the original closer-fitting split geometry for B and D. Integrate force, support and "
                  "contact ownership across all original parts. Alternate hulls are offline fixtures only.",
        radial_fixture="One 8 mm spherical pad, six directions, ~1 mm longitudinal samples around every cut, "
                       "zero gravity in radial fixture, solver sample at 0.30 mm imposed radial indentation. "
                       "These normal forces are fixture responses, not Panda grasp measurements.",
        table_fixture="Same mass, inertia, original contact/friction model and 2 ms dt across proxies. "
                      "Median normal support over last 0.25 s after one second settling.",
        mujoco_version=mujoco.__version__,
    )
    (output / "collision_audit.json").write_text(json.dumps(manifest, indent=2) + "\n")
    return manifest


def verify_multipart_log(track):
    """Independently sum archived pair forces and compare with the controller CSV."""
    from collections import Counter, defaultdict
    import csv

    digits = ("thumb", "index", "middle", "ring", "pinky")
    pairs = defaultdict(lambda: np.zeros(6))
    touched = defaultdict(set)
    positive_by_hull = Counter()
    pads = {f"wave_left_{digit}_fingertip_collision": key for key, digit in enumerate(digits)}
    with (track / "contact_pairs.csv").open(newline="") as file:
        for row in csv.DictReader(file):
            ids = (row["geom_a"], row["geom_b"])
            hull = next((name for name in ids if name.startswith("fruit_01_collision")), None)
            if hull is None:
                continue
            other = ids[1] if ids[0] == hull else ids[0]
            instant = float(row["time_s"])
            normal = float(row["normal_n"])
            if normal > 0:
                positive_by_hull[hull] += 1
            if other == "grasp_table":
                pairs[instant][-1] += normal
            elif other in pads:
                index = pads[other]
                pairs[instant][index] += normal
                if normal > 0:
                    touched[instant, index].add(hull)
    errors = []
    with (track / "finger_forces.csv").open(newline="") as file:
        for row in csv.DictReader(file):
            values = [float(row[f"normal_{digit}_n"]) for digit in digits] + [float(row["table_normal_n"])]
            errors.append(float(np.max(np.abs(pairs[float(row["time_s"])] - values))))
    if not errors or max(errors) > 1e-8:
        raise RuntimeError(f"Pair force sums disagree with aggregate controller measurements: {track} / {max(errors, default=None)}")
    return dict(samples_checked=len(errors), maximum_absolute_force_error_n=max(errors),
                positive_contact_rows_by_hull=dict(positive_by_hull),
                finger_instants_with_multiple_loaded_hulls=sum(len(hulls) > 1 for hulls in touched.values()))


if __name__ == "__main__":
    import argparse
    import json
    from pathlib import Path

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--verify-track", type=Path, help="Compare archived pair and force CSVs under this track directory")
    args = parser.parse_args()
    if args.verify_track:
        args.output.mkdir(parents=True, exist_ok=True)
        evidence = verify_multipart_log(args.verify_track)
        (args.output / "force_aggregation.json").write_text(json.dumps(evidence, indent=2) + "\n")
        print(evidence)
    else:
        print(scan002_seams(args.output))
