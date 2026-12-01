#!/usr/bin/env python3
"""Audit archived mango perception, failure events and matched wrench models."""

import argparse
import json
from pathlib import Path
import sys
import xml.etree.ElementTree as ET

import matplotlib
matplotlib.use("Agg")
from matplotlib import pyplot as plt
import numpy as np
import pandas as pd
from scipy.optimize import linprog
from scipy.spatial import ConvexHull, cKDTree
from scipy.spatial.transform import Rotation

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts/sharpa/fruit_grasp"))
from diagnose_v3_predecessor import maximum_support
from fruit_sorting.control.grasp_geometry import build_grasp_geometry


DIGITS = ("thumb", "index", "middle", "ring", "pinky")
CASES = ("mango_002", "mango_003", "mango_004_pose")
COLORS = ("#0072b2", "#d55e00", "#009e73", "#a3589a", "#806300")
BATCHES = ("formal_standard", "formal_challenge", "formal_geometry")


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def names(key, axes="xyz"):
    return [f"{key}_{axis}" for axis in axes]


def rotation(row, key):
    return Rotation.from_quat(row[names(key, "xyzw")].to_numpy(float))


def vector(row, key):
    return row[names(key)].to_numpy(float)


def pose(row):
    return vector(row, "ball_m"), rotation(row, "ball_quat")


def identity(track, stage):
    return dict(archive=stage, specimen=track.parent.parent.name.split("_")[0],
                seed=int(track.parent.parent.parent.name.removeprefix("seed_")),
                attempt=2 if "retry" in track.name else 1)


def tracks(v2, v3):
    for case in CASES:
        yield from ((track, "v2") for track in sorted(
            (v2 / "wrench_v2_formal_geometry" / case).glob("mango/ours_v2/**/track_01")))
        yield from ((track, "v3") for track in sorted((v3 / case).glob("**/track_01*")))


def archived_model(track, *, optional=False):
    scene = track.parent / "scene.xml"
    if optional and not scene.is_file():
        return None
    tree = ET.parse(scene)
    body = tree.find(".//body[@name='fruit_01']")
    geoms = [geom for geom in body.findall("geom") if "collision" in geom.attrib["name"]]
    frictions = {float(geom.attrib["friction"].split()[0]) for geom in geoms}
    priority = {int(geom.attrib["priority"]) for geom in geoms}
    if len(frictions) != 1 or priority != {1}:
        raise ValueError(f"Varying friction or priority in {scene}")
    inertial = body.find("inertial")
    return dict(weight=float(inertial.attrib["mass"])*9.81, mu=frictions.pop(),
                com=np.fromstring(inertial.attrib["pos"], sep=" "), geoms=len(geoms))


def read_trajectory(track):
    fixed = {"time_s", "phase", "palm_gap_mm", "ball_table_normal_n", "hand_vertical_support_n", "tip_count",
             "hand_self_normal_n", "opposing_pad_cosine", "relative_slip_mm", "sphere_speed_m_s",
             "ball_clearance_mm", "ball_xy_shift_mm", "ball_rotation_deg", "ball_nonpad_normal_n",
             *names("ball_m"), *names("ball_quat", "xyzw"), *names("wrist_m"), *names("wrist_quat", "xyzw"),
             *(f"ball_normal_{digit}_n" for digit in DIGITS)}
    return pd.read_csv(track / "trajectory.csv", usecols=lambda col: col in fixed)


def time_row(data, time):
    return data.iloc[(data.time_s-time).abs().argmin()]


def mesh_triangles(path):
    vertices, faces = [], []
    with path.open(encoding="utf-8") as stream:
        for line in stream:
            if line.startswith("v "):
                vertices.append([float(item) for item in line.split()[1:4]])
            elif line.startswith("f "):
                face = [int(item.split("/")[0])-1 for item in line.split()[1:]]
                faces.extend((face[0], face[i], face[i+1]) for i in range(1, len(face)-1))
    return np.asarray(vertices)[np.asarray(faces)]


def triangles_geometry(triangles):
    normals = np.cross(triangles[:, 1]-triangles[:, 0], triangles[:, 2]-triangles[:, 0])
    magnitude = np.linalg.norm(normals, axis=1)
    valid = magnitude > 1e-14
    return triangles[valid], normals[valid]/magnitude[valid, None], .5*magnitude[valid]


def approximate_surface(points, triangles, normals):
    # Evaluate true triangle distances in a local shortlist by centroid.
    indices = cKDTree(triangles.mean(axis=1)).query(points, k=24)[1]
    tri, n = triangles[indices], normals[indices]
    origin, side_a, side_b = tri[:, :, 0], tri[:, :, 1]-tri[:, :, 0], tri[:, :, 2]-tri[:, :, 0]
    p = points[:, None, :] - origin
    dot = lambda a, b: np.einsum("...i,...i->...", a, b)
    aa, bb, ab = dot(side_a, side_a), dot(side_b, side_b), dot(side_a, side_b)
    av, bv = dot(side_a, p), dot(side_b, p)
    det = aa*bb-ab*ab
    u, v = (bb*av-ab*bv)/det, (aa*bv-ab*av)/det
    plane = np.where((u >= 0.) & (v >= 0.) & (u+v <= 1.), np.abs(dot(p, n)), np.inf)
    distances = plane.copy()
    for i, j in ((0, 1), (1, 2), (2, 0)):
        a, b = tri[:, :, i], tri[:, :, j]
        edge = b-a
        t = np.clip(dot(points[:, None]-a, edge)/dot(edge, edge), 0., 1.)
        distances = np.minimum(distances, np.linalg.norm(points[:, None]-a-t[..., None]*edge, axis=-1))
    best = np.argmin(distances, axis=1)
    return distances[np.arange(len(points)), best], n[np.arange(len(points)), best]


def assets(asset_root, specimen):
    folder = asset_root / f"mango_scan_{specimen[-3:]}"
    metadata = read_json(folder / "metadata.json")
    source = folder / "mujoco"
    triangles, normals, areas = triangles_geometry(mesh_triangles(source / "visual.obj"))
    parts = [mesh_triangles(source / name).reshape(-1, 3) for name in metadata["collision_files"]]
    return metadata, triangles, normals, areas, parts


def cloud_metrics(track, trial, geometry, planned, initial):
    metadata, triangles, normals, areas, _ = geometry
    center, rot = pose(initial)
    data = np.load(track / "observed_surface.npz")
    points = rot.inv().apply(data["points_world_m"]-center)
    estimated = rot.inv().apply(data["normals_world"])
    distance, oracle = approximate_surface(points, triangles, normals)
    angle = np.rad2deg(np.arccos(np.clip(np.abs(np.einsum("ij,ij->i", estimated, oracle)), 0., 1.)))
    # Area-weight uniform samples over mesh faces. This coverage differs from image silhouette occupancy.
    rand = np.random.default_rng(731)
    i = rand.choice(len(triangles), 45000, p=areas/areas.sum())
    b = rand.random((len(i), 2))
    b[b.sum(axis=1) > 1.] = 1.-b[b.sum(axis=1) > 1.]
    ref = triangles[i, 0] + b[:, :1]*(triangles[i, 1]-triangles[i, 0]) + b[:, 1:]*(triangles[i, 2]-triangles[i, 0])
    close = cKDTree(points).query(ref)[0] <= .002
    side = np.abs(normals[i, 2]) < .4
    bottom = normals[i, 2] < -.5
    # PCA surface variation is a dimensionless local curvature proxy for the archived 19-neighbor fit.
    _, neighbors = cKDTree(points).query(points, k=19)
    local = points[neighbors]-points[neighbors].mean(axis=1, keepdims=True)
    eigenvalues = np.linalg.eigvalsh(np.einsum("nki,nkj->nij", local, local))
    variation = np.maximum(eigenvalues[:, 0], 0.)/np.maximum(eigenvalues.sum(axis=1), 1e-20)
    row = dict(**trial, points=len(points), risk_points=int(data["risk_mask"].sum()),
               mesh_parts=len(metadata["collision_files"]), collision_volume_cm3=metadata["collision_volume_m3"]*1e6,
               collision_grip_p95_mm=metadata["fit"]["grip_side_visual_to_collision_mm"]["p95"],
               vision_weight_n=planned["visual_proxy_weight_n"],
               visual_to_sim_com_mm=np.linalg.norm(np.asarray(planned["center_world_m"])-center
                                                  -rot.apply(metadata["estimated_center_of_mass_m"]))*1e3,
               visual_mesh_distance_median_mm=np.median(distance)*1e3,
               visual_mesh_distance_p95_mm=np.quantile(distance, .95)*1e3,
               normal_error_median_deg=np.median(angle), normal_error_p95_deg=np.quantile(angle, .95),
               normal_error_side_p95_deg=np.quantile(angle[np.abs(rot.apply(oracle)[:, 2]) < .4], .95),
               mesh_visible_area_proxy=close.mean(), mesh_side_visible_area_proxy=close[side].mean(),
               mesh_bottom_visible_area_proxy=close[bottom].mean(),
               roughness_median_mm=np.median(data["roughness_m"])*1e3,
               roughness_p95_mm=np.quantile(data["roughness_m"], .95)*1e3,
               curvature_proxy_p95=np.quantile(variation, .95))
    for axis, inferred, measured in zip(("length", "width", "thickness"), planned["dimensions_m"],
                                        metadata["dimensions_m"]):
        row[f"rgbd_{axis}_mm"] = inferred*1e3
        row[f"asset_{axis}_mm"] = measured*1e3
    return row, points


def candidate_rows(trial, planned, origin, rot):
    for candidate in planned["candidates"]:
        selected = candidate["id"] == planned["selected"]
        if "wrist_rotation_world" in candidate:
            rotation_world = np.asarray(candidate["wrist_rotation_world"]).reshape(3, 3)
            # Wrist uses the local +Z direction for the grasp-plane normal.
            axis = rot.inv().apply(rotation_world[:, 2])
        else:
            axis = np.full(3, np.nan)
        path = candidate.get("path") or {}
        evidence = candidate.get("preshape_gap_evidence", [])
        row = dict(**trial, candidate=candidate["id"], selected=selected, executable=candidate["executable"],
                   failure=candidate.get("failure"), vision_weight_n=candidate.get("estimated_weight_n"),
                   estimated_capacity_n=candidate.get("upward_capacity_n"), score=candidate.get("score"),
                   predicted_opposing_digits=candidate.get("opposing_digit_count"),
                   wrist_delta_deg=json.dumps(candidate.get("rotation_delta_deg")),
                   preshape_joint_rad=json.dumps(candidate.get("preshape_hand_qpos_rad")),
                   preshape_progress=json.dumps(candidate.get("preshape_progress")),
                   min_palm_gap_mm=candidate.get("wrench_geometry", {}).get("min_certified_palm_gap_m", np.nan)*1e3,
                   predicted_self_penetration_mm=path.get("max_hand_self_penetration_m", np.nan)*1e3,
                   min_arm_joint_margin_rad=path.get("min_arm_joint_margin_rad"),
                   max_preshape_shortfall_mm=max((x["unmet_goal_m"]*1e3 for x in evidence), default=np.nan),
                   predicted_five_pad_count=sum(p["reachable_on_proxy"] for p in candidate.get("contacts", [])),
                   matched_visual_count=sum(p["visible_evidence"] for p in candidate.get("contacts", [])))
        for k, vals in (("wrist_local_m", rot.inv().apply(np.asarray(candidate.get("wrist_center_world_m", [np.nan]*3))-origin)),
                        ("wrist_normal_local", axis)):
            row.update(zip(names(k), vals))
        yield row


def frame_contacts(points, time):
    return points.loc[np.isclose(points.time_s, time, atol=1e-7, rtol=0.)]


def loaded_points(track, tactile_time):
    file = track / "fruit_pad_points.csv"
    if not file.is_file():
        return pd.DataFrame(columns=["time_s", "finger", "normal_n", *names("world_m"), *names("normal_world"),
                                     *names("fruit_m"), *names("force_world_n"), *names("torque_contact_nm")])
    points = pd.read_csv(file)
    return frame_contacts(points, tactile_time)


def support_geometry(group, center, aggregate=False):
    points = vector(group, "world_m")
    normals = vector(group, "normal_world")
    fingers = np.array([DIGITS.index(f) for f in group.finger], dtype=int)
    if aggregate:
        active = np.unique(fingers)
        loads = group.normal_n.to_numpy(float)
        p = [np.average(points[fingers == i], weights=loads[fingers == i], axis=0) for i in active]
        n = [np.average(normals[fingers == i], weights=loads[fingers == i], axis=0) for i in active]
        points, normals, fingers = p, n, active
    return build_grasp_geometry(points, normals, fingers, center)


def contact_comparison(track, trial, planned, raw, first_time, initial):
    origin, frame = pose(initial)
    tactile = pd.read_csv(track / "five_finger_state.csv", usecols=["time_s", "phase", "effective_fingers"])
    until = tactile[tactile.time_s.le(first_time+1e-7)]
    comparable = until[until.phase.isin(["PROBE", "WRAP", "GRASP_STABLE", "LIFT"])]
    if len(comparable):
        life = comparable.effective_fingers.max()
        late = comparable[comparable.effective_fingers.eq(life)]
        sample = late.iloc[-1]
        if not np.isfinite(first_time):
            transfer = pd.read_csv(track / "events.csv").query("event == 'adaptive_load_transfer'").time_s
            if len(transfer):
                sample = time_row(late, transfer.iloc[0])
    else:
        sample = until.iloc[-1]
    actual = loaded_points(track, sample.time_s)
    physical = time_row(raw, sample.time_s)
    _, current_rot = pose(physical)
    comparisons = []
    for candidate in planned["candidates"]:
        selected = candidate["id"] == planned["selected"]
        for p in candidate.get("contacts", []):
            entry = dict(**trial, candidate=candidate["id"], selected=selected, digit=p["digit"],
                         predicted_support_n=candidate.get("upward_capacity_n"), score=candidate.get("score"),
                         predicted_visible=p["visible_evidence"], visible_dist_mm=p["nearest_visible_distance_m"]*1e3,
                         visible_normal_agreement=p["visible_normal_agreement"],
                         predicted_reachable=p["reachable_on_proxy"], sample_s=sample.time_s,
                         sample_phase=sample.phase, measured_active_digits=sample.effective_fingers)
            pred = frame.inv().apply(np.asarray(p["xyz_m"])-origin)
            normal = frame.inv().apply(p["inward_normal"])
            entry.update(zip(names("pred_local_m"), pred))
            entry.update(zip(names("pred_inward_local"), normal))
            points = actual[actual.finger.eq(p["digit"]) & actual.normal_n.ge(.025)] if selected else actual.iloc[:0]
            if len(points):
                point = np.average(vector(points, "fruit_m"), weights=points.normal_n, axis=0)
                direction = current_rot.inv().apply(
                    np.average(vector(points, "normal_world"), weights=points.normal_n, axis=0))
                direction /= np.linalg.norm(direction)
                entry.update(zip(names("actual_local_m"), point))
                entry.update(zip(names("actual_inward_local"), direction))
                entry.update(position_error_mm=np.linalg.norm(pred-point)*1e3,
                             normal_error_deg=np.rad2deg(np.arccos(np.clip(np.dot(normal, direction), -1., 1.))),
                             measured_point_count=len(points), measured_normal_n=points.normal_n.sum())
            comparisons.append(entry)
    return comparisons


def failure_rows(track, trial, model, raw, planned):
    metrics = read_json(track / "metrics.json")
    target = read_json(track / "grasp_target.json")
    physical = read_json(track / "physical_regrasp.json") if trial["archive"] == "v3" else {}
    first = next((e for e in physical.get("events", []) if e["event"] == "first_failure"), None)
    phase = first["phase"] if first else metrics.get("failure_phase")
    reason = first["reason"] if first else metrics.get("error")
    time = first["time_s"] if first else (raw.time_s.iloc[-1] if reason else np.inf)
    nearest = time_row(raw, time) if np.isfinite(time) else raw.iloc[-1]
    end = raw.iloc[-1]
    window = raw.loc[raw.time_s.between(nearest.time_s-.08, nearest.time_s+1e-7)]
    steps = pd.read_csv(track / "events.csv")
    first_transfer = steps.loc[steps.event.eq("adaptive_load_transfer"), "time_s"].min()
    load = read_json(track / "adaptive_control.json")
    saved = load.get("static_wrench_proxy") or {}
    transfer = load.get("lift_transfer") or {}
    qc = target["support_weight_N"]
    end_80ms = raw.tail(40)
    lift = pd.read_csv(track / "adaptive_control.csv")
    lift = lift[lift.phase.eq("LIFT")]
    loads = [f"ball_normal_{digit}_n" for digit in DIGITS]
    wrap_tail = raw[raw.phase.eq("WRAP")].tail(65)
    wrap_spans = wrap_tail[loads].max()-wrap_tail[loads].min()
    settings = load["settings"]
    transfer_pass = (lift.active_count.ge(4) & lift.opposed_pad_count.gt(0)
                     & lift.hand_vertical_support_n.ge(qc*settings["hand_support_ratio"])
                     & lift.table_support_n.le(qc*settings["free_table_ratio"]))
    row = dict(**trial, candidate=planned["selected"], failure_phase=phase, failure_reason=reason,
               terminal_phase=metrics.get("failure_phase"), terminal_reason=metrics.get("error"),
               first_fault_s=time if np.isfinite(time) else np.nan, terminal_s=end.time_s,
               first_five_pad_s=raw.loc[raw.tip_count.eq(5), "time_s"].min(),
               hand_table_transfer_s=first_transfer, noise_before_fault_n=window.ball_table_normal_n.std(),
               recorded_weight_n=qc, archived_mg_n=(model or {}).get("weight"),
               fault_table_n=nearest.ball_table_normal_n, fault_hand_vertical_n=nearest.hand_vertical_support_n,
               fault_table_ratio=nearest.ball_table_normal_n/qc, fault_80ms_table_median_n=window.ball_table_normal_n.median(),
               fault_80ms_table_min_n=window.ball_table_normal_n.min(), fault_80ms_table_max_n=window.ball_table_normal_n.max(),
               fault_speed_mm_s=nearest.sphere_speed_m_s*1e3, fault_contact_digits=nearest.tip_count,
               fault_palm_gap_mm=nearest.palm_gap_mm, fault_self_n=nearest.hand_self_normal_n,
               fault_xy_mm=nearest.ball_xy_shift_mm, fault_rotation_deg=nearest.ball_rotation_deg,
               fault_opposition=-nearest.opposing_pad_cosine, fault_height_mm=nearest.ball_clearance_mm,
               terminal_table_n=end.ball_table_normal_n, terminal_hand_vertical_n=end.hand_vertical_support_n,
               terminal_table_ratio=end.ball_table_normal_n/qc, terminal_palm_gap_mm=end.palm_gap_mm,
               terminal_80ms_min_table_ratio=end_80ms.ball_table_normal_n.min()/qc,
               terminal_80ms_median_table_ratio=end_80ms.ball_table_normal_n.median()/qc,
               terminal_80ms_max_table_ratio=end_80ms.ball_table_normal_n.max()/qc,
               wrap_tail_max_force_range_n=wrap_spans.max(),
               wrap_tail_max_force_range_digit=wrap_spans.idxmax().split("_")[2] if len(wrap_tail) else None,
               wrap_tail_five_pad_samples=int(wrap_tail.tip_count.eq(5).sum()),
               lift_peak_hand_n=lift.hand_vertical_support_n.max(),
               lift_min_table_n=lift.table_support_n.min(),
               lift_joint_gate_samples=int(transfer_pass.sum()),
               transfer_complete=transfer.get("completed"),
               early_nominal_capacity_n=(saved.get("nominal") or {}).get("support_n"),
               early_capped_capacity_n=(saved.get("capped") or {}).get("support_n"),
               early_cap_n=saved.get("per_pad_limit_n"), retreated=physical.get("retreat_completed"),
               physical_regrasp_count=physical.get("physical_regrasp_count"))
    if np.isfinite(time):
        pairs = pd.read_csv(track / "contact_pairs.csv")
        near = pairs[pairs.time_s.between(time-.006, time+1e-7)]
        selves = near[near.geom_a.str.startswith("wave_") & near.geom_b.str.startswith("wave_")]
        if len(selves):
            pair = selves.loc[selves.normal_n.idxmax()]
            row.update(self_geom_a=pair.geom_a, self_geom_b=pair.geom_b, self_pair_force_n=pair.normal_n,
                       self_pair_gap_mm=pair.signed_gap_m*1e3)
    return row, time


def torque_lp(geometry, mu, cap, force, low=None):
    count = len(geometry.fingers)
    angle = np.arange(8)*np.pi/4
    rays = np.kron(np.eye(count), np.vstack((np.ones(8), mu*np.cos(angle), mu*np.sin(angle))))
    w = geometry.matrix @ rays
    n = geometry.normal_map() @ rays
    low = np.zeros(5) if low is None else low
    # Hold force exactly. Minimize sum of absolute normalized moment components.
    upper = np.block([[n, np.zeros((5, 3))], [-n, np.zeros((5, 3))],
                      [25*w[3:], -np.eye(3)], [-25*w[3:], -np.eye(3)]])
    result = linprog(np.r_[np.zeros(8*count), np.ones(3)],
                     A_eq=np.c_[w[:3], np.zeros((3, 3))], b_eq=force,
                     A_ub=upper, b_ub=np.r_[cap, -low, np.zeros(6)], bounds=(0., None), method="highs")
    if result.status == 2:
        return np.nan
    if not result.success:
        raise ValueError(f"Offline torque LP failed with {result.message}")
    return float(np.linalg.norm(w[3:] @ result.x[:-3]))


def torque_audit(v2, suite):
    for name in BATCHES:
        directory = v2 / f"wrench_v2_{name}"
        index = pd.read_csv(directory / "summary.csv").query("fruit == 'mango' and strategy == 'ours_v2'")
        for trial in index.itertuples():
            track = directory / trial.trace_folder
            if not trial.wrench_solve_samples:
                continue
            raw = read_trajectory(track)
            points = pd.read_csv(track / "fruit_pad_points.csv")
            tactile = pd.read_csv(track / "five_finger_state.csv")
            calls = pd.read_csv(track / "wrench_state.csv").dropna(subset=["solve_us"])
            model = archived_model(track)
            for (phase, status), group in calls.groupby(["phase", "status"]):
                # Uniform sample per trial, phase, and status, including both endpoints.
                selection = np.unique(np.linspace(0, len(group)-1, min(5, len(group))).round().astype(int))
                for s in group.iloc[selection].itertuples(index=False, name=None):
                    yield torque_row(pd.Series(s, index=calls.columns), raw, tactile, points, model,
                                          suite, trial, name)


def torque_row(s, raw, tactile, points, model, suite, trial, batch):
    frame = time_row(raw, s.time_s)
    origin, rot = pose(frame)
    com = origin+rot.apply(model["com"])
    center = vector(s, "center_m")
    measured = frame_contacts(points, s.time_s)
    force = vector(measured, "force_world_n")
    couples = vector(measured, "torque_contact_nm")
    measured_n = force.sum(axis=0)
    reconstructed = (np.cross(vector(measured, "world_m")-center, force)+couples).sum(axis=0)
    toward_com = np.cross(center-com, measured_n)
    measured_com = reconstructed+toward_com
    sign_error = np.abs(np.sum(force*vector(measured, "normal_world"), axis=1)-measured.normal_n.to_numpy())
    aggregation = np.zeros(3)
    for _, digit in measured.groupby("finger"):
        mean = np.average(vector(digit, "world_m"), weights=digit.normal_n, axis=0)
        aggregation += np.cross(mean-com, vector(digit, "force_world_n").sum(axis=0))
        aggregation += vector(digit, "torque_contact_nm").sum(axis=0)
    last = np.searchsorted(tactile.time_s, s.allocation_time_s+1e-7, side="right")-1
    prev = tactile.iloc[last]
    geometry = frame_contacts(points, prev.time_s)
    geometry = geometry[geometry.normal_n.ge(suite["wrench"]["point_floor_n"])]
    at_model_origin = vector(s, "model_center_m")
    solve_frame = time_row(raw, s.allocation_time_s)
    solve_origin, solve_rotation = pose(solve_frame)
    solve_com = solve_origin+solve_rotation.apply(model["com"])
    prior = suite["allocation"]["friction_prior"] * (1.-suite["wrench"]["friction_reserve_fraction"])
    upper = np.full(5, suite["allocation"]["common_pad_cap_n"])
    # The logged normal-force target is not the archived LP feasible set. It is
    # useful as an observed force budget for a frozen snapshot.
    budget_sample = time_row(tactile, s.time_s)
    budget = np.minimum(budget_sample[[f"{digit}_target_n" for digit in DIGITS]].to_numpy(float), upper)
    measured_budget = np.minimum(prev[[f"{digit}_normal_n" for digit in DIGITS]].to_numpy(float), upper)
    model_goal = vector(s, "model_goal_force_n")
    true_z = max(0., model["weight"]-solve_frame.ball_table_normal_n) if s.phase == "PLACE" else model["weight"]
    physical_goal = np.array([0., 0., true_z])
    row = dict(batch=batch, condition=trial.condition, seed=trial.seed, specimen=trial.mango_case.split("_")[0],
               trial_success=trial.success, phase=s.phase, solver_status=s.status, solve_s=s.allocation_time_s,
               measured_time_s=s.time_s, geometry_time_s=prev.time_s, geometry_age_ms=(s.allocation_time_s-prev.time_s)*1e3,
               model_center_error_mm=np.linalg.norm(at_model_origin-solve_com)*1e3,
               sensed_center_error_mm=np.linalg.norm(center-com)*1e3,
               measured_points=len(measured), model_snapshot_points=len(geometry),
               measured_digits=measured.finger.nunique(), raw_lp_torque_mnm=s.torque_residual_nm*1e3,
               recorded_force_residual_n=s.force_residual_n,
               measured_torque_logged_mnm=s.observed_torque_residual_nm*1e3,
               reconstruct_torque_error_mnm=np.linalg.norm(reconstructed-vector(s,"observed_torque_nm"))*1e3,
               reconstruct_force_error_n=np.linalg.norm(measured_n-vector(s,"observed_force_n")),
               normal_sign_max_error_n=sign_error.max(initial=0.),
               com_measured_torque_mnm=np.linalg.norm(measured_com)*1e3,
               com_no_contact_free_moment_mnm=np.linalg.norm(measured_com-couples.sum(axis=0))*1e3,
               aggregated_measured_delta_mnm=np.linalg.norm(aggregation-measured_com)*1e3,
               com_reexpressed_lp_torque_mnm=np.linalg.norm(vector(s, "model_torque_nm")
                                                          +np.cross(at_model_origin-solve_com,
                                                                    vector(s, "model_force_n")))*1e3,
               settled_mass_goal_error_n=s.estimated_weight_n-model["weight"],
               current_goal_minus_physical_n=model_goal[2]-true_z,
               model_demand_n=model_goal[2], physical_demand_n=true_z, table_n=s.table_support_n, actual_mu=model["mu"])
    if not geometry.empty and np.isfinite(budget).all():
        visual = support_geometry(geometry, at_model_origin)
        oracle = support_geometry(geometry, solve_com)
        one_per_digit = support_geometry(geometry, solve_com, aggregate=True)
        cases = {
            "visual_prior_target": (visual, prior, budget, model_goal),
            "visual_prior_safety": (visual, prior, upper, model_goal),
            "com_prior_target": (oracle, prior, budget, model_goal),
            "com_prior_safety": (oracle, prior, upper, model_goal),
            "com_true_mu_target": (oracle, model["mu"], budget, model_goal),
            "com_true_mu_measured": (oracle, model["mu"], measured_budget, model_goal),
            "com_true_mu_safety": (oracle, model["mu"], upper, model_goal),
            "com_true_mu_true_goal_safety": (oracle, model["mu"], upper, physical_goal),
            "com_true_mu_aggregate_target": (one_per_digit, model["mu"], budget, model_goal),
        }
        for case, args in cases.items():
            row[f"{case}_mnm"] = torque_lp(*args)*1e3
        row["exact_target_traction_mnm"] = torque_lp(visual, prior, budget, model_goal, low=budget)*1e3
    return row


def low_friction(v2, cap):
    directory = v2 / "wrench_v2_formal_challenge"
    report = pd.read_csv(directory / "summary.csv").query("condition == 'friction_070' and strategy == 'ours_v2'")
    rows = []
    for trial in report.itertuples():
        track = directory/trial.trace_folder
        if trial.fruit != "mango":
            # Prior diagnosis loaded actual round-fruit MJCF instead of the generic catalog.
            continue
        model = archived_model(track)
        raw = read_trajectory(track)
        events = pd.read_csv(track/"events.csv")
        tactile = pd.read_csv(track/"five_finger_state.csv", usecols=["time_s"])
        snapshots = {"handoff": events.loc[events.event.eq("adaptive_load_transfer"), "time_s"].min(),
                     "slip_plus_40ms": events.loc[events.reason.eq("relative slip"), "time_s"].min()+.040}
        for label, time in snapshots.items():
            if not np.isfinite(time):
                continue
            idx = time_row(tactile, time)
            points = loaded_points(track, idx.time_s)
            points = points[points.normal_n.ge(.025)]
            frame = time_row(raw, idx.time_s)
            origin, rot = pose(frame)
            geom = support_geometry(points, origin+rot.apply(model["com"]))
            legacy_reference = support_geometry(points, origin)
            raw_caps = np.minimum(cap, frame[[f"ball_normal_{d}_n" for d in DIGITS]].to_numpy(float))
            kwargs = ([0., 0., 1.],)
            rows.append(dict(seed=trial.seed, snapshot=label, time_s=idx.time_s, weight_n=model["weight"],
                             archived_mu=model["mu"], points=len(points), digits=points.finger.nunique(),
                             actual_up_n=frame.hand_vertical_support_n, actual_table_n=frame.ball_table_normal_n,
                             safety_exact_mu_n=maximum_support(geom, model["mu"], np.full(5, cap), *kwargs),
                             safety_exact_mu_body_origin_n=maximum_support(
                                 legacy_reference, model["mu"], np.full(5, cap), *kwargs),
                             measured_exact_mu_n=maximum_support(geom, model["mu"], raw_caps, *kwargs),
                             safety_prior_n=maximum_support(geom, .75, np.full(5, cap), *kwargs),
                             safety_old_catalog_assumption_n=maximum_support(geom, .63, np.full(5, cap), *kwargs),
                             safety_legacy_mu_and_reference_n=maximum_support(
                                 legacy_reference, .63, np.full(5, cap), *kwargs)))
    return rows


def save(fig, output, filename):
    for extension in ("png", "svg"):
        fig.savefig(output / f"{filename}.{extension}", dpi=160)
    plt.close(fig)


def plot_shapes(figures, output):
    fig, axes = plt.subplots(2, 3, figsize=(12, 6.4), layout="constrained")
    fig.suptitle("Archived single-view RGB-D versus complete mesh (offline reference)")
    for column, (specimen, (cloud, geometry, metrics)) in enumerate(figures.items()):
        _, tri, _, _, parts = geometry
        for row, coord in enumerate((1, 2)):
            ax = axes[row, column]
            mesh = tri.reshape(-1, 3)[:, [0, coord]]*1e3
            hull = mesh[ConvexHull(mesh).vertices]
            ax.fill(*hull.T, color="#cddce9", alpha=.70, label="Visual mesh outline", zorder=0)
            for index, part in enumerate(parts):
                vertices = part[:, [0, coord]]*1e3
                hull = vertices[ConvexHull(vertices).vertices]
                ax.plot(*np.r_[hull, hull[:1]].T, color="#677580", lw=.9,
                        label="Collision parts" if index == 0 else None, zorder=1)
            ax.scatter(cloud[:, 0]*1e3, cloud[:, coord]*1e3, c=cloud[:, 2]*1e3,
                       vmin=-28, vmax=40, cmap="viridis", s=2, linewidths=0,
                       label="RGB-D samples", zorder=2)
            ax.set_aspect("equal")
            ax.set(xlim=(-67, 67), ylim=(-48, 48))
            ax.spines[["top", "right"]].set_visible(False)
            ax.set_ylabel("Local width (mm)" if row == 0 else "Local height (mm)")
            if not row:
                ax.set_title(f"{specimen}  ·  {metrics['points']:,} points")
            else:
                ax.set_xlabel("Local long axis (mm)")
    axes[0, 0].legend(frameon=False, fontsize=8, loc="lower right")
    save(fig, output, "scan_clouds_and_collision_geometry")


def plot_candidate_contacts(figures, candidates, contacts, output):
    fig, axes = plt.subplots(2, 3, figsize=(12, 7.2), layout="constrained")
    fig.suptitle("Visual candidate poses and executed tactile contacts · V3 archived seed 170311")
    digit_color = dict(zip(DIGITS, COLORS, strict=True))
    for column, (specimen, (cloud, _, _)) in enumerate(figures.items()):
        c = candidates.query("archive == 'v3' and specimen == @specimen and seed == 170311 and attempt == 1")
        p = contacts.query("archive == 'v3' and specimen == @specimen and seed == 170311 and attempt == 1")
        selected = c[c.selected].iloc[0]
        chosen_pts = p[p.selected].dropna(subset=["actual_local_m_x"])
        for row, dimension in enumerate("yz"):
            ax = axes[row, column]
            j = "xyz".index(dimension)
            ax.scatter(cloud[:, 0]*1e3, cloud[:, j]*1e3, c="#b7c6ce", alpha=.5, s=2, linewidths=0)
            alternatives = c[~c.selected & c.wrist_local_m_x.notna()].sort_values(
                ["executable", "score"], ascending=False).head(2)
            shown = pd.concat([c[c.selected], alternatives])
            for _, item in shown.iterrows():
                chosen = item.selected
                text = "Selected wrist" if chosen else ("Other feasible wrist" if item.executable else "Rejected wrist")
                pos = item[["wrist_local_m_x", f"wrist_local_m_{dimension}"]].to_numpy(float)*1e3
                direction = item[["wrist_normal_local_x", f"wrist_normal_local_{dimension}"]].to_numpy(float)*12
                wrist_color = "#223242" if chosen else "#828894"
                ax.scatter(*pos, marker="^", s=50 if chosen else 32,
                           facecolors=wrist_color if item.executable else "none", edgecolors=wrist_color, label=text)
                ax.quiver(*pos, *direction, angles="xy", scale_units="xy", scale=1., width=.004,
                          color="#223242" if chosen else "#a2a6b0")
            for digit in DIGITS:
                pred = p[p.selected & p.digit.eq(digit)].iloc[0]
                xy = pred[["pred_local_m_x", f"pred_local_m_{dimension}"]].to_numpy(float)*1e3
                ax.scatter(*xy, facecolors="none", edgecolors=digit_color[digit], s=52,
                           label=f"{digit.title()} predicted")
                direction = pred[["pred_inward_local_x", f"pred_inward_local_{dimension}"]].to_numpy(float)*8
                ax.quiver(*xy, *direction, angles="xy", scale_units="xy", scale=1., width=.004,
                          color=digit_color[digit], alpha=.6)
                matched = chosen_pts[chosen_pts.digit.eq(digit)]
                if len(matched):
                    x = matched.iloc[0]
                    actual = x[["actual_local_m_x", f"actual_local_m_{dimension}"]].to_numpy(float)*1e3
                    ax.scatter(*actual, marker="X", color=digit_color[digit], s=56, label="Actual tactile contact")
                    ax.plot(*np.stack([xy, actual]).T, color=digit_color[digit], ls=":", lw=1.)
            ax.set_aspect("equal", adjustable="box")
            ax.set_xlim(-120, 68)
            ax.set_ylim(*((-53, 49) if row == 0 else (-31, 105)))
            ax.spines[["top", "right"]].set_visible(False)
            ax.set_ylabel("Local width (mm)" if row == 0 else "Local height (mm)")
            ax.set_xlabel("Local long axis (mm)")
            if not row:
                ax.set_title(f"{specimen} · {selected.candidate}")
    deduplicated = {}
    for ax in axes[0]:
        handles, labels = ax.get_legend_handles_labels()
        deduplicated.update(zip(labels, handles))
    fig.legend(deduplicated.values(), deduplicated.keys(), loc="outside lower center", ncol=4,
               fontsize=8, frameon=False)
    save(fig, output, "scan_candidates_and_actual_contacts")


def plot_forces(timelines, output):
    fig, axes = plt.subplots(2, 3, figsize=(12, 6.05), layout="constrained")
    fig.suptitle("Archived V3 seed 170311 · measured contact and load handover")
    for col, (specimen, (raw, row, combined, regrasp)) in enumerate(timelines.items()):
        base = raw.time_s.iloc[0]
        limit = row["terminal_s"] if not row["transfer_complete"] else row["hand_table_transfer_s"]+1.2
        if regrasp:
            limit = combined.time_s.iloc[-1]
        r = combined[combined.time_s.le(limit)]
        t = r.time_s-base
        ax = axes[0, col]
        ax.plot(t, r.ball_table_normal_n, c=COLORS[0], lw=.85, label="Table")
        ax.plot(t, r.hand_vertical_support_n, c=COLORS[2], lw=.85, label="Hand upward")
        ax.axhline(row["recorded_weight_n"], c=".3", ls=":", label="Settled weight")
        if specimen == "scan003":
            ax.axhspan(.80*row["recorded_weight_n"], .92*row["recorded_weight_n"], color="#ffdfad",
                       alpha=.6, label="80–92% table load")
        bx = axes[1, col]
        bx.step(t, r.tip_count, where="post", c=COLORS[0], lw=.95, label="Loaded pads")
        self_force = bx.twinx()
        self_force.plot(t, r.hand_self_normal_n, c=COLORS[1], lw=.9, label="Self-contact force")
        self_force.set_ylim(-.05, 1.6)
        self_force.tick_params(axis="y", colors=COLORS[1], labelright=col == 2)
        self_force.spines["top"].set_visible(False)
        if col == 2:
            self_force.set_ylabel("Self-contact force (N)", color=COLORS[1])
        bx.set_ylim(-.2, 5.25)
        bx.set_xlabel("Time from first approach (s)")
        ax.set_title(specimen)
        for panel in (ax, bx):
            if np.isfinite(row["first_fault_s"]):
                panel.axvline(row["first_fault_s"]-base, color=".35", ls="--", lw=.8, label="First fault")
            if np.isfinite(row["hand_table_transfer_s"]):
                panel.axvline(row["hand_table_transfer_s"]-base, color=".35", ls="--", lw=.8, label="Load transfer")
            if regrasp:
                panel.axvline(r.time_s.loc[r.phase.eq("RETURN_HOME")].max()-base, color="#883b84",
                             ls=":", lw=1., label="Reobserve / retry")
            panel.spines[["top", "right"]].set_visible(False)
            panel.grid(axis="y", alpha=.2)
        ax.legend(frameon=False, fontsize=8, loc="lower left")
    axes[0, 0].set_ylabel("Vertical force (N)")
    axes[1, 0].set_ylabel("Loaded pads")
    axes[1, 0].legend(frameon=False, fontsize=8, loc="upper left")
    save(fig, output, "archived_mango_load_handover")


def plot_torque(audit, output):
    focus = audit[audit.solver_status.eq("relaxed") & audit.phase.isin(["PLACE", "TRANSPORT"])]
    fields = ("raw_lp_torque_mnm", "measured_torque_logged_mnm", "com_measured_torque_mnm",
              "visual_prior_target_mnm", "com_prior_target_mnm", "com_true_mu_target_mnm")
    labels = ("V2 recorded LP", "Measured at visual center", "Measured at simulated CoM",
              "Refit · visual center / prior μ", "Refit · simulated CoM / prior μ",
              "Refit · simulated CoM / true μ")
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.2), layout="constrained", sharey=True)
    for phase, ax in zip(("TRANSPORT", "PLACE"), axes):
        part = focus[focus.phase.eq(phase)]
        for i, (f, lab) in enumerate(zip(fields, labels)):
            values = part[f].dropna().to_numpy()
            q10, med, q90 = np.quantile(values, [.10, .5, .90])
            ax.errorbar(med, i, xerr=[[med-q10], [q90-med]], fmt="o",
                        color=COLORS[0] if i < 3 else COLORS[1], capsize=3, lw=1.2)
        ax.set(yticks=range(len(labels)), yticklabels=labels, xlabel="Moment residual (mN·m)", title=phase.title())
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(axis="x", alpha=.2)
    axes[0].invert_yaxis()
    fig.suptitle("Matched V2 mango solver snapshots · median and 10–90th percentiles")
    save(fig, output, "mango_torque_residual_attribution")


def run(args):
    output = args.output
    output.mkdir(parents=True, exist_ok=True)
    configs = read_json(args.v2/"wrench_v2_formal_challenge"/"experiment_config.json")["suite"]
    cloud_rows, planned_rows, compared, failures = [], [], [], []
    cloud_fig, force_fig, models = {}, {}, {}
    for track, archive in tracks(args.v2, args.v3):
        trial = identity(track, archive)
        trial["trace_path"] = str(track.relative_to(args.v2 if archive == "v2" else args.v3))
        scan = trial["specimen"]
        if scan not in models:
            models[scan] = assets(args.assets, scan)
        planned = read_json(track/"adaptive_candidates.json")
        raw = read_trajectory(track)
        initial = raw.iloc[0]
        scene = archived_model(track, optional=True)
        failure, cutoff = failure_rows(track, trial, scene, raw, planned)
        origin, rot = pose(initial)
        cloud, points = cloud_metrics(track, trial, models[scan], planned, initial)
        cloud_rows.append(cloud)
        failures.append(failure)
        planned_rows.extend(candidate_rows(trial, planned, origin, rot))
        compared.extend(contact_comparison(track, trial, planned, raw, cutoff, initial))
        if archive == "v3" and trial["seed"] == 170311 and trial["attempt"] == 1:
            cloud_fig[scan] = points, models[scan], cloud
            retry = track.parent/"track_01_retry_01"
            combined = pd.concat([raw, read_trajectory(retry)], ignore_index=True) if retry.is_dir() else raw
            force_fig[scan] = raw, failure, combined, retry.is_dir()
    assert len(failures) == 13, f"Expected 12 first attempts plus one physical retry, found {len(failures)}"
    for data, name in ((cloud_rows, "cloud_geometry"), (failures, "archived_failure_timeline"),
                       (planned_rows, "visual_candidates"), (compared, "predicted_actual_contacts")):
        pd.DataFrame(data).to_csv(output/f"{name}.csv", index=False, float_format="%.10g")
    plot_shapes(cloud_fig, output)
    plot_candidate_contacts(cloud_fig, pd.DataFrame(planned_rows), pd.DataFrame(compared), output)
    plot_forces(force_fig, output)
    torque = pd.DataFrame(torque_audit(args.v2, configs))
    if torque.empty:
        raise ValueError("No V2 mango solver snapshots")
    torque.to_csv(output/"matched_torque_solver_snapshots.csv", index=False, float_format="%.10g")
    metrics = torque.select_dtypes(include=np.number).drop(columns="seed").columns
    grouped = torque.groupby(["solver_status", "phase"])[list(metrics)].agg(["count", "median"])
    grouped.columns = [f"{name}_{stat}" for name, stat in grouped.columns]
    grouped.to_csv(output/"matched_torque_summary.csv", float_format="%.10g")
    plot_torque(torque, output)
    caps = low_friction(args.v2, configs["allocation"]["common_pad_cap_n"])
    pd.DataFrame(caps).to_csv(output/"low_friction_mango_exact_mjcf.csv", index=False, float_format="%.10g")
    print(f"Saved {len(failures)} attempt rows, {len(planned_rows)} candidates, {len(torque)} matched LP snapshots"
          f" and {len(caps)} corrected low-friction snapshots to {output}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--v2", type=Path, required=True, help="Parent of the three wrench_v2_formal_* directories")
    parser.add_argument("--v3", type=Path, required=True, help="Extracted trwo_v3_mango/formal directory")
    parser.add_argument("--assets", type=Path, default=ROOT/"assets/fruits/mango/real_scans")
    parser.add_argument("--output", type=Path, default=ROOT/"outputs/sharpa/gwgp_v1_diagnosis")
    args = parser.parse_args()
    matplotlib.rcParams["svg.fonttype"] = "none"
    run(args)


if __name__ == "__main__":
    main()
