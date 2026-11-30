"""Stage-resolved load and slip proxies from frozen Day 7 MuJoCo records."""

import argparse
import csv
import os
from pathlib import Path
import shutil
import subprocess

import matplotlib.pyplot as plt
import numpy as np

from day7_analysis import COLORS, DIGITS, LABELS, digest, load, rows, save_csv, save_json, signal, values

ROOT = Path(__file__).resolve().parents[3]
DAY7 = ROOT / "outputs/sharpa/mango_tactile_ablation/day7"
CONFIG = ROOT / "configs/fruits/mango/day8_compliance.json"
PAD_NAMES = {f"wave_left_{digit}_fingertip_collision": i for i, digit in enumerate(DIGITS)}


def integrate(t, signal):
    return float(np.trapezoid(signal, t))


def high_events(t, force, relative, threshold, dt):
    """Contiguous raw threshold crossings, with sample-clock exposure."""
    mask = force > threshold
    jumps = np.diff(np.r_[False, mask, False].astype(np.int8))
    events = []
    for start, end in zip(np.flatnonzero(jumps == 1), np.flatnonzero(jumps == -1)):
        displacement = relative[start:end] - relative[start]
        force_window = force[start:end]
        peak = start + np.argmax(force_window)
        events.append(dict(start_s=float(t[start]), last_sample_s=float(t[end-1]),
                           duration_s=float((end-start)*dt), peak_s=float(t[peak]),
                           peak_n=float(force[peak]), overload_integral_ns=float(
                               np.maximum(force_window-threshold, 0.).sum()*dt),
                           relative_net_change_mm=float(1000*np.linalg.norm(displacement[-1])),
                           relative_max_excursion_mm=float(1000*np.linalg.norm(displacement, axis=1).max()),
                           relative_path_mm=float(1000*np.linalg.norm(np.diff(displacement, axis=0), axis=1).sum())))
    return events


def moment_about(torque, force, origin, new_origin):
    """Translate a force moment from origin to new_origin, using world vectors."""
    return np.asarray(torque) + np.cross(np.asarray(origin) - new_origin, force)


def rotate(q, vector):
    xyz = q[..., 1:]
    twice_cross = 2*np.cross(xyz, vector)
    return vector + q[..., :1]*twice_cross + np.cross(xyz, twice_cross)



def momentum_resultants(com, q, angular_velocity, model, dt, half_window_s):
    """Estimate all external resultants from recorded rigid-body momentum."""
    h = max(1, round(half_window_s/dt))
    interval = h*dt
    qinv = q*np.array([1., -1., -1., -1.])
    inertia_q = np.asarray(model["inertia_frame_quaternion"])
    inertia_inverse = inertia_q*np.array([1., -1., -1., -1.])
    omega_principal = rotate(inertia_inverse, rotate(qinv, angular_velocity))
    angular_momentum = rotate(q, rotate(inertia_q,
        omega_principal*np.asarray(model["inertia_diagonal_kg_m2"])))
    force = np.full_like(com, np.nan)
    torque = np.full_like(com, np.nan)
    if len(com)>2*h:
        force[h:-h] = model["mass_kg"]*(com[2*h:]-2*com[h:-h]+com[:-2*h])/interval**2
        torque[h:-h] = (angular_momentum[2*h:]-angular_momentum[:-2*h])/(2*interval)
    return force, torque


def finite_norm_p95(vectors):
    finite = vectors[np.isfinite(vectors).all(axis=1)]
    return float(np.percentile(np.linalg.norm(finite, axis=1),95)) if len(finite) else None


def xyz(prefix, suffix=""):
    return [f"{prefix}_{axis}{suffix}" for axis in "xyz"]


def quantiles(x):
    return dict(mean=float(np.mean(x)), p95=float(np.percentile(x, 95)), peak=float(np.max(x)))


def freeze_baseline(output, baseline):
    """Copy code and record the content digests of all consumed/historical runs."""
    source = baseline / "baseline_snapshot.json"
    snap = load(source)
    simulation = ("day7_grasp.py", "day7_analysis.py", "continuous_sorting.py", "continuous_scene.py",
                  "single_scan_grasp.py", "single_scan_scene.py")
    paths = {ROOT / "scripts/sharpa/mango" / name for name in simulation}
    paths.update(ROOT / key for key in snap["original_day6_hashes_verified"]
                 if key.startswith(("scripts/", "configs/")))
    paths.add(ROOT / "configs/fruits/mango/day7_ablation.json")
    paths.update(ROOT / key for key in snap["robot_models_sha256"] if key.startswith("scripts/"))
    paths.update(file for file in (ROOT/"src/fruit_sorting").rglob("*.py"))
    source_hashes = {}
    for path in sorted(paths):
        relative = path.relative_to(ROOT)
        target = output / "day7_source" / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(path, target)
        source_hashes[str(relative)] = digest(target)
    for line in (baseline/"p0_frozen.sha256").read_text().splitlines():
        checksum, relative = line.split(maxsplit=1)
        if source_hashes[relative] != checksum:
            raise ValueError(f"Day 7 frozen input differs from source: {relative}")
    data_hashes = {}
    input_runs = {}
    results = load(baseline/"results.json")
    for location in ("entry_runs", "p0_runs", "robustness_runs", "repeat_runs"):
        for manifest in sorted((baseline/location).glob("*/manifest.json")):
            run = manifest.parent
            record = load(manifest)
            input_runs[run.name] = dict(folder=str(run), strategy=record["strategy"],
                                        condition=record["condition"], software=record["software"],
                                        scene_sha256=record["scene_sha256"])
            for path in (run/"scene.xml", run/"manifest.json", run/"experiment_config.json", run/"summary.json",
                         run/"physics.npz", run/"telemetry.csv", run/"events.csv", run/"vision_decisions.json",
                         run/"collision_events.json", *sorted(run.glob("track_*/*.csv")),
                         *sorted(run.glob("track_*/*.json"))):
                data_hashes[str(path.relative_to(baseline))] = digest(path)
            if data_hashes[str((run/"scene.xml").relative_to(baseline))] != record["scene_sha256"]:
                raise ValueError(f"Day 7 scene changed: {run}")
            if location == "p0_runs":
                for relative, checksum in record["files_sha256"].items():
                    if relative in source_hashes and Path(relative).name != "day7_analysis.py":
                        if source_hashes[relative] != checksum:
                            raise ValueError(f"Historical simulator source differs: {relative}")
    for path in (source, baseline/"results.json", baseline/"runs.csv", baseline/"paired_deltas.csv",
                 baseline/"p0_frozen.sha256", baseline/"day6_before.sha256"):
        data_hashes[str(path.relative_to(baseline))] = digest(path)
    for run in results["trials"]:
        key = next(key for key in data_hashes if key.endswith(f"/{run['run_id']}/physics.npz"))
        if data_hashes[key] != run["independent_log_checks"]["physics_archive_sha256"]:
            raise ValueError(f"Day 7 physical archive changed: {run['run_id']}")
    hardware_hashes = {**snap["robot_models_sha256"], **{
        path: checksum for path, checksum in snap["scene_inputs_sha256"].items()
        if path.startswith(("mujoco_menagerie/", "assets/fruits/"))}}
    for file, checksum in hardware_hashes.items():
        if digest(ROOT/file) != checksum:
            raise ValueError(f"Day 7 model asset changed: {file}")
    for key in ("git_head", "menagerie_head"):
        cwd = ROOT/"mujoco_menagerie" if key == "menagerie_head" else ROOT
        current = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=cwd, text=True).strip()
        if current != snap[key]:
            raise ValueError(f"Day 7 recorded {key} differs from current checkout")
    save_json(output/"day7_freeze.json", dict(git_head=snap["git_head"], menagerie_head=snap["menagerie_head"],
              source_sha256=source_hashes, model_assets_sha256=hardware_hashes, data_sha256=data_hashes,
              baseline=os.path.relpath(baseline, ROOT), runs=input_runs, model=snap["physical_model"],
              protocol=snap["day7_protocol"], nominal_controller=snap["nominal_controller"]))
    return data_hashes


def contact_geometry(path, t, body_name):
    n = len(t)
    shape = (n, len(DIGITS))
    weights = np.zeros(shape)
    points = np.zeros((*shape, 3))
    normals = np.zeros_like(points)
    count = np.zeros(shape, dtype=int)
    index = {time: i for i, time in enumerate(t)}
    with path.open(newline="") as file:
        for row in csv.DictReader(file):
            a, b = row["geom_a"], row["geom_b"]
            if body_name not in (a, b):
                continue
            digit = PAD_NAMES.get(b if a == body_name else a)
            weight = float(row["normal_n"])
            if digit is None or weight <= 0.:
                continue
            key = index[float(row["time_s"])], digit
            weights[key] += weight
            count[key] += 1
            points[key] += weight*np.array([float(row[k]) for k in xyz("point_m")])
            sign = -1. if a == body_name else 1.
            normals[key] += weight*sign*np.array([float(row[k]) for k in xyz("normal_world")])
    norm = np.linalg.norm(normals, axis=-1)
    points = np.divide(points, weights[..., None], out=np.full_like(points, np.nan), where=weights[..., None] > 0.)
    normals = np.divide(normals, norm[..., None], out=np.full_like(normals, np.nan), where=norm[..., None] > 0.)
    return weights, points, normals, count


def phase_slice(phases, phase):
    return np.flatnonzero(phases == phase) if phase != "FULL" else np.arange(len(phases))


def onset_age(force, time, peak, active_n=.02):
    detected = np.flatnonzero(force[:peak+1] > active_n)
    active_start = peak
    while active_start and force[active_start-1] > active_n:
        active_start -= 1
    return (float(time[peak]-time[detected[0]]) if len(detected) else None,
            float(time[peak]-time[active_start]))


def analyze_day7_run(path, config):
    manifest = load(path/"manifest.json")
    track = next(path.glob("track_*/"))
    trace = rows(track/"trajectory.csv")
    dyn = rows(track/"finger_forces.csv")
    dt = manifest["model"]["timestep_s"]
    t = signal(trace, "time_s")
    np.testing.assert_array_equal(t, signal(dyn, "time_s"))
    np.testing.assert_allclose(np.diff(t), dt, rtol=0., atol=1e-9)
    phase = np.array([row["phase"] for row in trace])
    if not np.array_equal(phase, [row["state"] for row in dyn]):
        raise ValueError(f"Mismatched Day 7 phase clocks in {path}")
    f = values(dyn, [f"normal_{d}_n" for d in DIGITS])
    np.testing.assert_array_equal(f, values(trace, [f"ball_normal_{d}_n" for d in DIGITS]))
    filt = values(dyn, [f"filtered_{d}_n" for d in DIGITS])
    body = values(trace, xyz("ball_m"))
    wrist = values(trace, xyz("wrist_m"))
    rel = values(trace, xyz("ball_rel_wrist_m"))
    q = values(trace, [f"ball_quat_{i}" for i in "wxyz"])
    qinv = q*np.array([1., -1., -1., -1.])

    lift = np.flatnonzero(phase == "LIFT")
    carry = np.isin(phase, ("LIFT", "HOLD", "TRANSPORT", "PLACE")) & bool(len(lift))
    slip = 1000*np.linalg.norm(rel-rel[lift[0]-1], axis=1) if len(lift) else np.zeros(len(t))
    if np.any(carry):
        logged = np.array([float(trace[k]["relative_slip_mm"]) if trace[k].get("relative_slip_mm") else np.nan
                           for k in np.flatnonzero(carry)])
        valid = np.isfinite(logged)
        np.testing.assert_allclose(slip[carry][valid], logged[valid], atol=1e-9)
    table = signal(trace, "ball_table_normal_n")
    weights, points, normals, count = contact_geometry(track/"contact_pairs.csv", t, "fruit_01_collision")
    np.testing.assert_allclose(f, weights, rtol=1e-10, atol=1e-10)
    local_points = 1000*rotate(qinv[:, None], points-body[:, None])
    local_normals = rotate(qinv[:, None], normals)
    force_per_digit = np.stack([values(dyn, xyz(f"pad_force_{digit}", "_n")) for digit in DIGITS], axis=1)
    net = values(dyn, xyz("pad_net_force", "_n"))
    np.testing.assert_allclose(net, force_per_digit.sum(axis=1), atol=1e-10)
    ctrl_torque = values(dyn, xyz("pad_net_torque", "_nm"))
    target, geometry = load(track/"grasp_target.json"), load(track/"planned_geometry.json")
    ik_origin = np.asarray(geometry["hover_wrist_m"])-[0., 0., geometry["hover_raise_from_grasp_m"]]
    ref = np.asarray(target["center_world_m"])+np.where(
        np.isin(phase, ("LIFT","HOLD","TRANSPORT","PLACE","RELEASE"))[:, None], wrist-ik_origin, 0.)
    com = body+rotate(q, np.asarray(manifest["model"]["inertial_center_m"]))
    torque = moment_about(ctrl_torque, net, ref, com)
    external_force, external_torque = momentum_resultants(
        com, q, values(trace, xyz("ball_omega_rad_s")), manifest["model"], dt,
        config.get("momentum_half_window_s", .02))
    total = f.sum(axis=1)
    shares = np.divide(f, total[:, None], out=np.zeros_like(f),
                       where=total[:, None] >= config["load_share_min_total_n"])
    identifiers = dict(run_id=manifest["run_id"], condition=manifest["condition"]["id"], strategy=manifest["strategy"])
    stage_rows, digit_rows, event_rows, peak_rows, point_rows = [], [], [], [], []
    for name in (*config["phases"], "FULL"):
        idx = phase_slice(phase, name)
        if not len(idx):
            continue
        elapsed = t[idx]
        loaded = idx[total[idx] >= config["load_share_min_total_n"]]
        stage_rows.append(dict(**identifiers, phase=name, duration_sample_s=len(idx)*dt,
            total_integral_ns=integrate(elapsed, total[idx]), max_any_finger_n=float(f[idx].max()),
            max_share_p95=float(np.percentile(shares[loaded].max(axis=1), 95)) if len(loaded) else None,
            share_hhi_mean=float(np.mean(np.square(shares[loaded]).sum(axis=1))) if len(loaded) else None,
            relative_max_excursion_mm=float(1000*np.linalg.norm(rel[idx]-rel[idx[0]], axis=1).max()),
            max_carry_slip_mm=float(slip[idx].max()) if np.all(carry[idx]) else None,
            pad_resultant_peak_n=float(np.linalg.norm(net[idx], axis=1).max()),
            pad_resultant_z_mean_n=float(net[idx, 2].mean()),
            pad_point_force_moment_com_peak_nm=float(np.linalg.norm(torque[idx], axis=1).max()),
            external_resultant_from_momentum_p95_n=finite_norm_p95(external_force[idx]),
            external_moment_from_momentum_com_p95_nm=finite_norm_p95(external_torque[idx]),
            table_reaction_peak_n=float(table[idx].max()),
            table_reaction_impulse_ns=integrate(elapsed, table[idx]),
            table_above_weight_impulse_ns=integrate(
                elapsed, np.maximum(table[idx]-target["support_weight_N"], 0.)),
            table_support_duration_s=int(np.count_nonzero(table[idx]>.02))*dt))
        for i, digit in enumerate(DIGITS):
            fn = f[idx, i]
            filtered_rate = np.diff(filt[idx, i])/dt
            force_stats = quantiles(fn)
            record = dict(**identifiers, phase=name, digit=digit,
                          peak_n=force_stats["peak"], p95_n=force_stats["p95"],
                          mean_n=force_stats["mean"], integral_ns=integrate(elapsed, fn),
                          filtered_abs_rate_p95_n_s=float(np.percentile(abs(filtered_rate), 95)) if len(idx)>1 else None,
                          filtered_rate_rms_n_s=float(np.sqrt(np.mean(filtered_rate**2))) if len(idx)>1 else None,
                          filtered_abs_rate_peak_n_s=float(np.abs(filtered_rate).max()) if len(idx)>1 else None,
                          load_share_mean=float(shares[loaded, i].mean()) if len(loaded) else None,
                          load_share_p95=float(np.percentile(shares[loaded, i], 95)) if len(loaded) else None)
            hits = idx[count[idx, i]>0]
            if len(hits):
                xyz_mm = local_points[hits, i]
                centroid = np.average(xyz_mm, axis=0, weights=f[hits, i])
                radius = np.linalg.norm(xyz_mm-centroid, axis=1)
                point_rows.append(dict(**identifiers, phase=name, digit=digit, contact_samples=len(hits),
                    fruit_centroid_x_mm=float(centroid[0]), fruit_centroid_y_mm=float(centroid[1]),
                    fruit_centroid_z_mm=float(centroid[2]), contact_centroid_spread_p95_mm=float(np.percentile(radius,95)),
                    contact_centroid_spread_max_mm=float(radius.max())))
            for threshold in (*config["high_force_thresholds_n"], config["engineering_stop_n"]):
                events = high_events(elapsed, fn, rel[idx], threshold, dt)
                prefix = f"above_{threshold:.2f}n_"
                record.update({prefix+"event_count":len(events),
                    prefix+"sustained_count":sum(e["duration_s"]+1e-12>=config["sustained_event_s"] for e in events),
                    prefix+"duration_s":sum(e["duration_s"] for e in events),
                    prefix+"longest_s":max((e["duration_s"] for e in events), default=0.),
                    prefix+"max_event_slip_mm":max((e["relative_max_excursion_mm"] for e in events), default=None)})
                if name != "FULL":
                    event_rows.extend(dict(**identifiers, phase=name, digit=digit, threshold_n=threshold,
                                            **e) for e in events)
            digit_rows.append(record)
            k = idx[np.argmax(fn)]
            if fn.max() <= 0.:
                continue
            peak_rows.append(peak_record(identifiers, name, digit, i, k, config, t, phase, f, filt, shares,
                                         points, normals, local_points, local_normals, count, net, torque,
                                         table, rel, carry, slip, force_per_digit, trace, manifest, track))
    series = dict(time_s=t, phase=phase, forces_n=f, filtered_n=filt, load_share=shares, slip_mm=slip,
                  carry=carry, table_n=table, contact_local_mm=local_points, contact_world_m=points,
                  contact_normal_local=local_normals, pad_resultant_n=net, pad_point_force_moment_com_nm=torque,
                  external_resultant_from_momentum_n=external_force, external_moment_from_momentum_com_nm=external_torque)
    return stage_rows, digit_rows, event_rows, peak_rows, point_rows, series


def peak_record(identifiers, name, digit, i, k, config, t, phase, f, filt, shares, points, normals,
                local_points, local_normals, count, net, torque, table, rel, carry, slip, per_force,
                trace, manifest, track):
    context = config["peak_context_s"]
    i0 = np.searchsorted(t, t[k]-context)
    i1 = np.searchsorted(t, t[k]+context, side="right")-1
    n = normals[k, i]
    controller = load(track/"controller.json")
    joint_keys = [key for key in trace[k] if key.startswith(f"ctrl_wave_left_{digit}_")]
    axis_match = []
    for j, counterpart in enumerate(DIGITS):
        if i == j or not count[k, j]:
            continue
        cosine = float(n @ normals[k, j])
        axis_match.append(dict(digit=counterpart, normal_cosine=cosine,
            opposite_axis_force_n=max(0., float(-n @ per_force[k, j])),
            normal_force_n=float(f[k,j]),
            supported_opposition=cosine < -.4))
    gap = f[k, i]-filt[k, i]
    first, current = onset_age(f[:, i], t, k)
    return dict(**identifiers, scope=name, digit=digit, phase=str(phase[k]), time_s=float(t[k]),
                peak_n=float(f[k, i]), filtered_same_sample_n=float(filt[k,i]), raw_minus_filtered_n=float(gap),
                elapsed_since_first_contact_s=first, elapsed_in_current_contact_s=current,
                controller_nominal_target_n=controller["config"]["nominal_normal_n"][i] if
                    manifest["strategy"]=="tactile" and phase[k] in ("WRAP","GRASP_STABLE","LIFT","HOLD","TRANSPORT","PLACE")
                    else None,
                load_share=float(shares[k,i]), simultaneous_pad_n=f[k].tolist(), contact_count=int(count[k,i]),
                contact_world_m=points[k,i].tolist(), contact_local_mm=local_points[k,i].tolist(),
                inward_normal_world=normals[k,i].tolist(), inward_normal_local=local_normals[k,i].tolist(),
                pad_force_world_n=per_force[k,i].tolist(), pad_resultant_world_n=net[k].tolist(),
                pad_point_force_moment_com_world_nm=torque[k].tolist(), opposition=axis_match,
                table_normal_n=float(table[k]),
                slip_from_prelift_mm=float(slip[k]) if carry[k] else None,
                relative_change_context_mm=float(1000*np.linalg.norm(rel[i1]-rel[i0])),
                joint_ctrl_rad={key:float(trace[k][key]) for key in joint_keys},
                joint_ctrl_change_prev_context_rad={key:float(trace[k][key])-float(trace[i0][key]) for key in joint_keys},
                joint_ctrl_change_next_context_rad={key:float(trace[i1][key])-float(trace[k][key]) for key in joint_keys},
                joint_ctrl_minus_qpos_rad={key:float(trace[k][key])-float(trace[k][key.replace("ctrl_","qpos_",1)])
                                           for key in joint_keys})


def paired_deltas(metrics, fields, indices):
    pairs = {}
    for row in metrics:
        index = tuple(row[k] for k in indices)
        pairs.setdefault(index, {})[row["strategy"]] = row
    result = []
    for index, group in pairs.items():
        if set(group) != {"fixed", "tactile"}:
            continue
        a, b = group["fixed"], group["tactile"]
        item = dict(zip(indices, index))
        for key in fields:
            item[f"a_{key}"], item[f"b_{key}"] = a[key], b[key]
            item[f"b_minus_a_{key}"] = b[key]-a[key] if a[key] is not None and b[key] is not None else None
        result.append(item)
    return result


def plot_results(out, digits, peaks, runs):
    fig, axes = plt.subplots(2, 3, figsize=(12.8, 7.4), layout="constrained")
    phases = list(dict.fromkeys(row["phase"] for row in digits if row["phase"] != "FULL"))
    limit = max(.1, max(abs(row["b_minus_a_peak_n"]) for row in digits))
    conditions = list(dict.fromkeys(key[0] for key in runs))
    for ax, digit in zip(axes.ravel(), DIGITS):
        values_for_digit = {(row["phase"], row["condition"]):row["b_minus_a_peak_n"]
                            for row in digits if row["digit"]==digit}
        grid = np.array([[values_for_digit.get((p,c), np.nan) for p in phases] for c in conditions])
        im = ax.imshow(grid, cmap="RdBu_r", vmin=-limit, vmax=limit, aspect="auto")
        ax.set(title=digit.title(), xticks=range(len(phases)), xticklabels=[p.replace("GRASP_","") for p in phases],
               yticks=range(len(conditions)), yticklabels=conditions)
        ax.tick_params(axis="x", labelrotation=36, labelsize=8)
        for (i,j), value in np.ndenumerate(grid):
            if np.isfinite(value):
                ax.text(j,i,f"{value:+.2f}",ha="center",va="center", fontsize=7,
                        color="#171717" if abs(value)<.73*limit else "white")
    axes.ravel()[-1].axis("off")
    fig.colorbar(im, ax=axes.ravel().tolist(), shrink=.74, label="B − A phase peak normal force (N)")
    fig.savefig(out/"stage_peak_delta.png", dpi=175)
    plt.close(fig)

    fig, axs = plt.subplots(len(conditions), 4, figsize=(15.5, 2.6*len(conditions)), layout="constrained")
    for i, condition in enumerate(conditions):
        for strategy in COLORS:
            r = runs[(condition,strategy)]
            t = r["time_s"]
            probe = np.flatnonzero(r["phase"]=="PROBE")[0]
            elapsed = t-t[probe]
            f = r["forces_n"]
            cumulative = np.r_[0., np.cumsum(.5*(f.sum(axis=1)[1:]+f.sum(axis=1)[:-1])*np.diff(t))]
            curves = (cumulative, np.where(r["carry"],r["slip_mm"],np.nan),
                      r["load_share"].max(axis=1), r["table_n"])
            for j, curve in enumerate(curves):
                axs[i,j].plot(elapsed,curve,c=COLORS[strategy],lw=.95,label=LABELS[strategy])
            for stage in ("HOLD","TRANSPORT","PLACE"):
                mask = r["phase"]==stage
                for ax in axs[i]:
                    if np.any(mask):
                        ax.axvline(elapsed[mask][0], color=COLORS[strategy], lw=.45, alpha=.35)
        axs[i,0].set_ylabel(condition)
    for j, title in enumerate(("Cumulative normal load (N·s)","Carry slip (mm)","Largest digit load share","Table reaction (N)")):
        axs[0,j].set_title(title)
        axs[-1,j].set_xlabel("Time from probe entry (s)")
    axs[0,0].legend(fontsize=8,loc="upper left")
    fig.savefig(out/"stage_load_slip_curves.png", dpi=160)
    plt.close(fig)

    fig, axs = plt.subplots(2, 3, figsize=(12, 7.5), layout="constrained")
    for ax, digit in zip(axs.ravel(), DIGITS):
        was_plotted = set()
        for row in peaks:
            if row["digit"]!=digit or row["scope"]!="FULL":
                continue
            x,y,z = row["contact_local_mm"]
            strategy = row["strategy"]
            ax.scatter(x,z,s=36+32*row["peak_n"],alpha=.72,c=COLORS[strategy],edgecolors="white",
                       label=LABELS[strategy] if strategy not in was_plotted else None)
            was_plotted.add(strategy)
        ax.set(title=digit.title(), xlabel="Fruit-frame X (mm)", ylabel="Fruit-frame Z (mm)", xlim=(-50,50),ylim=(-38,38),
               aspect="equal")
        ax.grid(alpha=.19)
    axs[0,0].legend(fontsize=8)
    axs.ravel()[-1].axis("off")
    fig.savefig(out/"peak_contact_locations.png", dpi=170)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--baseline", type=Path, default=DAY7)
    parser.add_argument("--config", type=Path, default=CONFIG)
    args = parser.parse_args()
    config = load(args.config)
    out = args.output
    out.mkdir(parents=True, exist_ok=True)
    before = freeze_baseline(out, args.baseline)
    risk = out/"risk"
    risk.mkdir(exist_ok=True)
    save_json(risk/"evaluation_config.json", config["risk"])
    stages, digits, events, peaks, contacts, series = [], [], [], [], [], {}
    p0 = sorted((args.baseline/"p0_runs").glob("*/manifest.json"))
    if len(p0)!=10:
        raise ValueError(f"Expected ten Day 7 P0 trials, got {len(p0)}")
    for path in p0:
        s,d,e,p,c,arrays = analyze_day7_run(path.parent, config["risk"])
        stages.extend(s)
        digits.extend(d)
        events.extend(e)
        peaks.extend(p)
        contacts.extend(c)
        series[(s[0]["condition"], s[0]["strategy"])] = arrays
        np.savez_compressed(risk/f"{s[0]['run_id']}.npz", **arrays)
        print(path.parent.name, "processed", flush=True)
    report_threshold = config["risk"]["report_event_threshold_n"]
    if report_threshold not in config["risk"]["high_force_thresholds_n"]:
        raise ValueError("report_event_threshold_n must be an evaluated high-force threshold")
    digit_deltas = paired_deltas(digits, ("peak_n","p95_n","integral_ns","filtered_rate_rms_n_s",
        "load_share_mean", f"above_{report_threshold:.2f}n_duration_s"), ("condition","phase","digit"))
    stage_deltas = paired_deltas(stages, ("total_integral_ns","max_any_finger_n","max_carry_slip_mm",
        "max_share_p95","share_hhi_mean","table_reaction_peak_n","table_reaction_impulse_ns",
        "table_above_weight_impulse_ns"), ("condition","phase"))
    for name, records in (("stage_metrics", stages), ("finger_stage_metrics", digits), ("high_force_events", events),
                          ("peak_context", peaks), ("contact_distributions", contacts),
                          ("paired_finger_stage_deltas", digit_deltas), ("paired_stage_deltas", stage_deltas)):
        save_csv(risk/f"{name}.csv", records)
    save_json(risk/"risk_results.json", dict(config=config["risk"], stage_metrics=stages, finger_metrics=digits,
              high_force_events=events, peak_context=peaks, contact_distributions=contacts,
              paired_finger_stage_deltas=digit_deltas, paired_stage_deltas=stage_deltas,
              day7_historical_hash_count=len(before)))
    plot_results(risk, digit_deltas, peaks, series)


if __name__ == "__main__":
    main()
