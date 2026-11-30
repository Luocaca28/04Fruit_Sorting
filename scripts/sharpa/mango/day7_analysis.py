"""Aggregate matched physical mango trials and render the Day 7 comparison figures."""

import argparse
import csv
from hashlib import sha256
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

DIGITS = ("thumb", "index", "middle", "ring", "pinky")
STAGES = ("grasp", "lift", "hold", "transport", "placement")
LABELS = {"fixed": "A · Fixed", "tactile": "B · Tactile"}
COLORS = {"fixed": "#c16b2e", "tactile": "#137882"}
ACTIVE_N = .02


def load(path):
    return json.loads(path.read_text())


def rows(path):
    if not path.exists():
        return []
    with path.open(newline="") as stream:
        return list(csv.DictReader(stream))


def save_json(path, content):
    path.write_text(json.dumps(content, indent=2, ensure_ascii=False, allow_nan=False) + "\n")


def save_csv(path, items):
    keys = list(dict.fromkeys(key for item in items for key in item))
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=keys)
        writer.writeheader()
        writer.writerows(items)


def values(series, keys):
    return np.asarray([[float(row[key]) for key in keys] for row in series])


def signal(series, key):
    return values(series, [key]).ravel()


def spans(mask, t, dt):
    """Timestamp intervals for consecutive samples satisfying the criterion."""
    edges = np.diff(np.r_[False, mask, False].astype(int))
    return [
        {"start_s": float(t[start]), "last_sample_s": float(t[end - 1]), "duration_s": (end - start) * dt}
        for start, end in zip(np.flatnonzero(edges == 1), np.flatnonzero(edges == -1))
    ]


def scalar_stats(vector):
    magnitude = np.abs(vector)
    return {"rms": float(np.sqrt(np.mean(vector**2))), "abs_p95": float(np.percentile(magnitude, 95)),
            "abs_peak": float(magnitude.max())}


def force_metrics(series, normal, soft, dt):
    t = signal(series, "time_s")
    contacts = spans(normal > ACTIVE_N, t, dt)
    soft_events = spans(normal > soft, t, dt)
    slope = scalar_stats(np.diff(normal) / dt) if len(normal) > 1 else None
    return dict(peak_n=float(normal.max()), mean_n=float(normal.mean()),
                p95_n=float(np.percentile(normal, 95)),
                active_mean_n=float(normal[normal > ACTIVE_N].mean()) if contacts else None,
                active_p95_n=float(np.percentile(normal[normal > ACTIVE_N], 95)) if contacts else None,
                integral_ns=float(np.trapezoid(normal, t)),
                contact_start_s=contacts[0]["start_s"] if contacts else None,
                contact_end_last_sample_s=contacts[-1]["last_sample_s"] if contacts else None,
                contact_end_censored=bool(contacts and normal[-1] > ACTIVE_N),
                active_contact_count=len(contacts), active_contact_duration_s=sum(x["duration_s"] for x in contacts),
                soft_events=len(soft_events), soft_duration_s=sum(x["duration_s"] for x in soft_events),
                soft_intervals=soft_events, force_rate_n_s=slope)


def qmultiply(q, p):
    w, v = q[:, :1], q[:, 1:]
    s, u = p[:, :1], p[:, 1:]
    return np.hstack((w*s - np.sum(v*u, axis=1, keepdims=True), w*u + s*v + np.cross(v, u)))


def quat_angle(q, reference):
    return np.rad2deg(2 * np.arccos(np.clip(np.abs(q @ reference), 0, 1)))


def stage_metrics(trace, dt):
    phases = np.array([r["phase"] for r in trace])
    clearance = signal(trace, "ball_clearance_mm")
    support = signal(trace, "ball_table_normal_n")
    all_relative = values(trace, [f"ball_rel_wrist_m_{axis}" for axis in "xyz"])
    wrist = values(trace, [f"wrist_quat_{axis}" for axis in "wxyz"])
    fruit = values(trace, [f"ball_quat_{axis}" for axis in "wxyz"])
    relative = qmultiply(wrist*np.array([1, -1, -1, -1]), fruit)
    lift_samples = np.flatnonzero(phases == "LIFT")
    lift_index = max(0, int(lift_samples[0])-1) if len(lift_samples) else None
    xy = values(trace, ["ball_m_x", "ball_m_y"])
    displacement = 1000 * np.linalg.norm(xy-xy[0], axis=1)
    pre = displacement[:lift_index+1] if lift_index is not None else displacement
    result = dict(prelift_xy_max_mm=float(pre.max()), prelift_xy_last_mm=float(pre[-1]),
                  observed_drop=False, airborne=False)
    airborne = False
    # Record observed return to the workbench during free carry only. A safety
    # stop while still airborne or before free lift is a censored trajectory.
    for phase, height, normal in zip(phases, clearance, support):
        if phase not in ("LIFT", "HOLD", "TRANSPORT"):
            continue
        airborne = airborne or (height > 5 and normal < .02)
        if airborne and height < 2 and normal > .2:
            result["observed_drop"] = True
    result["airborne"] = bool(airborne)
    for name in ("lift", "hold", "transport", "place", "release"):
        idx = np.flatnonzero(phases == name.upper())
        item = None
        if len(idx):
            item = dict(duration_s=len(idx)*dt, clearance_min_mm=float(clearance[idx].min()),
                        clearance_max_mm=float(clearance[idx].max()),
                        table_peak_n=float(support[idx].max()))
            if lift_index is not None:
                item.update(slip_max_mm=float(1000*np.linalg.norm(all_relative[idx]-all_relative[lift_index], axis=1).max())
                            if name != "release" else None,
                            within_stage_translation_mm=float(
                                1000*np.linalg.norm(all_relative[idx]-all_relative[idx[0]], axis=1).max()),
                            rotation_from_prelift_max_deg=float(quat_angle(relative[idx], relative[lift_index]).max()),
                            rotation_within_stage_max_deg=float(quat_angle(relative[idx], relative[idx[0]]).max()))
        result[name] = item
    return result


def analyze_run(path):
    manifest = load(path / "manifest.json")
    summary = load(path / "summary.json")
    collisions = load(path / "collision_events.json")
    track = next(iter(path.glob("track_*/metrics.json")), None)
    trial = load(track) if track else {}
    trace = rows(track.parent / "trajectory.csv") if track else []
    events = rows(track.parent / "events.csv") if track else []
    phases = set(row["state"] for row in events if row["event"] == "enter")
    grasp = "LIFT" in phases
    lift = "HOLD" in phases
    hold = trial.get("hold", {}).get("passed", False) and "TRANSPORT" in phases
    transport = trial.get("transport_passed", False)
    placement = bool((trial.get("placement") or {}).get("passed"))
    stages = dict(zip(STAGES, (grasp, lift, hold, transport, placement)))
    reached = dict(zip(STAGES, ("PROBE" in phases, grasp, lift, "TRANSPORT" in phases, "PLACE" in phases)))
    full_events = rows(path / "events.csv")
    runtime_stops = [row for row in full_events if row["state"] == "SAFE_STOP"]
    error = summary["error"]
    protection = bool(runtime_stops and any(text in error.lower() for text in (
        "abort", "force guard", "collision", "arm contact", "hand contact with",
        "fruit-to-fruit", "workspace", "unacceptable joint", "nonfinite",
        "lost continuous five-finger", "loss of tactile support", "slipped", "fell below",
        "regained table support", "wrist drift", "unexpected hand proximity", "hand bent",
        "non-probe finger")))
    dt = summary["dt_s"]
    failure_phase = trial.get("failure_phase")
    if runtime_stops and not failure_phase:
        failure_phase = next((event["phase"] for event in reversed(full_events)
                              if event["state"] != "SAFE_STOP"), None)
    if runtime_stops and len(full_events) > 1 and full_events[-2]["state"] == "VERIFY":
        failure_phase = "VERIFY"
    result = dict(run_id=manifest["run_id"], strategy=manifest["strategy"], condition=manifest["condition"],
                  relative_path=str(path), passed=bool(summary["passed"]), stages=stages, attempted=reached,
                  stage_start_s={row["state"]: float(row["time_s"]) for row in events if row["event"] == "enter"},
                  dt_s=dt, duration_s=summary["duration_s"], physics_samples=summary["samples"],
                  continuous_physics_clock=summary["complete_physics_clock"],
                  failure_phase=failure_phase,
                  error=error, safe_stop_count=len(runtime_stops), safety_guard_stop=protection,
                  collisions=collisions, placement_verification=trial.get("placement"))
    result["independent_log_checks"] = audit_run(path, manifest, summary, track, trace)
    if not trace:
        return result
    result["stability"] = stage_metrics(trace, dt)
    result["fingers"] = {
        digit: force_metrics(trace, signal(trace, f"ball_normal_{digit}_n"), summary["soft_force_n"], dt)
        for digit in DIGITS
    }
    result["stage_finger_forces"] = {}
    for phase in ("PROBE", "CONTACT_CONFIRMED", "WRAP", "GRASP_STABLE", "LIFT", "HOLD", "TRANSPORT", "PLACE", "RELEASE"):
        selected = [row for row in trace if row["phase"] == phase]
        if selected:
            result["stage_finger_forces"][phase] = {
                digit: force_metrics(selected, signal(selected, f"ball_normal_{digit}_n"), summary["soft_force_n"], dt)
                for digit in DIGITS
            }
    loaded_force = values(trace, [f"ball_normal_{digit}_n" for digit in DIGITS])
    guard_config = load(track.parent / "controller.json")["config"]
    result["safety"] = dict(
        simultaneous_soft_events=len(spans(np.any(loaded_force > summary["soft_force_n"], axis=1),
                                          signal(trace, "time_s"), dt)),
        any_pad_soft_duration_s=int(np.count_nonzero(np.any(loaded_force > summary["soft_force_n"], axis=1)))*dt,
        any_pad_hard_duration_s=int(np.count_nonzero(np.any(loaded_force > summary["abort_force_n"], axis=1)))*dt,
        hand_self_peak_n=float(signal(trace, "hand_self_normal_n").max()),
        fruit_nonpad_peak_n=float(signal(trace, "ball_nonpad_normal_n").max()),
        hand_table_peak_n=float(signal(trace, "hand_table_normal_n").max()),
        hand_bin_peak_n=float(signal(trace, "hand_bin_normal_n").max()),
        counted_abnormal_collisions=len(collisions),
        hand_self_guard_samples=int(np.count_nonzero(
            signal(trace, "hand_self_normal_n") > guard_config["self_contact_abort_n"])),
        fruit_nonpad_guard_samples=int(np.count_nonzero(
            signal(trace, "ball_nonpad_normal_n") > guard_config["nonpad_abort_n"])),
    )
    result["smoothness"] = {}
    for group, selected in (("active_control", trace), ("loaded_sequence", [
            r for r in trace if r["phase"] in ("PROBE", "CONTACT_CONFIRMED", "WRAP", "GRASP_STABLE",
                                             "LIFT", "HOLD", "TRANSPORT", "PLACE")])):
        if len(selected) < 3:
            continue
        qvel_keys = [key for key in trace[0] if key.startswith("qvel_wave_")]
        v = values(selected, qvel_keys)
        a = np.diff(v, axis=0)/dt
        j = np.diff(a, axis=0)/dt
        result["smoothness"][group] = {f"joint_{name}": scalar_stats(array)
                                      for name, array in (("velocity_rad_s", v), ("accel_rad_s2", a), ("jerk_rad_s3", j))}
        result["smoothness"][group]["per_joint"] = {
            key.removeprefix("qvel_").removesuffix("_rad_s"): {
                "velocity_rad_s": scalar_stats(v[:, i]),
                "accel_rad_s2": scalar_stats(a[:, i]),
                "jerk_rad_s3": scalar_stats(j[:, i]),
            } for i, key in enumerate(qvel_keys)
        }
    return result


def flatten(result):
    stability = result.get("stability", {})
    safety = result.get("safety", {})
    figures = {key: result[key] for key in ("run_id", "relative_path", "strategy", "passed", "error",
                                            "failure_phase", "safe_stop_count", "safety_guard_stop", "duration_s")}
    figures.update(condition=result["condition"]["id"], kind=result["condition"]["kind"],
                   seed=result["condition"]["seed"], **result["stages"])
    figures.update({f"{stage}_attempted": yes for stage, yes in result["attempted"].items()})
    figures.update(prelift_xy_max_mm=stability.get("prelift_xy_max_mm"),
                   prelift_xy_last_mm=stability.get("prelift_xy_last_mm"), observed_drop=stability.get("observed_drop"))
    for phase in ("lift", "hold", "transport", "place"):
        figures.update({f"{phase}_{key}": value for key, value in (stability.get(phase) or {}).items()})
    fingertips = result.get("fingers", {})
    figures.update(pad_peak_n=max((data["peak_n"] for data in fingertips.values()), default=None),
                   pad_integral_ns=sum(data["integral_ns"] for data in fingertips.values()) if fingertips else None,
                   pad_force_rate_peak_n_s=max((data["force_rate_n_s"]["abs_peak"] for data in fingertips.values() if data["force_rate_n_s"]),
                                               default=None),
                   **safety)
    for phase in ("HOLD", "TRANSPORT", "PLACE"):
        fingers = result.get("stage_finger_forces", {}).get(phase, {})
        if fingers:
            figures[f"{phase.lower()}_pad_integral_ns"] = sum(data["integral_ns"] for data in fingers.values())
            figures[f"{phase.lower()}_pad_peak_n"] = max(data["peak_n"] for data in fingers.values())
    for key, data in result.get("smoothness", {}).get("loaded_sequence", {}).items():
        if key != "per_joint":
            figures.update({f"{key}_{stat}": value for stat, value in data.items()})
    return figures


def stage_summary(group):
    return {stage: dict(passed=sum(x[stage] for x in group), total=len(group),
                        attempted=sum(x[f"{stage}_attempted"] for x in group),
                        failed_when_attempted=sum(x[f"{stage}_attempted"] and not x[stage] for x in group),
                        failure_rate_all=sum(not x[stage] for x in group)/len(group),
                        failure_rate_if_attempted=(
                            sum(x[f"{stage}_attempted"] and not x[stage] for x in group) /
                            sum(x[f"{stage}_attempted"] for x in group)
                            if any(x[f"{stage}_attempted"] for x in group) else None))
            for stage in STAGES}


def paired(a, b):
    assert a["condition"] == b["condition"] and a["seed"] == b["seed"]
    outcomes = {key: (b[key] - a[key]) if a.get(key) is not None and b.get(key) is not None else None
                for key in ("passed", *STAGES, "safe_stop_count", "safety_guard_stop", "pad_peak_n",
                            "pad_integral_ns", "prelift_xy_max_mm", "hold_clearance_min_mm",
                            "hold_pad_integral_ns", "hold_pad_peak_n", "transport_pad_integral_ns",
                            "transport_pad_peak_n", "place_pad_integral_ns",
                            "hold_slip_max_mm", "transport_slip_max_mm", "hold_rotation_from_prelift_max_deg",
                            "transport_rotation_from_prelift_max_deg", "place_table_peak_n",
                            "simultaneous_soft_events", "any_pad_soft_duration_s",
                            "joint_velocity_rad_s_rms", "joint_accel_rad_s2_rms", "joint_jerk_rad_s3_rms",
                            "pad_force_rate_peak_n_s")}
    return dict(condition=a["condition"], kind=a["kind"], seed=a["seed"],
                fixed_run_id=a["run_id"], tactile_run_id=b["run_id"],
                **{f"tactile_minus_fixed_{key}": delta for key, delta in outcomes.items()})


def digest(path):
    with path.open("rb") as stream:
        checksum = sha256()
        for chunk in iter(lambda: stream.read(1024*1024), b""):
            checksum.update(chunk)
    return checksum.hexdigest()


def audit_run(path, manifest, summary, track, trace):
    telemetry = rows(path / "telemetry.csv")
    dt = summary["dt_s"]
    assert dt == manifest["model"]["timestep_s"] == .002
    assert digest(path / "scene.xml") == manifest["scene_sha256"]
    with np.load(path / "physics.npz", allow_pickle=False) as physics:
        t = physics["times"]
        qpos = physics["qpos"]
    assert len(t) == len(telemetry) == summary["samples"]
    assert qpos.shape == (len(t), summary["model_nq"]) and np.isfinite(qpos).all()
    assert t[0] == 0 and abs(t[-1]-summary["duration_s"]) < 1e-9
    np.testing.assert_allclose(t, np.arange(len(t))*dt, rtol=0, atol=1e-8)
    np.testing.assert_array_equal(t, signal(telemetry, "time_s"))
    np.testing.assert_array_equal(qpos[0], manifest["model"]["qpos0"])
    keys = [f"{prefix}_{digit}_n" for prefix in ("touch", "normal") for digit in DIGITS]
    sensed = values(telemetry, keys)
    assert np.isfinite(sensed).all() and np.min(sensed) >= -1e-9
    if trace:
        track_start = round(float(trace[0]["time_s"])/dt)
        track_slice = slice(track_start, track_start+len(trace))
        np.testing.assert_array_equal(t[track_slice], signal(trace, "time_s"))
        np.testing.assert_array_equal(qpos[track_slice, :29],
                                      values(trace, [key for key in trace[0] if key.startswith("qpos_")]))
        np.testing.assert_array_equal(sensed[track_slice, :5], values(trace, keys[:5]))
        # The first active trace sample shares the final settle tick.
        np.testing.assert_array_equal(sensed[track_slice, 5:], values(trace, [
            f"ball_normal_{digit}_n" for digit in DIGITS]))
        assert len(rows(track.parent / "finger_forces.csv")) == len(trace)
    if summary["passed"]:
        assert summary["physical_completed"] == 1 and summary["abnormal_collisions"] == 0
        assert sensed[:, 5:].max() <= summary["abort_force_n"]
        assert summary["trials"][0]["placement"]["passed"]
    return dict(physics_archive_sha256=digest(path / "physics.npz"), timestamp_and_qpos_match=True,
                sensor_clock_match=True, sample_count=len(t))


def verify_pair(a, b):
    ma, mb = [load(Path(r["relative_path"]) / "manifest.json") for r in (a, b)]
    for key in ("git_head", "menagerie_head", "scene_sha256", "model", "condition", "experiment", "scan_metadata",
                "files_sha256", "software"):
        if ma[key] != mb[key]:
            raise ValueError(f"Pair inputs differ at {key}: {a['condition']['id']}")
    tracks = [next(Path(row["relative_path"]).glob("track_*/"), None) for row in (a, b)]
    assert a["run_id"] != b["run_id"]
    archives_equal = (a["independent_log_checks"]["physics_archive_sha256"]
                      == b["independent_log_checks"]["physics_archive_sha256"])
    result = {"same_scene_and_initial_state": True, "same_planner_files": {},
              "identical_physics_archive": archives_equal}
    visions = [load(Path(row["relative_path"]) / "vision_decisions.json") for row in (a, b)]
    if all(visions):
        assert visions[0][0] == visions[1][0], "first RGB-D scan differs"
        for filename in ("rgb.png", "depth_m.npy", "calibration.json"):
            inputs = [Path(row["relative_path"]) / vision[0]["folder"] / filename
                      for row, vision in zip((a, b), visions)]
            assert digest(inputs[0]) == digest(inputs[1]), filename
        result["same_first_rgbd"] = True
    if all(tracks):
        for filename in ("controller.json", "grasp_target.json", "planned_geometry.json"):
            targets = [load(folder / filename) for folder in tracks if (folder / filename).exists()]
            if len(targets) == 2:
                assert targets[0] == targets[1], filename
            result["same_planner_files"][filename] = len(targets) == 2
        before = [row["stage_start_s"].get("PROBE") for row in (a, b)]
        if all(time is not None for time in before):
            assert abs(before[0] - before[1]) < 1e-9
            blobs = [np.load(Path(row["relative_path"]) / "physics.npz") for row in (a, b)]
            try:
                q = [data["qpos"][data["times"] <= before[0]+1e-9] for data in blobs]
                result["before_probe_max_qpos_abs_difference"] = float(np.max(np.abs(q[0]-q[1])))
                np.testing.assert_array_equal(q[0], q[1])
            finally:
                for data in blobs:
                    data.close()
    return result


def group_plot(output, data):
    names = ["Grasp established", "Free lift", "HOLD 2.2 s", "Transport", "Placed", "Full episode"]
    x = np.arange(len(names))
    fig, ax = plt.subplots(figsize=(10, 4.4), constrained_layout=True)
    for i, (strategy, color) in enumerate(COLORS.items()):
        group = [r for r in data if r["strategy"] == strategy]
        heights = [sum(r[key] for r in group) for key in (*STAGES, "passed")]
        bars = ax.bar(x+(.36*i-.18), [100*h/len(group) for h in heights], .34,
                      color=color, label=LABELS[strategy])
        ax.bar_label(bars, labels=[f"{h}/{len(group)}" for h in heights], padding=3)
    ax.set(ylim=(0, 118), ylabel="Passed (% of all P0 runs)", xticks=x, xticklabels=names)
    ax.legend(loc="upper right", ncol=2)
    fig.savefig(output / "success_rates.png", dpi=180)
    plt.close(fig)


def timeseries(output, groups):
    count = len(groups)
    fig, axes = plt.subplots(count, 5, figsize=(16, 2.45*count), squeeze=False, constrained_layout=True)
    slip, slip_axes = plt.subplots(count, 2, figsize=(10, 2.2*count), squeeze=False, constrained_layout=True)
    for i, (condition, group) in enumerate(groups.items()):
        for strategy, result in group.items():
            track = next(Path(result["relative_path"]).glob("track_*/trajectory.csv"), None)
            trace = rows(track) if track else []
            if not trace:
                continue
            times = signal(trace, "time_s")
            probe = result["stage_start_s"].get("PROBE", times[0])
            for digit, ax in zip(DIGITS, axes[i]):
                ax.plot(times-probe, signal(trace, f"ball_normal_{digit}_n"), lw=.9,
                        color=COLORS[strategy], label=LABELS[strategy])
            for phase, ax in zip(("HOLD", "TRANSPORT"), slip_axes[i]):
                subset = [row for row in trace if row["phase"] == phase]
                if subset:
                    elapsed = signal(subset, "time_s") - result["stage_start_s"][phase]
                    ax.plot(elapsed, signal(subset, "relative_slip_mm"), lw=1.15,
                            color=COLORS[strategy], label=LABELS[strategy])
                else:
                    ax.text(.04, .87 if strategy == "fixed" else .73, f"{LABELS[strategy]} · not reached",
                            transform=ax.transAxes, color=COLORS[strategy], fontsize=8)
        for j, ax in enumerate(axes[i]):
            peak = max((line.get_ydata().max() for line in ax.lines), default=3.)
            ax.axhline(2.4, lw=.55, color="#777777", ls="--")
            ax.axhline(3., lw=.55, color="#8a3744", ls=":")
            ax.set_ylim(0, max(3.2, peak*1.05))
            if j == 0:
                ax.set_ylabel(f"{condition}\nNormal force (N)")
            if i == 0:
                ax.set_title(DIGITS[j].title())
            if i == count-1:
                ax.set_xlabel("Time from PROBE (s)")
        for j, ax in enumerate(slip_axes[i]):
            ax.set_ylabel(f"{condition}\nSlip (mm)" if j == 0 else "Slip (mm)")
            ax.set_ylim(bottom=0)
            if i == 0:
                ax.set_title(("HOLD", "Transport")[j])
            if i == count-1:
                ax.set_xlabel("Time from phase entry (s)")
    axes[0, 0].legend(fontsize=8)
    handles, labels = slip_axes[0, 0].get_legend_handles_labels()
    if handles:
        slip_axes[0, 0].legend(handles, labels, fontsize=8)
    fig.savefig(output / "finger_force_curves.png", dpi=170)
    slip.savefig(output / "carry_slip_curves.png", dpi=170)
    plt.close(fig)
    plt.close(slip)


def dot_plots(output, paired_trials):
    panels = (
        ("pad_peak_n", "Peak of any digit (N)"), ("pad_integral_ns", "Five-digit force integral (N·s)"),
        ("hold_slip_max_mm", "HOLD max slip (mm)"), ("transport_slip_max_mm", "Transport max slip (mm)"),
        ("place_table_peak_n", "Placement table peak (N)"),
        ("joint_velocity_rad_s_rms", "Hand velocity RMS (rad/s)"),
        ("joint_accel_rad_s2_rms", "Hand acceleration RMS (rad/s²)"),
        ("joint_jerk_rad_s3_rms", "Hand jerk RMS (rad/s³)"),
        ("pad_force_rate_peak_n_s", "Max force step rate (N/s)"),
    )
    fig, axes = plt.subplots(3, 3, figsize=(13, 10), constrained_layout=True)
    for ax, (key, label) in zip(axes.ravel(), panels):
        for i, (condition, pair) in enumerate(paired_trials.items()):
            found = [(r["strategy"], r.get(key)) for r in pair.values() if r.get(key) is not None]
            if len(found) == 2:
                ax.plot([value for _, value in found], [i, i], color="#abb4b5", lw=1)
            for strategy, value in found:
                ax.scatter(value, i, color=COLORS[strategy], s=28, zorder=3)
        ax.set(xlabel=label, yticks=range(len(paired_trials)), yticklabels=list(paired_trials))
        ax.invert_yaxis()
        ax.grid(axis="x", alpha=.22)
    for strategy in COLORS:
        axes[0, 0].scatter([], [], color=COLORS[strategy], label=LABELS[strategy])
    axes[0, 0].legend(fontsize=8)
    fig.savefig(output / "paired_outcomes.png", dpi=170)
    plt.close(fig)


def audit_repeat(entry, repeat, path):
    data = analyze_run(path)
    assert data["condition"] == entry["condition"] and data["strategy"] == entry["strategy"]
    assert data["run_id"] != entry["run_id"]
    assert data["passed"] == entry["passed"] and data["physics_samples"] == entry["physics_samples"]
    before = Path(entry["relative_path"])
    assert digest(before / "scene.xml") == digest(path / "scene.xml")
    for name in ("telemetry.csv", "events.csv", "vision_decisions.json", "physics.npz"):
        assert digest(before / name) == digest(path / name), name
    return dict(reference_run_id=entry["run_id"], repeat_run_id=data["run_id"], repeat_path=str(path),
                identical_physics_telemetry_and_vision=True, result=repeat)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--runs", nargs="+", required=True, type=Path)
    parser.add_argument("--repeat", type=Path)
    args = parser.parse_args()
    output = args.output
    trials = [analyze_run(path) for path in args.runs]
    metrics = [flatten(run) for run in trials]
    groups, full_groups = {}, {}
    for run, item in zip(trials, metrics):
        condition, strategy = item["condition"], item["strategy"]
        if strategy in groups.setdefault(condition, {}):
            raise ValueError(f"Duplicate analysis input for {condition}/{strategy}")
        groups[condition][strategy] = item
        full_groups.setdefault(condition, {})[strategy] = run
    deltas, verified = [], {}
    for condition, group in groups.items():
        deltas.append(paired(group["fixed"], group["tactile"]))
        verified[condition] = verify_pair(full_groups[condition]["fixed"], full_groups[condition]["tactile"])
    p0 = [item for item in metrics if item["kind"] in ("xy", "yaw", "vision")]
    primary_groups = {key: value for key, value in groups.items() if value["fixed"] in p0}
    assert len(primary_groups) >= 5 and all(item["continuous_physics_clock"] for item in trials)
    assert len({item["run_id"] for item in trials}) == len(trials)
    distinct_inputs = set()
    for group in primary_groups.values():
        manifest = load(Path(group["fixed"]["relative_path"]) / "manifest.json")
        distinct_inputs.add((tuple(manifest["model"]["qpos0"][-7:]),
                             tuple(manifest["condition"].get("approach_bias_m", [0., 0., 0.]))))
    assert len(distinct_inputs) == len(primary_groups)
    count = {strategy: stage_summary([x for x in p0 if x["strategy"] == strategy]) for strategy in COLORS}
    for strategy in COLORS:
        select = [x for x in p0 if x["strategy"] == strategy]
        count[strategy]["full_episode"] = dict(passed=sum(x["passed"] for x in select), total=len(select))
    finger_rows, stage_finger_rows, finger_deltas = [], [], []
    for result in trials:
        key = dict(run_id=result["run_id"], condition=result["condition"]["id"], strategy=result["strategy"])
        for digit, statistics in result.get("fingers", {}).items():
            finger_rows.append(dict(**key, digit=digit, **{k: v for k, v in statistics.items()
                               if k not in ("soft_intervals", "force_rate_n_s")},
                               **{f"force_rate_{k}_n_s": v for k, v in (statistics["force_rate_n_s"] or {}).items()}))
        for phase, fingers in result.get("stage_finger_forces", {}).items():
            for digit, stats in fingers.items():
                stage_finger_rows.append(dict(**key, phase=phase, digit=digit, peak_n=stats["peak_n"],
                                             mean_n=stats["mean_n"], p95_n=stats["p95_n"],
                                             integral_ns=stats["integral_ns"], soft_events=stats["soft_events"]))
    for condition, group in full_groups.items():
        for digit in DIGITS:
            a, b = (group[strategy].get("fingers", {}).get(digit, {}) for strategy in COLORS)
            finger_deltas.append(dict(condition=condition, digit=digit, **{
                f"tactile_minus_fixed_{key}": b[key]-a[key] if key in a and key in b else None
                for key in ("peak_n", "mean_n", "p95_n", "integral_ns", "soft_events", "soft_duration_s")
            }))
    repeats = []
    if args.repeat:
        entry = full_groups["nominal"]["tactile"]
        repeats.append(audit_repeat(entry, "deterministic nominal B repeat", args.repeat))
    save_json(output / "results.json", dict(p0_counts=count, pair_checks=verified, paired_deltas=deltas,
                                           trials=trials, deterministic_repeats=repeats))
    save_csv(output / "runs.csv", metrics)
    save_csv(output / "paired_deltas.csv", deltas)
    save_csv(output / "finger_statistics.csv", finger_rows)
    save_csv(output / "finger_stage_statistics.csv", stage_finger_rows)
    save_csv(output / "finger_paired_deltas.csv", finger_deltas)
    group_plot(output, p0)
    timeseries(output, full_groups)
    dot_plots(output, primary_groups)


if __name__ == "__main__":
    main()
