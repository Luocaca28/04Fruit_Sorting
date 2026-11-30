#!/usr/bin/env python3
"""Read the archived V2 formal trials and reproduce the V3 predecessor diagnosis."""

import argparse
import json
from pathlib import Path
import sys
import xml.etree.ElementTree as ET

import matplotlib
matplotlib.use("Agg")
from matplotlib import pyplot as plt
from matplotlib.ticker import MaxNLocator
import numpy as np
import pandas as pd
from scipy.optimize import linprog
from scipy.spatial.transform import Rotation

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "src"))
from fruit_sorting.control.grasp_geometry import build_grasp_geometry


DIGITS = ("thumb", "index", "middle", "ring", "pinky")
STRATEGIES = {"repaired": "Repaired", "ours_v1": "Ours-V1", "ours_v2": "Ours-V2"}
COLORS = ("#0072b2", "#009e73", "#d55e00")
BATCHES = ("formal_standard", "formal_challenge", "formal_geometry")
ALLOCATION_COLUMNS = (
    "force_residual_n", "torque_residual_nm", "margin_n", "observed_friction_margin_n",
    "observed_force_residual_n", "observed_torque_residual_nm", "solve_us",
)


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def columns(prefix, axes="xyz"):
    return [f"{prefix}_{axis}" for axis in axes]


def names(template):
    return [template.format(d=digit) for digit in DIGITS]


def index_trials(source):
    trials = []
    for name in BATCHES:
        folder = source / f"wrench_v2_{name}"
        index = pd.read_csv(folder / "summary.csv", keep_default_na=False)
        for column in ("pulse_start_s", "pulse_end_s"):
            index[column] = pd.to_numeric(index[column], errors="coerce")
        index["batch"] = name
        index["path"] = index["trace_folder"].map(lambda path: folder / path)
        trials.append(index)
    return pd.concat(trials, ignore_index=True)


def tactile_trial(trial, active_n):
    data = pd.read_csv(trial.path / "five_finger_state.csv")
    active = data[names("{d}_normal_n")].to_numpy() >= active_n
    normal = np.stack([data[columns(f"{d}_normal_world")].to_numpy() for d in DIGITS], axis=1)
    opposition = -np.einsum("bik,bjk->bij", normal, normal)
    eligible = active[:, :, None] & active[:, None, :] & ~np.eye(5, dtype=bool)
    data["contact_mask"] = active @ (2 ** np.arange(5))
    data["active_at_allocation_threshold"] = active.sum(axis=1)
    data["active_opposition"] = np.max(np.where(eligible, opposition, 0), axis=(1, 2))
    return data


def allocations(trial, tactile):
    wrench = pd.read_csv(trial.path / "wrench_state.csv")
    solves = wrench.loc[wrench.solve_us.notna()].copy()
    # V1 provides a sampled report time and solver accounting without a separate timestamp.
    solves["call_time_s"] = solves.allocation_time_s.fillna(solves.time_s)
    previous = np.searchsorted(tactile.time_s, solves.call_time_s + 1e-7, side="right") - 1
    if (previous < 0).any():
        raise ValueError(f"Allocation preceded tactile logging in {trial.path}")
    sampled = tactile.iloc[previous]
    solves["effective_fingers"] = sampled.effective_fingers.to_numpy()
    solves["active_at_allocation_threshold"] = sampled.active_at_allocation_threshold.to_numpy()
    solves["contact_mask"] = sampled.contact_mask.to_numpy()
    solves["tactile_phase"] = sampled.phase.to_numpy()
    solves["tactile_solver_status"] = sampled.solver_status.to_numpy()
    solves["tactile_age_ms"] = (solves.call_time_s - sampled.time_s.to_numpy()) * 1e3
    solves["normalized_force_error"] = solves.force_residual_n / solves.estimated_weight_n
    return solves


def end_reason(trial):
    return {field: getattr(trial, field) for field in
            ("fruit", "mango_case", "condition", "seed", "strategy", "success", "failure_phase", "failure_reason")}


def slack_statistics(trials, config, output):
    all_calls, all_runs = [], []
    for trial in trials.loc[trials.strategy.eq("ours_v2")].itertuples():
        if not trial.wrench_solve_samples:
            continue
        tactile = tactile_trial(trial, config["allocation"]["active_n"])
        calls = allocations(trial, tactile)
        if len(calls) != trial.wrench_solve_samples:
            raise ValueError(f"Archived solve count differs for {trial.path}")
        for field, value in end_reason(trial).items():
            calls[field] = value
        calls["batch"] = trial.batch
        calls["trace_folder"] = trial.trace_folder
        calls["duration_s"] = trial.duration_s
        if trial.fruit == "mango":
            event_file = trial.path / "events.csv"
        else:
            event_file = trial.path / "grasp_events.csv"
        events = pd.read_csv(event_file)
        recovery = events.loc[events.state.eq("RECOVERY") & events.event.eq("enter"), "time_s"]
        failed = events.loc[events.event.eq("failure") | events.state.eq("FAILED"), "time_s"]
        calls["first_recovery_s"] = recovery.min()
        calls["first_logged_failure_s"] = failed.min()
        calls["call_interval_ms"] = calls.allocation_time_s.diff() * 1e3
        calls["normalized_torque_error"] = (
            calls.torque_residual_nm / (calls.estimated_weight_n * config["wrench"]["moment_arm_m"])
        )
        all_calls.append(calls)
        period = config["wrench"]["allocation_period_s"]
        new_episode = calls.status.ne(calls.status.shift()) | calls.allocation_time_s.diff().gt(period + .002)
        for _, run in calls.groupby(new_episode.cumsum()):
            if run.status.iloc[0] != "relaxed":
                continue
            first, last = run.iloc[0], run.iloc[-1]
            all_runs.append(dict(
                **end_reason(trial), batch=trial.batch, trace_folder=trial.trace_folder,
                start_s=first.allocation_time_s, end_s=last.allocation_time_s,
                span_s=last.allocation_time_s-first.allocation_time_s,
                start_phase=first.tactile_phase, end_phase=last.tactile_phase, n=len(run),
                end_to_recovery_s=first.first_recovery_s-last.allocation_time_s,
                end_to_failure_s=first.first_logged_failure_s-last.allocation_time_s,
                peak_force_error_n=run.force_residual_n.max(),
                peak_torque_error_nm=run.torque_residual_nm.max(),
                min_effective_fingers=run.effective_fingers.min(),
                min_observed_margin_n=run.observed_friction_margin_n.min(),
            ))
    calls = pd.concat(all_calls, ignore_index=True)
    runs = pd.DataFrame(all_runs)
    expected = {"balanced": 3974, "relaxed": 2168, "fallback": 1}
    if calls.status.value_counts().to_dict() != expected:
        raise ValueError(f"Expected {expected}, found {calls.status.value_counts().to_dict()}")
    relevant = [
        "batch", "trace_folder", "fruit", "mango_case", "condition", "seed", "success", "failure_phase",
        "time_s", "allocation_time_s", "tactile_phase", "phase", "status", "effective_fingers",
        "active_at_allocation_threshold", "contact_mask", "first_recovery_s", "first_logged_failure_s",
        "tactile_age_ms", "call_interval_ms", "opposition", "rotation_index", "center_source",
        "estimated_weight_n", "peak_target_n",
        "normalized_force_error", "normalized_torque_error", *ALLOCATION_COLUMNS,
    ]
    calls[relevant].to_csv(output / "v2_solver_calls.csv", index=False)
    runs.to_csv(output / "v2_relaxed_episodes.csv", index=False)
    report = []
    for group in ("fruit", "phase", "tactile_phase", "condition", "success"):
        for key, chunk in calls.groupby(group, dropna=False):
            for status, subset in chunk.groupby("status"):
                info = dict(group=group, value=key, status=status, calls=len(subset), total_calls=len(chunk),
                            rate=len(subset)/len(chunk), trials=subset.trace_folder.nunique())
                for metric in (*ALLOCATION_COLUMNS, "effective_fingers", "active_at_allocation_threshold",
                               "normalized_force_error", "normalized_torque_error"):
                    values = subset[metric]
                    info.update({
                        f"{metric}_n": values.count(), f"{metric}_median": values.median(),
                        f"{metric}_p95": values.quantile(.95), f"{metric}_max": values.max(),
                    })
                report.append(info)
    pd.DataFrame(report).to_csv(output / "v2_solver_groups.csv", index=False)
    return calls, runs


def round_trace(path, mango=False):
    kinematics = ("phase", "time_s", "hand_vertical_support_n", "ball_table_normal_n", "ball_clearance_mm",
                  "opposing_pad_cosine", "max_penetration_mm")
    vectors = (columns("wrist_m") + columns("ball_m") + columns("ball_rel_wrist_m") +
               columns("ball_quat", "wxyz") + columns("wrist_quat", "wxyz") + columns("ball_v_m_s"))
    selected = {*kinematics, *vectors, *names("ball_normal_{d}_n"), *names("ball_tangent_norm_sum_{d}_n")}
    return pd.read_csv(path / ("trajectory.csv" if mango else "grasp_trajectory.csv"),
                       usecols=lambda column: column in selected or column.startswith(("ctrl_", "qpos_", "qvel_")))


def maximum_support(geometry, mu, high, direction):
    """Maximize a force along direction with zero moment and nonnegative 8-cone ray loads."""
    directions = np.arange(8) * np.pi / 4
    rays = np.vstack((np.ones(8), mu*np.cos(directions), mu*np.sin(directions)))
    count = len(geometry.fingers)
    local = np.kron(np.eye(count), rays)
    wrench = geometry.matrix @ local
    normal = geometry.normal_map() @ local
    optimum = linprog(np.r_[np.zeros(8 * count), -1.],
                      A_eq=np.column_stack((wrench, -np.r_[direction, np.zeros(3)])),
                      b_eq=np.zeros(6),
                      A_ub=np.column_stack((normal, np.zeros(5))), b_ub=high,
                      bounds=(0., None), method="highs")
    if not optimum.success:
        raise ValueError(f"Capacity LP failed without certifying zero capacity: {optimum.message}")
    if np.max(np.abs(wrench @ optimum.x[:-1] - np.r_[direction, np.zeros(3)] * optimum.x[-1])) > 1e-6:
        raise ValueError("Capacity LP did not reproduce its wrench equality")
    return max(0., float(optimum.x[-1]))


def shape_and_friction(trial, suite):
    if trial.fruit == "mango":
        catalog = read_json(ROOT / "configs/fruits/mango/catalog.json")
        weight = read_json(trial.path / "grasp_target.json")["support_weight_N"]
        condition = suite["conditions"][trial.condition].get("model", {})
        return weight, catalog["physics"]["pad_friction"][0] * condition.get("sliding_scale", 1.)
    model = ET.parse(trial.path / "grasp.xml")
    node = model.find(".//geom[@name='fruit_collision']")
    return float(node.attrib["mass"]) * 9.81, float(node.attrib["friction"].split()[0])


def snapshot_capacity(trial, tactile, raw, points, time, name, suite, *, lateral_force=0.):
    sample = tactile.iloc[(tactile.time_s-time).abs().argmin()]
    frame = raw.iloc[(raw.time_s-sample.time_s).abs().argmin()]
    selection = points.loc[np.isclose(points.time_s, sample.time_s, rtol=0., atol=1e-7)]
    contacts = selection.loc[selection.normal_n.ge(suite["wrench"]["point_floor_n"])]
    geometry = build_grasp_geometry(contacts[columns("world_m")], contacts[columns("normal_world")],
                                    [DIGITS.index(d) for d in contacts.finger], frame[columns("ball_m")])
    weight, mu = shape_and_friction(trial, suite)
    cap = suite["allocation"]["common_pad_cap_n"]
    available_n = frame[names("ball_normal_{d}_n")].to_numpy(float)
    target_n = sample[names("{d}_target_n")].to_numpy(float)
    pose_dt = .02
    clock = raw.time_s.to_numpy()
    wrist = raw[columns("wrist_m")].to_numpy()
    sample_xyz = lambda at: np.array([np.interp(at, clock, axis) for axis in wrist.T])
    center_time = float(frame.time_s)
    acceleration = (sample_xyz(center_time+pose_dt) - 2*sample_xyz(center_time)
                    + sample_xyz(center_time-pose_dt))/pose_dt**2
    goal = weight * (acceleration / 9.81 + [0., 0., 1.])
    support = dict(
        **end_reason(trial), snapshot=name, requested_s=time, sample_s=sample.time_s, phase=frame.phase,
        weight_n=weight, simulation_mu=mu, safety_cap_n=cap, contacts=len(contacts),
        active_digits="/".join(sorted(set(contacts.finger), key=DIGITS.index)), opposition=geometry.opposition,
        rotation_index=geometry.rotation_index(suite["wrench"]["moment_arm_m"]),
        actual_vertical_support_n=frame.hand_vertical_support_n, table_support_n=frame.ball_table_normal_n,
        measured_normal_total_n=available_n.sum(), acceleration_norm_m_s2=np.linalg.norm(acceleration),
        wrist_ax_m_s2=acceleration[0], wrist_ay_m_s2=acceleration[1], wrist_az_m_s2=acceleration[2],
        wrist_following_demand_n=np.linalg.norm(goal),
    )
    for bound, high in (("safety", np.full(5, cap)), ("measured", np.minimum(available_n, cap)),
                        ("target", np.minimum(target_n, cap))):
        if not np.isfinite(high).all():
            continue
        for mode, directional in (("static", np.array([0., 0., 1.])), ("wrist", goal/np.linalg.norm(goal))):
            support[f"{bound}_max_{mode}_n"] = maximum_support(geometry, mu, high, directional)
        if lateral_force:
            direction = np.array([0., lateral_force, weight])
            direction /= np.linalg.norm(direction)
            support[f"{bound}_max_pulse_wrench_n"] = maximum_support(geometry, mu, high, direction)
    support["prior_max_static_safety_n"] = maximum_support(
        geometry, suite["allocation"]["friction_prior"], np.full(5, cap), np.array([0., 0., 1.]))
    support["pulse_wrench_demand_n"] = np.hypot(weight, lateral_force)
    return support


def timing_summary(data, raw, events, calls, trial, active_n):
    t0 = trial.pulse_start_s
    pre = data.loc[data.time_s.lt(t0) & data.time_s.ge(t0-.10)]
    window = data.loc[data.time_s.between(t0-1e-7, t0+.5)]
    raw_window = raw.loc[raw.time_s.between(t0-1e-7, trial.pulse_end_s+1e-7)]
    geometry_active = raw_window[names("ball_normal_{d}_n")].to_numpy() >= active_n
    t = raw_window.time_s.to_numpy()
    first = lambda mask: 1e3*(t[mask][0]-t0) if np.any(mask) else np.nan
    event_time = lambda mask: 1e3*(events.loc[mask, "time_s"].min()-t0)
    exposure = data.loc[data.time_s.between(t0-1e-7, trial.pulse_end_s+1e-7)]
    stats = dict(
        **end_reason(trial), onset_s=t0, offset_s=trial.pulse_end_s,
        first_tactile_pulse_ms=1e3*(data.loc[data.disturbance_active, "time_s"].min()-t0),
        last_pre_total_n=pre.normal_total_n.iloc[-1], pre_mean_normal_n=pre.normal_total_n.mean(),
        min_total_normal_during_pulse_n=raw_window[names("ball_normal_{d}_n")].sum(axis=1).min(),
        min_effective_fingers_during_pulse=int(geometry_active.sum(axis=1).min()),
        active_mask_transitions_during_pulse=int(np.any(np.diff(geometry_active, axis=0), axis=1).sum()),
        first_three_or_fewer_ms=first(geometry_active.sum(axis=1)<=3),
        first_two_or_fewer_ms=first(geometry_active.sum(axis=1)<=2),
        first_slip_warning_ms=event_time(events.event.eq("slip_risk") & events.time_s.ge(t0)),
        recovery_ms=event_time(events.state.eq("RECOVERY") & events.event.eq("enter") & events.time_s.ge(t0)),
        failure_ms=event_time(events.event.eq("failure") & events.time_s.ge(t0)),
        first_relaxed_ms=1e3*(calls.loc[calls.status.eq("relaxed") & calls.allocation_time_s.ge(t0-1e-7),
                                      "allocation_time_s"].min()-t0),
        peak_rel_translation_pulse_mm=exposure.delta_position_mm.max(),
        peak_rel_rotation_pulse_deg=exposure.delta_rotation_deg.max(),
        peak_rel_translation_500ms_mm=window.delta_position_mm.max(),
        peak_rel_rotation_500ms_deg=window.delta_rotation_deg.max(),
        raw_peak_normal_during_pulse_n=raw_window[names("ball_normal_{d}_n")].max().max(),
        raw_peak_normal_500ms_n=raw.loc[raw.time_s.between(t0,t0+.5),names("ball_normal_{d}_n")].max().max(),
    )
    for i, digit in enumerate(DIGITS):
        stats.update({
            f"{digit}_first_below_active_ms": first(~geometry_active[:, i]),
            f"{digit}_pre_tangent_n": pre[f"{digit}_tangent_n"].iloc[-1],
            f"{digit}_pre_normal_n": pre[f"{digit}_normal_n"].iloc[-1],
            f"{digit}_pre_utilization": pre[f"{digit}_friction_utilization"].iloc[-1],
            f"{digit}_pre_target_n": pre[f"{digit}_target_n"].iloc[-1],
            f"{digit}_target_range_during_pulse_n": exposure[f"{digit}_target_n"].max()
            - exposure[f"{digit}_target_n"].min(),
            f"{digit}_min_force_rate_n_s": exposure[f"{digit}_force_rate_n_s"].min(),
        })
    return stats


def rel_pose(raw, t0):
    """Wrist-frame fruit pose relative to the last unperturbed physics step."""
    # The raw position is logged in the wrist frame. Raw orientations are world quaternions.
    pos = raw[columns("ball_rel_wrist_m")].to_numpy()
    rotations = {}
    for body in ("ball", "wrist"):
        quaternion = raw[columns(f"{body}_quat", "xyzw")].to_numpy()
        rotations[body] = Rotation.from_quat(quaternion)
    relative = rotations["wrist"].inv() * rotations["ball"]
    start = np.searchsorted(raw.time_s, t0-1e-7) - 1
    raw["delta_position_mm"] = 1e3*np.linalg.norm(pos-pos[start], axis=1)
    raw["delta_rotation_deg"] = np.rad2deg((relative[start].inv() * relative).magnitude())


def actuator_rows(raw, trial, events):
    t0 = trial.pulse_start_s
    events = events.loc[events.state.eq("RECOVERY") & events.event.eq("enter"), "time_s"]
    until = min(t0+.30, events.min()) if len(events) else t0+.30
    interval = raw.loc[raw.time_s.between(t0-1e-7, until)]
    model = ET.parse(trial.path / "grasp.xml")
    rows = []
    for node in model.findall("./actuator/general"):
        name = node.attrib["name"]
        if not name.startswith("wave_left_"):
            continue
        command = interval[f"ctrl_{name}_rad"]
        joint = interval[f"qpos_{name}_rad"]
        velocity = interval[f"qvel_{name}_rad_s"]
        lower, upper = map(float, node.attrib["ctrlrange"].split())
        f_min, f_max = map(float, node.attrib["forcerange"].split())
        gain = float(node.attrib["gainprm"].split()[0])
        offset, stiffness, damping = map(float, node.attrib["biasprm"].split())
        inferred = gain*command + offset + stiffness*joint + damping*velocity
        rows.append(dict(
            seed=trial.seed, strategy=trial.strategy, actuator=name, raw_samples=len(interval),
            window_end_ms=(until-t0)*1e3, range_lo_rad=lower, range_hi_rad=upper,
            cmd_min_rad=command.min(), cmd_max_rad=command.max(),
            peak_tracking_error_rad=(command-joint).abs().max(),
            at_cmd_limit_fraction=((command <= lower+3e-5) | (command >= upper-3e-5)).mean(),
            inferred_force_limit_fraction=((inferred <= f_min) | (inferred >= f_max)).mean(),
        ))
    return rows


def plot_apple(by_trial, output):
    for seed in sorted({key[0] for key in by_trial}):
        fig, axes = plt.subplots(5, 3, figsize=(11, 8), sharex=True, sharey="row", layout="constrained")
        fig.suptitle(f"Apple · −0.50 N world Y pulse · seed {seed}")
        for i, (strategy, label) in enumerate(STRATEGIES.items()):
            tactile, raw, calls, trial, events = by_trial[seed, strategy]
            for j, digit in enumerate(DIGITS):
                axis = axes[j, i]
                axis.plot(raw.relative_ms, raw[f"ball_normal_{digit}_n"], c=COLORS[0], lw=1.0, label="Normal")
                axis.plot(raw.relative_ms, raw[f"ball_tangent_norm_sum_{digit}_n"], c=COLORS[2],
                          lw=.85, alpha=.8, label="Tangential magnitude")
                axis.step(tactile.relative_ms, tactile[f"{digit}_target_n"], where="post", c="#292c34",
                          lw=1.0, ls="--", label="Normal target")
                if i == 0:
                    axis.set_ylabel(f"{digit.title()} (N)")
                axis.set_xlim(-60, 305)
                decorate(axis, trial, events)
            axes[0, i].set_title(label)
            axes[-1, i].set_xlabel("Time since pulse onset (ms)")
        for axis in axes[:, 0]:
            axis.set_ylim(bottom=0.)
        axes[0, 0].legend(loc="upper right", fontsize=8)
        save(fig, output, f"apple_050_five_fingers_{seed}")

        fig, axes = plt.subplots(6, 3, figsize=(11, 9), sharex=True, sharey="row", layout="constrained")
        fig.suptitle(f"Apple · contact, motion and solver timing · seed {seed}")
        for i, (strategy, label) in enumerate(STRATEGIES.items()):
            tactile, raw, calls, trial, events = by_trial[seed, strategy]
            x = tactile.relative_ms
            axes[0, i].step(x, tactile.effective_fingers, c=COLORS[0], where="post", label="Effective count")
            right = axes[0, i].twinx()
            right.plot(x, tactile.active_opposition, c=COLORS[2], lw=1., label="Opposition")
            right.set_ylim(0., 1.03)
            right.tick_params(axis="y", colors=COLORS[2], labelsize=7, labelright=i == 2)
            if i == 2:
                right.set_ylabel("Opposition", color=COLORS[2], fontsize=9)
            for digit, color in zip(DIGITS, (*COLORS, "#a8528a", "#7d5900")):
                axes[1, i].plot(x, tactile[f"{digit}_friction_utilization"], color=color, lw=1., label=digit.title())
                axes[2, i].plot(x, tactile[f"{digit}_force_rate_n_s"], color=color, lw=.8)
            axes[1, i].axhline(1., color=".4", ls=":", lw=.8)
            axes[3, i].plot(raw.relative_ms, raw.delta_position_mm, c=COLORS[0], lw=1.1)
            axes[4, i].plot(raw.relative_ms, raw.delta_rotation_deg, c=COLORS[0], lw=1.1)
            row = axes[5, i]
            if strategy == "ours_v2":
                for status, part in calls.groupby("status"):
                    color = COLORS[2] if status == "relaxed" else COLORS[0]
                    t = (part.allocation_time_s-trial.pulse_start_s)*1e3
                    row.scatter(t, part.force_residual_n, c=color, s=16, label=status.title(), zorder=3)
                torque = row.twinx()
                torque.scatter((calls.allocation_time_s-trial.pulse_start_s)*1e3,
                               calls.torque_residual_nm*1e3, marker="x", c="#77509a", s=15)
                torque.tick_params(axis="y", colors="#77509a", labelsize=7)
                torque.set_ylabel("Moment error (mNm)", color="#77509a", fontsize=9)
                row.legend(loc="upper left", fontsize=8, frameon=False)
            elif strategy == "ours_v1":
                row.plot(calls.relative_ms, np.zeros(len(calls)),
                         "|", c=COLORS[1], label="V1 sampled allocation")
                row.legend(loc="upper left", fontsize=8, frameon=False)
            axes[0, i].set_title(label)
            axes[-1, i].set_xlabel("Time since pulse onset (ms)")
            for axis in axes[:, i]:
                axis.set_xlim(-60, 305)
                decorate(axis, trial, events)
        axes[-1, 0].set_ylim(bottom=-.025)
        for axis, label in zip(axes[:, 0], ("Effective fingers", "Friction utilization", "Normal rate (N/s)",
                                           "Relative shift (mm)", "Relative turn (°)", "V2 force error (N)")):
            axis.set_ylabel(label)
        axes[0, 0].yaxis.set_major_locator(MaxNLocator(integer=True))
        axes[1, 0].legend(loc="upper left", ncol=3, fontsize=7)
        save(fig, output, f"apple_050_contact_motion_solver_{seed}")


def decorate(axis, trial, events):
    axis.axvspan(0., (trial.pulse_end_s-trial.pulse_start_s)*1e3, color="#f2d9a2", alpha=.4, lw=0, zorder=0)
    recover = events.loc[events.state.eq("RECOVERY") & events.event.eq("enter"), "relative_ms"]
    failed = events.loc[events.event.eq("failure"), "relative_ms"]
    for value, style in ((recover.min(), "--"), (failed.min(), ":")):
        if pd.notna(value):
            axis.axvline(value, color=".35", ls=style, lw=.9, zorder=1)
    axis.grid(axis="y", alpha=.20)
    axis.spines[["top", "right"]].set_visible(False)


def save(fig, output, name):
    for ext in ("png", "svg"):
        fig.savefig(output / f"{name}.{ext}", dpi=170)
    plt.close(fig)


def plot_slack(calls, runs, output):
    fig, axes = plt.subplots(1, 2, figsize=(10.4, 4.3), layout="constrained")
    counts = pd.crosstab(calls.phase, calls.status)
    counts = counts.reindex(["SUPPORT_CHECK", "LIFT", "HOLD", "TRANSPORT", "RECOVERY", "PLACE", "RELEASE"]).dropna()
    colors = {"balanced": COLORS[0], "relaxed": COLORS[2], "fallback": "#62646e"}
    counts.plot.barh(stacked=True, ax=axes[0], color=[colors[s] for s in counts.columns], width=.65)
    axes[0].invert_yaxis()
    axes[0].set(xlabel="Logged solver calls", ylabel="")
    axes[0].legend(frameon=False)
    for success, color, label in ((True, COLORS[0], "Task succeeded"), (False, COLORS[2], "Task failed")):
        subset = np.sort(runs.loc[runs.success.eq(success), "span_s"].to_numpy())
        axes[1].step(subset, np.arange(1, len(subset)+1)/len(subset), where="post", color=color,
                     label=f"{label} (n={len(subset)} episodes)")
    axes[1].set(xlabel="Relaxed episode span (s)", ylabel="Cumulative proportion")
    axes[1].legend(frameon=False, loc="lower right")
    for axis in axes:
        axis.spines[["top", "right"]].set_visible(False)
        axis.grid(axis="x", alpha=.2)
    save(fig, output, "v2_relaxation_phases_and_duration")


def diagnose(trials, suite, output):
    apple, timing, actuators, capacity = {}, [], [], []
    data_out, raw_out, calls_out, events_out = [], [], [], []
    active_n = suite["allocation"]["active_n"]
    apple_rows = trials.condition.eq("pulse_050") & trials.fruit.eq("apple")
    low_rows = trials.condition.eq("friction_070")
    trials.loc[low_rows].drop(columns="path").to_csv(output / "friction_070_trials.csv", index=False)
    for trial in trials.loc[apple_rows | low_rows].itertuples():
        mango = trial.fruit == "mango"
        tactile = tactile_trial(trial, active_n)
        raw = round_trace(trial.path, mango)
        events = pd.read_csv(trial.path / ("events.csv" if mango else "grasp_events.csv"))
        point_path = trial.path / "fruit_pad_points.csv"
        if point_path.is_file():
            points = pd.read_csv(point_path)
        else:
            if raw[names("ball_normal_{d}_n")].max().max() >= suite["wrench"]["point_floor_n"]:
                raise ValueError(f"Missing loaded pad point records in {trial.path}")
            points = pd.DataFrame(columns=["time_s", "normal_n", "finger",
                                           *columns("world_m"), *columns("normal_world")])
        if trial.condition == "pulse_050":
            t0 = trial.pulse_start_s
            rel_pose(raw, t0)
            tactile = pd.merge_asof(tactile, raw[["time_s", "delta_position_mm", "delta_rotation_deg"]],
                                    on="time_s", direction="nearest", tolerance=.001)
            calls = allocations(trial, tactile)
            timing.append(timing_summary(tactile, raw, events, calls, trial, active_n))
            actuators.extend(actuator_rows(raw, trial, events))
            tactile = tactile.loc[tactile.time_s.between(t0-.10, t0+.51)].copy()
            raw = raw.loc[raw.time_s.between(t0-.10, t0+.51)].copy()
            calls = calls.loc[calls.call_time_s.between(t0-.10, t0+.51)].copy()
            events = events.loc[events.time_s.between(t0-.10, t0+.51)].copy()
            for frame, time_col, export in ((tactile, "time_s", data_out), (raw, "time_s", raw_out),
                                            (calls, "call_time_s", calls_out),
                                            (events, "time_s", events_out)):
                frame["relative_ms"] = (frame[time_col]-t0)*1e3
                frame["seed"], frame["strategy"] = trial.seed, trial.strategy
                export.append(frame)
            apple[trial.seed, trial.strategy] = tactile, raw, calls, trial, events
            snapshots = [(t0-.012, "pre_pulse"), (t0+.028, "pulse_28ms"), (t0+.078, "pulse_78ms"),
                         (t0+.148, "pulse_148ms"), (t0+.208, "post_pulse_208ms")]
            for time, name in snapshots:
                capacity.append(snapshot_capacity(trial, tactile, raw, points, time, name, suite,
                                                  lateral_force=.50 if time < trial.pulse_end_s else 0.))
        else:
            states = events.loc[events.event.eq("enter")].groupby("state").time_s.min().to_dict()
            warnings = events.loc[events.event.isin(["warning", "slip_risk"])]
            record = []
            if trial.fruit == "apple":
                check = states["SUPPORT_CHECK"]
                record.extend([(check, "support_check_entry"), (check+.20, "support_check_200ms"),
                               (check+.32, "support_check_320ms")])
            elif trial.fruit == "tomato":
                hold = states["HOLD"]
                slip = warnings.loc[warnings.event.eq("slip_risk"), "time_s"].min()
                record.extend([(states["LIFT"], "lift_entry"), (hold+.20, "hold_200ms"),
                               (slip-.03, "before_slip_warning"), (slip+.04, "after_slip_warning")])
            elif "LIFT" in states:
                lift = states["LIFT"]
                early_warning = warnings.loc[warnings.reason.eq("relative slip"), "time_s"].min()
                transfer = events.loc[events.event.eq("adaptive_load_transfer"), "time_s"].min()
                record.extend([(lift, "lift_entry"), (transfer, "hand_load_transfer"),
                               (early_warning-.03, "before_slip_warning"), (early_warning+.04, "after_slip_warning")])
            else:
                # The pre-shape collision terminated before load acquisition.
                record.append((raw.time_s.iloc[-1], "preshape_terminal"))
            for time, name in record:
                if pd.notna(time):
                    capacity.append(snapshot_capacity(trial, tactile, raw, points, time, name, suite))
    for frames, filename in ((data_out, "apple_tactile_timeline"), (raw_out, "apple_physics_timeline"),
                             (calls_out, "apple_calls_timeline"), (events_out, "apple_events_timeline")):
        pd.concat(frames, ignore_index=True).to_csv(output / f"{filename}.csv", index=False)
    pd.DataFrame(timing).to_csv(output / "apple_pulse_summary.csv", index=False)
    pd.DataFrame(actuators).to_csv(output / "apple_actuator_summary.csv", index=False)
    pd.DataFrame(capacity).to_csv(output / "contact_support_capacity.csv", index=False)
    plot_apple(apple, output)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True,
                        help="Directory containing the three extracted wrench_v2_formal_* batches")
    parser.add_argument("--output", type=Path, default=ROOT / "outputs/sharpa/trwo_v3_diagnosis")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    suite = read_json(args.source / "wrench_v2_formal_challenge" / "experiment_config.json")["suite"]
    trials = index_trials(args.source)
    if len(trials) != 150 or trials.strategy.value_counts().to_dict() != dict.fromkeys(STRATEGIES, 50):
        raise ValueError("The extracted formal batches should contain 150 trials, 50 per strategy")
    matplotlib.rcParams["svg.fonttype"] = "none"
    calls, runs = slack_statistics(trials, suite, args.output)
    diagnose(trials, suite, args.output)
    plot_slack(calls, runs, args.output)


if __name__ == "__main__":
    main()
