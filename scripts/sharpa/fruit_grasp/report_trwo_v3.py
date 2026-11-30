"""Compare matched TRWO-V3 trials and render recorded strong-pulse replays."""

import argparse
from collections import defaultdict
from contextlib import ExitStack
import json
from os.path import relpath
from pathlib import Path
import shutil
import subprocess

import numpy as np

from report_wrench_v2 import (
    DELTA_FIELDS, DIGITS, IDENTITY, MATCH_FIELDS, METRICS, MILESTONES, PAIR_IDENTITY,
    PHASE_METRICS, V1, V2, WRENCH_FIELDS, aggregate_trials, case_name, grouping,
    load_trials, number, paired_summary, phase_peaks, plt, read_csv, save, select,
    series, slug, success, wrench_summary, write_csv,
)

REPAIRED, V3 = "repaired", "ours_v3"
MAIN = (REPAIRED, V1, V2, V3)
REPLAY = (REPAIRED, V2, V3)
V2_ABLATIONS = ("v2_no_peak", "v2_no_unload", "v2_no_both")
V3_ABLATIONS = ("v3_no_reflex", "v3_no_reserve", "v3_no_coord")
LABEL = {
    REPAIRED: "Repaired", V1: "Ours-V1", V2: "Ours-V2", V3: "Ours-V3",
    "v2_no_peak": "No peak penalty", "v2_no_unload": "No unloading",
    "v2_no_both": "Neither component", "v3_no_reflex": "No fast reflex",
    "v3_no_reserve": "No adaptive reserve", "v3_no_coord": "No coordinated allocation",
}
COLORS = dict(zip(MAIN, ("#59616e", "#916a25", "#335e9b", "#087768")))
LINESTYLES = {REPAIRED: ":", V1: "-.", V2: "--", V3: "-"}
MARKERS = dict(zip(MAIN, ("D", "^", "s", "o")))
DIGIT_COLORS = ("#315d92", "#168374", "#ac692a", "#87558b", "#626a71")
CARRY_PHASES = {"TRANSPORT", "RECOVERY", "HOLD"}
STAGE_ORDER = (
    "APPROACH", "OPEN_APPROACH", "ALIGN_ABOVE", "SIZE_ESTIMATE", "PRE_TOUCH", "PRESHAPE_AND_CLOSE", "CONTACT",
    "PROBE", "CONTACT_CONFIRMED", "FORCE_ADJUST", "WRAP", "GRASP_STABLE", "SUPPORT_CHECK", "LIFT",
    "HOLD", "TRANSPORT", "RECOVERY", "PLACE", "RELEASE", "RETREAT",
)
PULSE_FIELDS = (
    "reflex_trigger_delay_s", "reflex_active_at_onset", "loss_detection_delay_s",
    "pulse_min_support_n", "pulse_min_effective_fingers", "pulse_peak_normal_n",
    "pulse_min_fast_effective_support_n",
    "pulse_compensation_s", "support_recovery_s", "support_recovery_censored",
    "pulse_max_relative_displacement_mm", "pulse_max_relative_rotation_deg",
    "pulse_max_lift_relative_rotation_deg",
    "reference_recovery_s", "reference_recovery_censored",
)
EXTRA_METRICS = (*PULSE_FIELDS, "standard_reflex_activations", "reflex_activations",
                 "reflex_activations_outside_window", "reflex_active_s", "reflex_peak_delta_n", "safety_exit_count")
TIMING_FIELDS = ("physics_dt_s", "control_dt_s", "tactile_dt_s", "fast_dt_s", "fast_us", "full_step_us",
                 "global_dt_s", "global_us")
PAIR_FIELDS = (*PAIR_IDENTITY, "status", "checked_fields", "mismatched_fields")
PULSE_PRE_S, PULSE_POST_S = .25, .50
RESTORE_DWELL_S = .08
EPS = 1e-9


def raw_path(trial):
    filename = "trajectory.csv" if trial["fruit"] == "mango" else "grasp_trajectory.csv"
    return trial["trace_folder"] / filename


def finite_stat(values, operation):
    values = values[np.isfinite(values)]
    return float(operation(values)) if len(values) else None


def compare_trials(trials):
    comparisons = [(ref, V3) for ref in (REPAIRED, V1, V2)]
    comparisons += [(V2, variant) for variant in V2_ABLATIONS]
    comparisons += [(V3, variant) for variant in V3_ABLATIONS]
    audits, pairs = [], []
    for key, rows in sorted(grouping(trials, IDENTITY).items()):
        lookup = {r["strategy"]: r for r in rows}
        has_variant = bool(lookup.keys() & set(V2_ABLATIONS + V3_ABLATIONS))
        for reference, strategy in comparisons:
            left, right = lookup.get(reference), lookup.get(strategy)
            if strategy in MAIN:
                if (left is None and right is None) or (has_variant and (left is None or right is None)):
                    continue
            elif right is None:
                continue
            identity = dict(zip(IDENTITY, key), reference=reference, strategy=strategy)
            fields, mismatches = [], []
            if left is None or right is None:
                status = "missing_trial"
            else:
                fields = [name for name in MATCH_FIELDS
                          if left.get(name) not in ("", None) or right.get(name) not in ("", None)]
                mismatches = [name for name in fields if left.get(name) != right.get(name)]
                status = "mismatch" if mismatches else (
                    "verified" if len(fields) == len(MATCH_FIELDS) else "partial_metadata")
                if not mismatches:
                    pairs.append((identity, left, right))
            audits.append(dict(**identity, status=status, checked_fields=";".join(fields),
                               mismatched_fields=";".join(mismatches)))
    return audits, pairs


def pulse_limits(trial):
    onset, offset = (number(trial.get(k)) for k in ("pulse_start_s", "pulse_end_s"))
    if number(trial.get("pulse_delivered")) == 1. and onset is not None and offset is not None and offset >= onset:
        return onset, offset
    return None


def pulse_window(time, onset, offset, *, pre=0., post=0.):
    return (time >= onset - pre - EPS) & (time <= offset + post + EPS)


def pulse_motion(sensed, onset):
    time = series(sensed, "time_s")
    xyz = np.array([series(sensed, f"fruit_wrist_m_{k}") for k in "xyz"]).T
    previous = np.flatnonzero((time < onset - EPS) & np.isfinite(xyz).all(axis=1))
    displacement = np.full(len(time), np.nan)
    if len(previous):
        displacement = 1000. * np.linalg.norm(xyz - xyz[previous[-1]], axis=1)
    return displacement, series(sensed, "relative_rotation_deg")


def pulse_rotation(raw, onset):
    time = series(raw, "time_s")
    wrist = np.column_stack([series(raw, f"wrist_quat_{k}") for k in "wxyz"])
    fruit = np.column_stack([series(raw, f"ball_quat_{k}") for k in "wxyz"])
    # For each physics sample, multiply the inverse wrist rotation by the fruit rotation.
    world_w, world_v = fruit[:, 0], fruit[:, 1:]
    wrist_w, inverse_v = wrist[:, 0], -wrist[:, 1:]
    relative = np.column_stack((wrist_w * world_w - np.einsum("ij,ij->i", inverse_v, world_v),
                                wrist_w[:, None] * world_v + world_w[:, None] * inverse_v
                                + np.cross(inverse_v, world_v)))
    norm = np.linalg.norm(relative, axis=1)
    valid = np.isfinite(norm) & (norm > 0.)
    previous = np.flatnonzero((time < onset - EPS) & valid)
    angle = np.full(len(time), np.nan)
    if len(previous):
        relative[valid] /= norm[valid, None]
        dots = np.abs(relative[valid] @ relative[previous[-1]])
        angle[valid] = np.degrees(2. * np.arccos(np.clip(dots, 0., 1.)))
    return angle


def observed_dwell(rows, time, good, start, end):
    """Delay to the start of a confirmed uninterrupted post-pulse dwell."""
    dwell_start = None
    for row, tick, meets_criterion in zip(rows, time, good):
        if tick < start - EPS:
            continue
        if tick > end + EPS or row["phase"] not in CARRY_PHASES:
            break
        if not meets_criterion:
            dwell_start = None
        elif dwell_start is None:
            dwell_start = tick
        elif tick - dwell_start >= RESTORE_DWELL_S - EPS:
            return max(0., float(dwell_start - start))
    return None


def pulse_metrics(trial, raw, sensed, reflex):
    limits = pulse_limits(trial)
    if limits is None:
        return {}
    onset, offset = limits
    end = offset + PULSE_POST_S
    raw_time, sense_time = series(raw, "time_s"), series(sensed, "time_s")
    raw_force = np.array([series(raw, f"ball_normal_{digit}_n") for digit in DIGITS])
    support = series(sensed, "net_force_n_z")
    valid = series(sensed, "valid") == 1.
    pre = (sense_time >= onset - .10 - EPS) & (sense_time < onset - EPS) & valid
    reference = finite_stat(support[pre], np.median)
    carry = np.array([r["phase"] in CARRY_PHASES for r in sensed], dtype=bool)
    sensed_window = pulse_window(sense_time, onset, offset, post=PULSE_POST_S) & valid & carry
    shift, angle = pulse_motion(sensed, onset)
    loss_fields = [series(sensed, f"{digit}_contact_lost") == 1. for digit in DIGITS]
    contact_loss = np.logical_or.reduce(loss_fields)
    lost = np.flatnonzero(np.diff(np.r_[False, contact_loss].astype(int)) == 1)
    lost = lost[sensed_window[lost]]
    raw_carry = np.array([r["phase"] in CARRY_PHASES for r in raw], dtype=bool)
    angular_window = raw_carry & pulse_window(raw_time, onset, offset, post=PULSE_POST_S)
    recovery = None
    if reference is not None and reference > 0.:
        recovery = observed_dwell(sensed, sense_time, valid & (support >= .90 * reference), offset, end)
    result = dict(
        pulse_min_support_n=finite_stat(support[sensed_window], np.min),
        pulse_min_effective_fingers=finite_stat(series(sensed, "effective_fingers")[sensed_window], np.min),
        pulse_peak_normal_n=finite_stat(raw_force[:, pulse_window(raw_time, onset, offset)].ravel(), np.max),
        pulse_max_relative_displacement_mm=finite_stat(shift[sensed_window], np.max),
        pulse_max_relative_rotation_deg=finite_stat(pulse_rotation(raw, onset)[angular_window], np.max),
        pulse_max_lift_relative_rotation_deg=finite_stat(angle[sensed_window], np.max),
        loss_detection_delay_s=float(sense_time[lost[0]] - onset) if len(lost) else None,
        support_recovery_s=recovery,
        support_recovery_censored=recovery is None if reference is not None and reference > 0. else None,
    )
    if not reflex:
        return result
    time = series(reflex, "time_s")
    active = series(reflex, "activation_count")
    steps = np.diff(active, prepend=active[0])
    starts = np.flatnonzero((steps > 0.) & pulse_window(time, onset, offset, post=PULSE_POST_S))
    prior = np.flatnonzero(time < onset - EPS)
    compensated = np.maximum.reduce([np.abs(series(reflex, f"{digit}_delta_n")) for digit in DIGITS]) > .005
    overlap = np.maximum(0., np.minimum(time[1:], end) - np.maximum(time[:-1], onset))
    new_loss = series(reflex, "loss_detected") == 1.
    fast_lost = np.flatnonzero(new_loss & ~np.r_[False, new_loss[:-1]] & pulse_window(time, onset, offset, post=PULSE_POST_S))
    if len(fast_lost):
        fast_delay = float(time[fast_lost[0]] - onset)
        current_delay = result["loss_detection_delay_s"]
        result["loss_detection_delay_s"] = fast_delay if current_delay is None else min(fast_delay, current_delay)
    duration = float(overlap[compensated[:-1]].sum())
    back_to_reference = observed_dwell(reflex, time, ~compensated, offset, end) if duration > 0. else None
    fast_window = pulse_window(time, onset, offset, post=PULSE_POST_S) & (series(reflex, "valid") == 1.)
    result.update(
        reflex_trigger_delay_s=float(time[starts[0]] - onset) if len(starts) else None,
        reflex_active_at_onset=bool(compensated[prior[-1]]) if len(prior) else None,
        pulse_min_fast_effective_support_n=finite_stat(series(reflex, "support_up_n")[fast_window], np.min),
        pulse_compensation_s=duration,
        reference_recovery_s=back_to_reference,
        reference_recovery_censored=back_to_reference is None if duration > 0. else None,
    )
    return result


def trace_timing(trial, sensed, reflex, wrench):
    metadata = trial["trace_folder"] / "five_finger_schema.json"
    physics_dt = np.array([])
    if metadata.is_file():
        value = number(json.loads(metadata.read_text(encoding="utf-8")).get("dt_s"))
        if value is not None:
            physics_dt = np.array([value])
    calls = [r for r in wrench if number(r.get("solve_us")) is not None]
    if not calls:
        calls = [r for r in sensed if number(r.get("solver_us")) is not None]
    solve_time = series(calls, "allocation_time_s")
    if not np.isfinite(solve_time).all():
        solve_time = series(calls, "time_s")
    global_time = np.diff(np.unique(solve_time))
    fast_interval = series(reflex, "fast_sample_interval_s")
    if not np.isfinite(fast_interval).any():
        fast_interval = np.diff(series(reflex, "time_s"))
    return dict(zip(TIMING_FIELDS, (
        physics_dt, physics_dt if trial["fruit"] != "mango" else np.array([]),
        series(sensed, "sample_interval_s"), fast_interval, series(reflex, "fast_us"),
        series(reflex, "full_step_us"), global_time,
        series(calls, "solve_us" if calls and "solve_us" in calls[0] else "solver_us"),
    )))


def stats(values, metric):
    values = values[np.isfinite(values) & (values > 0.)]
    median = finite_stat(values, np.median)
    return dict(n=len(values), median=median,
                p95=finite_stat(values, lambda v: np.percentile(v, 95)),
                p99=finite_stat(values, lambda v: np.percentile(v, 99)),
                maximum=finite_stat(values, np.max),
                median_hz=1. / median if median is not None and metric.endswith("_dt_s") else None)


def comparison_deltas(pairs):
    for identity, left, right in pairs:
        complete = success(left) and success(right)
        for phase in ("", *sorted(left["phases"].keys() & right["phases"].keys())):
            a, b = (left["phases"][phase], right["phases"][phase]) if phase else (left, right)
            if not phase:
                fields = (*MILESTONES, *METRICS, *EXTRA_METRICS)
            else:
                fields = PHASE_METRICS
            for metric in fields:
                x, y = map(number, (a.get(metric), b.get(metric)))
                if x is not None and y is not None:
                    yield dict(**identity, both_completed=complete, phase=phase, metric=metric,
                               reference_value=x, value=y, delta=y-x)


def pair_outcomes(pairs, fields):
    rows = [dict(**i, reference_completed=success(left), strategy_completed=success(right))
            for i, left, right in pairs]
    for key, cohort in sorted(grouping(rows, fields).items()):
        complete = [(row["reference_completed"], row["strategy_completed"]) for row in cohort]
        yield dict(zip(fields, key), matched=len(cohort), both_completed=complete.count((True, True)),
                   reference_only=complete.count((True, False)), strategy_only=complete.count((False, True)),
                   neither_completed=complete.count((False, False)))


def color(strategy):
    return COLORS.get(strategy, "#885541")


def plot_standard_stage_peaks(pairs, out):
    rows = [(identity, left, right) for identity, left, right in pairs
            if identity["reference"] == V2 and identity["strategy"] == V3 and identity["condition"] == "standard"]
    rows = [(i, a, b) for i, a, b in rows if success(a) and success(b)]
    written = []
    for (fruit, case), cohort in sorted(grouping(
        [dict(**key, left=left, right=right) for key, left, right in rows], ("fruit", "mango_case")
    ).items()):
        phase_names = {phase for r in cohort for phase in r["left"]["phases"].keys() & r["right"]["phases"].keys()}
        phases = [phase for phase in STAGE_ORDER if phase in phase_names]
        phases.extend(sorted(phase_names - set(phases)))
        phases = ["Full cycle", *phases]
        fig, ax = plt.subplots(figsize=(7.4, max(2.5, .28 * len(phases) + 1.5)), layout="constrained")
        labels = []
        for i, phase in enumerate(phases):
            subjects = []
            for row in cohort:
                left, right = row["left"], row["right"]
                x, y = (number(r.get("peak_normal_n")) for r in (
                    (left, right) if phase == "Full cycle" else
                    (left["phases"].get(phase, {}), right["phases"].get(phase, {}))
                ))
                if x is not None and y is not None:
                    subjects.append((x, y))
            labels.append(f"{case_name(phase).title()}  ({len(subjects)})")
            for x, y in subjects:
                ax.plot([x, y], [i + .13, i - .13], color="#a0a4ac", alpha=.7, lw=.7)
            for index, method in enumerate((V2, V3)):
                values = [point[index] for point in subjects]
                if values:
                    ax.scatter(values, np.full(len(values), i + .13 * (1 - 2 * index)), color=color(method),
                               marker=MARKERS[method], s=23, label=LABEL[method] if i == 0 else None, zorder=3)
        ax.invert_yaxis()
        ax.set_yticks(range(len(labels)), labels)
        ax.set_xlabel("Maximum raw single-pad force (N)")
        ax.set_title(f"{fruit.title()} {case} · standard · jointly completed pairs".replace("  ", " "))
        if ax.get_legend_handles_labels()[0]:
            ax.legend()
        name = slug("standard_stage_peaks", fruit, case)
        save(fig, out, name)
        written.append(name)
    return written


def condition_strength(condition, levels):
    force = levels.get(condition, {}).get("pulse", {}).get("force_world_n")
    return float(np.linalg.norm(force)) if force is not None else (0.5 if condition == "pulse_050" else 0.)


def pulse_label(condition, levels):
    force = levels.get(condition, {}).get("pulse", {}).get("force_world_n")
    if force is None:
        return condition.replace("_", " ")
    components = " ".join(f"{'−' if v < 0. else '+'}{axis.upper()}" for axis, v in zip("xyz", force) if v)
    return f"{np.linalg.norm(force):.2f} N {components}".strip()


def pulse_triplets(trials, pairs, levels, seed=None, condition=None):
    matched = {(tuple(i[k] for k in IDENTITY), i["reference"], i["strategy"])
               for i, _, _ in pairs}
    triplets = {}
    groups = grouping(trials, IDENTITY)
    for key, cohort in sorted(groups.items(), key=lambda item: (
        -condition_strength(item[0][0], levels), item[0][3], item[0]
    )):
        cond, fruit, case, trial_seed = key
        if (seed is not None and trial_seed != seed) or (condition is not None and cond != condition):
            continue
        if not all((key, ref, V3) in matched for ref in (REPAIRED, V2)):
            continue
        lookup = {r["strategy"]: r for r in cohort}
        if not all(pulse_limits(lookup[m]) is not None and raw_path(lookup[m]).is_file() for m in REPLAY):
            continue
        triplets.setdefault((fruit, case), (key, [lookup[m] for m in REPLAY]))
    return list(triplets.values())


def pulse_decoration(axes, triplet, xlim):
    duration = [pulse_limits(trial)[1] - pulse_limits(trial)[0] for trial in triplet]
    for ax in np.atleast_1d(axes):
        ax.axvspan(0., min(duration), color="#b27f39", alpha=.13, lw=0)
        ax.axvline(0., color="#7b5b39", alpha=.6, lw=.7)
        ax.set_xlim(*xlim)


def plot_pulse_triplet(key, triplet, levels, out):
    condition, fruit, case, seed = key
    title = f"{fruit.title()} {case} · {pulse_label(condition, levels)} · seed {seed}".replace("  ", " ")
    window = (-PULSE_PRE_S, max(pulse_limits(r)[1]-pulse_limits(r)[0] for r in triplet) + PULSE_POST_S)
    fig, axes = plt.subplots(5, 1, sharex=True, sharey=True, figsize=(7.6, 6.5), layout="constrained")
    motion, motion_axes = plt.subplots(2, 1, sharex=True, figsize=(7.3, 3.8), layout="constrained")
    raw_traces = [read_csv(raw_path(trial)) for trial in triplet]
    angles = [pulse_rotation(raw, pulse_limits(trial)[0]) for raw, trial in zip(raw_traces, triplet)]
    has_rotation = all(np.isfinite(angle).any() for angle in angles)
    for trial, raw, angle in zip(triplet, raw_traces, angles):
        strategy = trial["strategy"]
        onset, _ = pulse_limits(trial)
        sensed = read_csv(trial["trace_folder"] / "five_finger_state.csv")
        time = series(raw, "time_s") - onset
        options = dict(label=LABEL[strategy], color=color(strategy), ls=LINESTYLES[strategy], lw=1.1)
        for ax, digit in zip(axes, DIGITS):
            ax.plot(time, series(raw, f"ball_normal_{digit}_n"), **options)
            ax.set_ylabel(digit.title())
        displacement, lift_angle = pulse_motion(sensed, onset)
        sense_time = series(sensed, "time_s") - onset
        motion_axes[0].plot(sense_time, displacement, **options)
        motion_axes[1].plot(time if has_rotation else sense_time, angle if has_rotation else lift_angle, **options)
    pulse_decoration(axes, triplet, window)
    axes[0].legend(ncols=3, loc="upper right")
    axes[-1].set_xlabel("Time from recorded pulse onset (s)")
    fig.suptitle(title)
    fig.supylabel("Raw pad normal force (N)")
    name = slug("pulse_five_fingers", fruit, case, condition, seed)
    save(fig, out, name)
    pulse_decoration(motion_axes, triplet, window)
    motion_axes[0].set_ylabel("Pulse-relative shift (mm)")
    motion_axes[1].set_ylabel("Pulse-relative rotation (°)" if has_rotation else "Lift-relative rotation (°)")
    motion_axes[0].legend(ncols=3, loc="upper right")
    motion_axes[1].set_xlabel("Time from recorded pulse onset (s)")
    motion.suptitle(title)
    motion_name = slug("pulse_wrist_motion", fruit, case, condition, seed)
    save(motion, out, motion_name)
    names = [name, motion_name]
    reflex = read_csv(triplet[-1]["trace_folder"] / "reflex_state.csv")
    if reflex:
        fig, axes = plt.subplots(3, 1, sharex=True, figsize=(7.5, 5.2), layout="constrained")
        time = series(reflex, "time_s") - pulse_limits(triplet[-1])[0]
        for digit, ink in zip(DIGITS, DIGIT_COLORS):
            for ax, key_name in zip(axes, ("reflex_risk", "delta_n", "normal_n")):
                ax.plot(time, series(reflex, f"{digit}_{key_name}"), label=digit.title(), color=ink, lw=1.)
            axes[-1].plot(time, series(reflex, f"{digit}_target_n"), ls=":", color=ink, lw=.8)
        for ax, label in zip(axes, ("Filtered risk", "Compensation (N)", "Normal force (N)")):
            ax.set_ylabel(label)
        axes[0].legend(ncols=5, loc="upper right")
        axes[-1].set_xlabel("Time from recorded pulse onset (s) · dotted lines are targets")
        pulse_decoration(axes, triplet[-1:], window)
        fig.suptitle(f"{title} · Ours-V3")
        name = slug("pulse_reflex_response", fruit, case, condition, seed)
        save(fig, out, name)
        names.append(name)
    return names


def plot_recovery(pairs, levels, out, *, metric, title, name):
    trials = [r for identity, left, right in pairs
              if identity["reference"] == V2 and identity["strategy"] == V3
              and pulse_limits(left) and pulse_limits(right) for r in (left, right)]
    if not trials:
        return None
    groups = grouping(trials, ("fruit", "condition", "strategy"))
    cohorts = sorted({(fruit, cond) for fruit, cond, _ in groups},
                     key=lambda key: (key[0], condition_strength(key[1], levels), key[1]))
    fig, axes = plt.subplots(2, 1, sharex=True, figsize=(max(6.5, 1.18 * len(cohorts)), 4.5),
                             layout="constrained")
    for method, offset in ((V2, -.17), (V3, .17)):
        for i, (fruit, condition) in enumerate(cohorts):
            rows = groups.get((fruit, condition, method), [])
            if not rows:
                continue
            values = [value for r in rows if (value := number(r.get(metric))) is not None]
            position = i + offset
            axes[0].scatter(position + np.linspace(-.06, .06, len(values)), values, s=19, color=color(method),
                            marker=MARKERS[method], alpha=.9)
            fraction = len(values) / len(rows)
            axes[1].bar(position, fraction, width=.29, color=color(method))
            axes[1].annotate(f"{len(values)}/{len(rows)}", (position, fraction), xytext=(0, 3),
                             textcoords="offset points", ha="center", fontsize=8)
        axes[0].scatter([], [], color=color(method), marker=MARKERS[method], label=LABEL[method])
    axes[0].legend(ncols=2)
    axes[0].set_ylabel("Recovery delay (s)")
    axes[0].set_ylim(bottom=-max(.003, .045 * axes[0].get_ylim()[1]))
    axes[1].set_ylabel("Recovered / delivered")
    axes[1].set_ylim(0., 1.24)
    axes[1].set_xticks(range(len(cohorts)), [f"{fruit.title()}\n{pulse_label(cond, levels)}"
                                            for fruit, cond in cohorts])
    fig.suptitle(title)
    save(fig, out, name)
    return name


def plot_ablations(pairs, variants, reference, metrics, out):
    subset = [(identity, left, right) for identity, left, right in pairs
              if identity["reference"] == reference and identity["strategy"] in variants
              and (reference != V2 or identity["condition"] == "standard")]
    present = [method for method in variants if any(i["strategy"] == method for i, _, _ in subset)]
    if not present:
        return None
    fig, axes = plt.subplots(1, len(metrics), figsize=(3.25 * len(metrics), 3.1), sharey=True,
                             squeeze=False, layout="constrained")
    for ax, (phase, metric, label) in zip(axes[0], metrics):
        for j, method in enumerate(present):
            observations = []
            for identity, left, right in subset:
                if identity["strategy"] != method:
                    continue
                a, b = (left["phases"].get(phase, {}), right["phases"].get(phase, {})) if phase else (left, right)
                x, y = map(number, (a.get(metric), b.get(metric)))
                if x is not None and y is not None:
                    observations.append((y - x, success(left) and success(right)))
            for offset, (value, complete) in zip(np.linspace(-.12, .12, len(observations)), observations):
                ax.scatter(value, j + offset, s=24, facecolors=color(reference) if complete else "none",
                           edgecolors=color(reference), linewidths=1., zorder=3)
            if observations:
                median = np.median([value for value, complete in observations])
                ax.plot([median, median], [j - .21, j + .21], color="#171d29", lw=1.2)
            ax.text(.97, j+.20, f"n={len(observations)}", transform=ax.get_yaxis_transform(),
                    ha="right", va="center", fontsize=8)
        ax.axvline(0., color="#6e737c", lw=.8)
        ax.set_xlabel(label)
        ax.set_yticks(range(len(present)), [LABEL[m] for m in present])
    axes[0, 0].invert_yaxis()
    axes[0, 0].set_ylim(len(present) - .55, -.45)
    fig.suptitle(f"Ablation effects relative to {LABEL[reference]}")
    name = "placement_ablation" if reference == V2 else "reflex_ablation"
    save(fig, out, name)
    return name


def plot_timing(timing, out):
    keys = ("fast_us", "full_step_us", "global_us")
    labels = dict(fast_us="Fast reflex", full_step_us="Full control step", global_us="Global allocation")
    displayed = [r for r in timing if r["strategy"] in {V2, V3} and r["metric"] in keys and r["n"]]
    if not displayed:
        return None
    displayed.sort(key=lambda r: (keys.index(r["metric"]), r["strategy"]))
    fig, ax = plt.subplots(figsize=(7.2, 3.5), layout="constrained")
    ylabels = []
    for i, row in enumerate(displayed):
        med, p95, p99 = (row[k] for k in ("median", "p95", "p99"))
        ink = color(row["strategy"])
        ax.plot([med, p99], [i, i], lw=1.3, color=ink)
        for value, point, text in ((med, "o", "Median"), (p95, "s", "P95"), (p99, "|", "P99")):
            ax.scatter(value, i, s=26, marker=point, color=ink, label=text if i == 0 else None, zorder=3)
        ylabels.append(f"{LABEL[row['strategy']]} · {labels[row['metric']]}  ({row['n']:,})")
    ax.set_yticks(range(len(ylabels)), ylabels)
    ax.invert_yaxis()
    ax.set_xscale("log")
    ax.set_xlabel("Measured wall time (µs, log scale)")
    ax.legend(ncols=3, loc="best")
    name = "path_timing"
    save(fig, out, name)
    return name


def build_report(trials, levels, out, sources, seed=None, condition=None):
    phases, wrench_stats, failures, pulse, timing = [], [], [], [], []
    pooled = defaultdict(list)
    trial_fields = (*IDENTITY, "strategy")
    failure_fields = (*MILESTONES, "failure_phase", "failure_reason", "peak_normal_n", "trace_folder")
    plt.rcParams.update({"font.family": "serif", "font.serif": ["Times New Roman", "Liberation Serif", "DejaVu Serif"],
                         "svg.fonttype": "none", "font.size": 10, "axes.grid": True, "axes.axisbelow": True,
                         "grid.alpha": .23, "axes.spines.top": False, "axes.spines.right": False,
                         "legend.frameon": False})
    for trial in trials:
        identity = select(trial, trial_fields)
        folder = trial["trace_folder"]
        trial["phases"] = phase_peaks(trial)
        phases.extend(dict(**identity, phase=phase, **values) for phase, values in trial["phases"].items())
        sensed = read_csv(folder / "five_finger_state.csv")
        reflex = read_csv(folder / "reflex_state.csv")
        wrench = read_csv(folder / "wrench_state.csv")
        event_file = folder / "grasp_events.csv"
        if event_file.is_file():
            trial["safety_exit_count"] = sum(row["event"] == "safe_exit" for row in read_csv(event_file))
        wrench_stats.extend(wrench_summary(trial, wrench))
        for metric, values in trace_timing(trial, sensed, reflex, wrench).items():
            timing.append(dict(**identity, metric=metric, **stats(values, metric)))
            if len(values):
                pooled[(identity["strategy"], metric)].append(values)
        activations = finite_stat(series(reflex, "activation_count"), np.max)
        if activations is not None:
            trial["reflex_activations"] = int(activations)
            if trial["condition"] == "standard":
                trial["standard_reflex_activations"] = int(activations)
        compensation = finite_stat(series(reflex, "reflex_peak_delta_n"), np.max)
        if compensation is not None:
            trial["reflex_peak_delta_n"] = compensation
        if pulse_limits(trial):
            trial.update(pulse_metrics(trial, read_csv(raw_path(trial)), sensed, reflex))
            pulse.append({**identity, **select(trial, (
                "success", "pulse_start_s", "pulse_end_s", "recovery_time_s", "recovery_censored", *PULSE_FIELDS))})
        elif number(trial.get("pulse_delivered")) == 0:
            trial.update(dict.fromkeys(("pulse_peak_delta_mm", "pulse_residual_delta_mm", "recovery_time_s",
                                        "recovery_censored")))
        if not success(trial) or number(trial.get("valid")) == 0:
            failures.append({**identity, **select(trial, failure_fields),
                             "trace_folder": trial.get("trace_index_path", folder)})

    audits, pairs = compare_trials(trials)
    deltas = list(comparison_deltas(pairs))
    aggregates = aggregate_trials(trials)
    for row in aggregates:
        cohort = [r for r in trials if all(r[k] == row[k] for k in (*IDENTITY[:3], "strategy"))]
        for metric in EXTRA_METRICS:
            values = [value for r in cohort if (value := number(r.get(metric))) is not None]
            row[f"{metric}_n"] = len(values)
            row[metric] = (int(sum(values)) if metric.endswith("_censored") or metric.endswith("_at_onset")
                           else finite_stat(np.array(values), np.median))
    write_csv(out / "aggregate.csv", list(aggregates[0]), aggregates)
    write_csv(out / "failures.csv", (*trial_fields, *failure_fields), failures)
    write_csv(out / "raw_phase_peaks.csv", (*trial_fields, "phase", "samples", *PHASE_METRICS), phases)
    write_csv(out / "pair_audit.csv", PAIR_FIELDS, audits)
    cohort_fields = (*IDENTITY[:3], "reference", "strategy")
    outcome_fields = ("matched", "both_completed", "reference_only", "strategy_only", "neither_completed")
    write_csv(out / "paired_outcomes.csv", (*cohort_fields, *outcome_fields), pair_outcomes(pairs, cohort_fields))
    write_csv(out / "paired_deltas.csv", (*PAIR_IDENTITY, "both_completed", *DELTA_FIELDS), deltas)
    write_csv(out / "paired_summary.csv", (*IDENTITY[:3], "reference", "strategy", "phase", "metric", "population",
                                         "n", "mean_delta", "median_delta", "min_delta", "max_delta",
                                         "negative", "ties", "positive", "sign_p"), paired_summary(deltas))
    write_csv(out / "wrench_allocations.csv", (*trial_fields, *WRENCH_FIELDS), wrench_stats)
    write_csv(out / "pulse_metrics.csv", (*trial_fields, "success", "pulse_start_s", "pulse_end_s", "recovery_time_s",
                                        "recovery_censored", *PULSE_FIELDS), pulse)
    pooled_rows = [dict(strategy=strategy, metric=metric, **stats(np.concatenate(values), metric))
                   for (strategy, metric), values in sorted(pooled.items())]
    stat_fields = ("n", "median", "p95", "p99", "maximum", "median_hz")
    write_csv(out / "timing_by_trial.csv", (*trial_fields, "metric", *stat_fields), timing)
    write_csv(out / "timing_pooled.csv", ("strategy", "metric", *stat_fields), pooled_rows)
    figures = plot_standard_stage_peaks(pairs, out)
    for key, triplet in pulse_triplets(trials, pairs, levels, seed, condition):
        figures.extend(plot_pulse_triplet(key, triplet, levels, out))
    figures.extend(name for name in (
        plot_recovery(pairs, levels, out, metric="recovery_time_s",
                      title="Wrist-relative displacement recovery", name="pulse_recovery"),
        plot_recovery(pairs, levels, out, metric="support_recovery_s",
                      title="Upward pad support recovery", name="pulse_support_recovery"),
        plot_timing(pooled_rows, out),
        plot_ablations(pairs, V2_ABLATIONS, V2, (
            ("", "peak_normal_n", "Full-cycle peak Δ (N)"), ("PLACE", "peak_normal_n", "Place peak Δ (N)"),
            ("RELEASE", "peak_normal_n", "Release peak Δ (N)"),
        ), out),
        plot_ablations(pairs, V3_ABLATIONS, V3, (
            ("", "success", "Full-cycle success Δ"), ("", "pulse_peak_normal_n", "Pulse pad peak Δ (N)"),
            ("", "pulse_min_support_n", "Minimum support Δ (N)"),
        ), out),
    ) if name)
    write_report(out, sources, trials, pairs, failures, figures)


def write_report(out, sources, trials, pairs, failures, figures):
    lines = ["# TRWO-V3 benchmark", "",
             f"{sum(success(r) for r in trials)}/{len(trials)} recorded trials completed the full cycle.",
             f"{len(failures)} incomplete or invalid trials are recorded in the failure table.", "",
             "| Reference | Strategy | Matched | Both completed | Reference only | Strategy only | Neither |",
             "| --- | --- | ---: | ---: | ---: | ---: | ---: |"]
    for row in pair_outcomes(pairs, ("reference", "strategy")):
        a, b = (LABEL.get(row[key], row[key]) for key in ("reference", "strategy"))
        lines.append(f"| {a} | {b} | {row['matched']} | {row['both_completed']} | "
                     f"{row['reference_only']} | {row['strategy_only']} | {row['neither_completed']} |")
    lines.extend([
        "", "## Tables", "",
        "- [Aggregate results](aggregate.csv) retain scheduled trials and finite-value counts. [Failure records](failures.csv) preserve phase and reason.",
        "- [Pair audit](pair_audit.csv) matches condition, fruit, scanned case and seed. Configuration hashes and initial xy coordinates are checked where available.",
        "- [Paired outcomes](paired_outcomes.csv) tabulate matched completion outcomes by fruit and condition. [Paired differences](paired_deltas.csv) subtract the reference from the compared strategy. [Paired summaries](paired_summary.csv) include all matched finite measurements and jointly completed trials.",
        "- [Phase peaks](raw_phase_peaks.csv) use unsmoothed fruit-pad normal forces at physics cadence. Unreached phases have no row.",
        "- [Pulse metrics](pulse_metrics.csv) include recorded deliveries. The pulse pad peak covers onset through offset. Observed support, motion, reflex onsets and compensation use a window ending 0.50 s after pulse offset, with support and motion measured during carrying or recovery. Support is the sum of the five observed fruit-pad forces projected onto world +Z. Fast effective support uses only pads that meet the reflex contact criterion.",
        "- Support recovery requires at least 90% of the median support in the 0.10 s before onset for 0.08 s. Reference recovery requires 0.08 s below 0.005 N absolute per-digit compensation after the pulse, following observed compensation. Blank recovery delays denote an unobserved criterion; censor fields record when a criterion was evaluable.",
        "- Pulse-relative translation and rotation use the last pre-onset wrist-relative pose. Pulse-relative rotation uses raw wrist and fruit quaternions, where recorded. The lift-relative rotation column uses the independent baseline in the tactile trace. The recovery charts use V2/V3 pairs with recorded deliveries in both strategies. The wrist-relative chart uses the V2 displacement criterion.",
        "- Standard-scenario activations and activations outside the runner's pulse window count observed reflex events. Classifying a false trigger requires an independent label for the actual contact disturbance.",
        "- [Timing by trial](timing_by_trial.csv) and [pooled timings](timing_pooled.csv) report positive intervals and wall times. Round-fruit control updates once per physics step. Global cadence uses observed solve timestamps. The logged full control step measures grasp-command computation on fast sampling cycles. [Wrench allocations](wrench_allocations.csv) summarize per-trial residuals and solver timing by phase and status.",
        "", "## Figures", "",
        "The pulse traces use the strongest condition with a recorded delivery in all three strategies, then the lowest matched seed, unless a condition or seed was specified. The shaded interval is the pulse duration shared by the displayed trajectories. The placement ablation uses standard trials. Solid points in the ablation charts denote jointly completed trials and open points denote other pairs.",
        "", *(f"- [{case_name(name)}]({name}.svg)" for name in figures),
    ])
    videos = [path for path in sorted(out.glob("pulse_replay_*.mp4")) if path.with_suffix(".frames.csv").is_file()]
    if videos:
        lines.extend(["", "## Pulse replay", ""])
        for video in videos:
            lines.append(f"- [{case_name(video.stem)}]({video.name}) · "
                         f"[Frame manifest]({video.with_suffix('.frames.csv').name})")
    lines.extend(["", "## Source summaries", "",
                  *(f"- [{source.name}]({relpath(source / 'summary.csv', out)})" for source in sources), ""])
    (out / "report.md").write_text("\n".join(lines), encoding="utf-8")


def render_triplet(key, trials, levels, output, ffmpeg):
    """Replay recorded generalized coordinates under a common pulse-aligned clock."""
    from PIL import Image, ImageDraw, ImageFont
    from report_tactile_benchmark import Replay, mujoco, orbit_camera

    condition, fruit, case, seed = key
    width, height, fps = 440, 330, 24
    rate = .5
    pending = output.with_suffix(".tmp.mp4")
    limits = [pulse_limits(trial) for trial in trials]
    replays = [Replay(trial["trace_folder"]) for trial in trials]
    last = max(replay.times[-1] - limit[0] for replay, limit in zip(replays, limits))
    start, end = -.35, min(last, 2.5)
    frame_count = int(np.ceil((end - start) * fps / rate)) + 1
    header_h, panel_h = 38, 58
    options = mujoco.MjvOption()
    options.geomgroup[3:] = 0
    options.sitegroup[:] = 0
    font = ImageFont.load_default(size=15)
    font_title = ImageFont.load_default(size=18)
    media_width = width * len(replays)
    media_height = height + header_h + panel_h
    command = [str(ffmpeg), "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24",
               "-video_size", f"{media_width}x{media_height}", "-framerate", str(fps), "-i", "-",
               "-an", "-c:v", "libx264", "-threads", "2", "-preset", "fast", "-crf", "20",
               "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(pending)]
    manifest = []
    try:
        with ExitStack() as stack:
            views = []
            for replay in replays:
                model = replay.model
                model.vis.global_.offwidth, model.vis.global_.offheight = width, height
                model.vis.quality.offsamples = 0
                renderer = stack.enter_context(mujoco.Renderer(model, height=height, width=width))
                camera = orbit_camera(model, [.59, .10, .73], [1., .25, .38], .83)
                views.append((renderer, camera))
            encoder = stack.enter_context(subprocess.Popen(command, stdin=subprocess.PIPE))
            for frame in range(frame_count):
                elapsed = min(start + frame * rate / fps, end)
                image = Image.new("RGB", (media_width, media_height), "#162432")
                draw = ImageDraw.Draw(image)
                caption = (f"{fruit.title()} {case} · {pulse_label(condition, levels)} · seed {seed}"
                           f"     Pulse-relative time {elapsed:+.3f} s     {rate:g}× playback").replace("  ·", " ·")
                draw.text((12, 8), caption, font=font_title, fill="white")
                for panel, (trial, replay, (renderer, camera), limit) in enumerate(zip(trials, replays, views, limits)):
                    strategy = trial["strategy"]
                    simulation_time = np.clip(limit[0] + elapsed, replay.times[0], replay.times[-1])
                    sample, phase = replay.seek(simulation_time)
                    renderer.update_scene(replay.data, camera=camera, scene_option=options)
                    renderer.scene.flags[mujoco.mjtRndFlag.mjRND_SHADOW] = 0
                    x = width * panel
                    image.paste(Image.fromarray(renderer.render()), (x, header_h + panel_h))
                    terminal = limit[0] + elapsed >= replay.times[-1] - EPS
                    active = limit[0] <= simulation_time < limit[1] and not terminal
                    outcome = "completed" if success(trial) else "ended early"
                    event = f" · {outcome}" if terminal else (" · pulse active" if active else "")
                    draw.rectangle((x, header_h, x + width - 2, header_h + panel_h), fill=color(strategy))
                    draw.text((x + 11, header_h + 4), LABEL[strategy], font=font_title, fill="white")
                    draw.text((x + 11, header_h + 29), f"{phase}{event} · sim {simulation_time:.3f} s",
                              font=font, fill="white")
                    manifest.append(dict(frame=frame, video_time_s=frame/fps, pulse_relative_s=elapsed,
                                         strategy=strategy, simulation_time_s=simulation_time,
                                         sample_time_s=replay.times[sample], phase=phase, pulse_active=active,
                                         terminal=terminal, full_cycle_success=success(trial)))
                encoder.stdin.write(image.tobytes())
            encoder.stdin.close()
            if encoder.wait() != 0:
                raise RuntimeError("FFmpeg replay encoding failed")
        subprocess.run([str(ffmpeg), "-nostdin", "-v", "error", "-xerror", "-i", str(pending),
                        "-an", "-f", "null", "-"], check=True)
        pending.replace(output)
        write_csv(output.with_suffix(".frames.csv"), list(manifest[0]), manifest)
    finally:
        pending.unlink(missing_ok=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path, help="Campaign directory containing summary.csv")
    parser.add_argument("--additional-run", type=Path, action="append", default=[])
    parser.add_argument("--trace-root", type=Path, help="Raw campaign parent for indexes stored separately")
    parser.add_argument("--output", type=Path, help="Report directory (default: RUN/trwo_v3_report)")
    parser.add_argument("--pulse-seed", type=int, help="Select a matched seed for the pulse figures and video")
    parser.add_argument("--pulse-condition", help="Select a condition for the pulse figures and video")
    parser.add_argument("--videos", action="store_true", help="Also render one strong-pulse round-fruit comparison")
    parser.add_argument("--videos-only", action="store_true", help="Render the video without rebuilding the tables")
    parser.add_argument("--ffmpeg", default=shutil.which("ffmpeg"))
    args = parser.parse_args()
    if (args.videos or args.videos_only) and not args.ffmpeg:
        parser.error("Provide a libx264-enabled executable with --ffmpeg")
    sources = [source.resolve() for source in (args.run, *args.additional_run)]
    out = (args.output or sources[0] / "trwo_v3_report").resolve()
    try:
        trials, levels = load_trials(sources)
        if args.trace_root:
            raw_root = args.trace_root.resolve(strict=True)
            for trial in trials:
                index_path = trial["trace_folder"]
                source = next((path for path in sources if index_path.is_relative_to(path)), None)
                if source is None:
                    raise ValueError(f"Trace path {index_path} is outside the campaign indexes")
                relative = index_path.relative_to(source)
                trial["trace_index_path"] = Path(source.name) / relative
                trial["trace_folder"] = raw_root / trial["trace_index_path"]
        if out in sources:
            raise ValueError("Choose an output directory separate from the source summaries")
        out.mkdir(parents=True, exist_ok=True)
        if args.videos or args.videos_only:
            _, pairs = compare_trials(trials)
            selected = [(key, rows) for key, rows in pulse_triplets(
                trials, pairs, levels, args.pulse_seed, args.pulse_condition
            ) if key[1] != "mango" and all(
                all((r["trace_folder"] / name).is_file()
                    for name in ("grasp.xml", "grasp_events.csv", "grasp_contact_force.csv")) for r in rows)]
            if not selected:
                raise ValueError("No matched Repaired/V2/V3 pulse triplet has complete round-fruit replay inputs")
            key, rows = min(selected, key=lambda value: (value[0][1] != "apple", value[0][1]))
            condition, fruit, case, seed = key
            output = out / f"{slug('pulse_replay', fruit, case, condition, seed)}.mp4"
            render_triplet(key, rows, levels, output, args.ffmpeg)
            print(output, flush=True)
        if not args.videos_only:
            build_report(trials, levels, out, sources, args.pulse_seed, args.pulse_condition)
    except (ValueError, KeyError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
