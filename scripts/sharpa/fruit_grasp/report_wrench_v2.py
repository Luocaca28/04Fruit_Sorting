"""Report matched V1/V2 grasp trials from benchmark summaries and recorded physics."""

import argparse
from collections import defaultdict
import csv
import json
import math
from pathlib import Path
import re
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory
import xml.etree.ElementTree as ET

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


V1, V2 = "ours_v1", "ours_v2"
LABEL = {V1: "Ours-V1", V2: "Ours-V2"}
STYLE = {V1: dict(color="#147d6f", marker="o", linestyle="--"),
         V2: dict(color="#2d5695", marker="s", linestyle="-")}
DIGITS = ("thumb", "index", "middle", "ring", "pinky")
IDENTITY = ("condition", "fruit", "mango_case", "seed")
MATCH_FIELDS = ("initial_x_m", "initial_y_m", "scene_sha256", "target_sha256")
MILESTONES = ("valid", "grasp_success", "lift_success", "transport_success", "success",
              "drop_observed", "pulse_delivered", "first_attempt_success", "recovery_censored")
METRICS = ("peak_normal_n", "peak_total_normal_n", "above_proxy_s", "above_proxy_integral_ns",
           "max_relative_displacement_mm", "max_relative_rotation_deg", "carry_force_mean_n",
           "carry_force_std_n", "carry_effective_fingers", "tracking_mae_n", "solver_median_us",
           "solver_p95_us", "solves", "infeasible_solves", "recoveries",
           "self_contact_episodes", "finger_contact_losses", "pulse_peak_delta_mm",
           "pulse_residual_delta_mm", "recovery_time_s", "regrasp_count", "pregrasp_replans",
           "pregrasp_extra_planning_s", "duration_s", "wrench_solve_samples", "wrench_balanced",
           "wrench_relaxed", "wrench_fallbacks", "force_residual_n", "torque_residual_nm",
           "observed_force_residual_n", "observed_torque_residual_nm")
PHASE_METRICS = ("peak_normal_n", "peak_total_normal_n", "peak_self_contact_n",
                 *(f"peak_{digit}_n" for digit in DIGITS))
WRENCH_METRICS = ("force_residual_n", "torque_residual_nm", "observed_force_residual_n",
                  "observed_torque_residual_nm", "solve_us", "peak_target_n")
WRENCH_FIELDS = ("phase", "status", "samples", "solver_calls",
                 *(f"{metric}_{stat}" for metric in WRENCH_METRICS for stat in ("n", "median", "p95", "max")))
PAIR_IDENTITY = (*IDENTITY, "reference", "strategy")
DELTA_FIELDS = ("phase", "metric", "reference_value", "value", "delta")


def read_csv(path):
    if not path.is_file():
        return []
    with path.open(newline="", encoding="utf-8-sig") as stream:
        return list(csv.DictReader(stream))


def write_csv(path, fields, rows):
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fields)
        writer.writeheader()
        writer.writerows(rows)


def select(row, fields):
    return {key: row.get(key, "") for key in fields}


def number(value):
    if value in ("", None):
        return None
    if str(value).lower() in {"true", "false"}:
        return float(str(value).lower() == "true")
    value = float(value)
    return value if math.isfinite(value) else None


def success(row):
    return number(row.get("success")) == 1.0


def grouping(rows, fields):
    groups = defaultdict(list)
    for row in rows:
        groups[tuple(row[field] for field in fields)].append(row)
    return groups


def load_trials(sources):
    trials, levels, identities = [], {}, set()
    for source in sources:
        batch = read_csv(source / "summary.csv")
        if not batch:
            raise ValueError(f"Missing or empty summary.csv in {source}")
        config_path = source / "experiment_config.json"
        if config_path.is_file():
            config = json.loads(config_path.read_text(encoding="utf-8"))
            settings_by_condition = config.get("suite", config).get("conditions", {})
            for condition in {row["condition"] for row in batch} & settings_by_condition.keys():
                settings = settings_by_condition[condition]
                if condition in levels and levels[condition] != settings:
                    raise ValueError(f"Conflicting settings for condition {condition} in {source}")
                levels[condition] = settings
        for row in batch:
            row["mango_case"] = row.get("mango_case") or ""
            row["seed"] = int(row["seed"])
            key = tuple(row[field] for field in (*IDENTITY, "strategy"))
            if key in identities:
                raise ValueError(f"Duplicate trial {key}")
            identities.add(key)
            row["trace_folder"] = source / row["trace_folder"]
            trials.append(row)
    return trials, levels


def phase_peaks(trial):
    """Maximum achieved force per native phase from unsmoothed physics steps."""
    folder = trial["trace_folder"]
    path = folder / ("trajectory.csv" if trial["fruit"] == "mango" else "grasp_trajectory.csv")
    if not path.is_file():
        return {}
    phases = {}
    normals = tuple(f"ball_normal_{digit}_n" for digit in DIGITS)
    required = {"phase", *normals}
    with path.open(newline="", encoding="utf-8-sig") as stream:
        reader = csv.reader(stream)
        header = next(reader, [])
        if not required.issubset(header):
            raise ValueError(f"Missing raw phase or fruit-pad normal columns in {path}")
        phase_column = header.index("phase")
        normal_columns = [header.index(key) for key in normals]
        self_column = header.index("hand_self_normal_n") if "hand_self_normal_n" in header else None
        for row in reader:
            if not row:
                continue
            name = row[phase_column]
            normal = [number(row[column]) for column in normal_columns]
            if not name or any(value is None for value in normal):
                raise ValueError(f"Invalid phase or fruit-pad normal at line {reader.line_num} in {path}")
            self_contact = number(row[self_column]) if self_column is not None else None
            values = (max(normal), sum(normal), self_contact, *normal)
            if name not in phases:
                phases[name] = {"samples": 0, **dict.fromkeys(PHASE_METRICS)}
            phase = phases[name]
            phase["samples"] += 1
            for field, value in zip(PHASE_METRICS, values):
                if value is not None and (phase[field] is None or value > phase[field]):
                    phase[field] = value
    return phases


def match_trials(trials):
    strategies = set(row["strategy"] for row in trials)
    reference_methods = strategies & {"baseline", "original", "repaired"}
    variants = strategies - {V1, V2} - reference_methods
    comparisons = [(V1, V2), *((s, V2) for s in sorted(reference_methods)),
                   *((V2, s) for s in sorted(variants))]
    audit, pairs = [], []
    for key, rows in sorted(grouping(trials, IDENTITY).items()):
        lookup = {row["strategy"]: row for row in rows}
        for reference, strategy in comparisons:
            if strategy in variants and strategy not in lookup:
                continue
            if not ({reference, strategy} & lookup.keys()):
                continue
            left, right = lookup.get(reference), lookup.get(strategy)
            identity = {**dict(zip(IDENTITY, key)), "reference": reference, "strategy": strategy}
            if left is None or right is None:
                audit.append(dict(**identity, status="missing_trial", checked_fields="", mismatched_fields=""))
                continue
            checks = [k for k in MATCH_FIELDS if left.get(k) not in ("", None) or right.get(k) not in ("", None)]
            mismatches = [k for k in checks if left.get(k) != right.get(k)]
            status = "mismatch" if mismatches else ("verified" if len(checks) == len(MATCH_FIELDS) else "partial_metadata")
            audit.append(dict(**identity, status=status, checked_fields=";".join(checks),
                              mismatched_fields=";".join(mismatches)))
            if not mismatches:
                pairs.append((identity, left, right))
    return audit, pairs


def matched_deltas(pairs):
    for identity, left, right in pairs:
        metadata = dict(**identity, both_completed=success(left) and success(right))
        for phase in ("", *sorted(left["phases"].keys() & right["phases"].keys())):
            a, b = (left["phases"][phase], right["phases"][phase]) if phase else (left, right)
            for metric in PHASE_METRICS if phase else (*MILESTONES, *METRICS):
                old, new = measured_value(a, metric), measured_value(b, metric)
                if old is not None and new is not None:
                    yield dict(**metadata, phase=phase, metric=metric, reference_value=old, value=new, delta=new-old)


def paired_summary(deltas):
    fields = (*IDENTITY[:3], "reference", "strategy", "phase", "metric")
    for key, group in sorted(grouping(deltas, fields).items()):
        for population, subset in (("all_matched", group),
                                   ("both_completed", [row for row in group if row["both_completed"]])):
            values = np.array([row["delta"] for row in subset])
            ties = np.isclose(values, 0., rtol=0., atol=1e-9)
            negative = int(np.count_nonzero((values < 0.) & ~ties))
            positive = int(np.count_nonzero((values > 0.) & ~ties))
            nonzero = negative + positive
            sign_p = (min(1., 2 * sum(math.comb(nonzero, k) for k in range(min(negative, positive)+1)) / 2**nonzero)
                      if nonzero else None)
            yield dict(**dict(zip(fields, key)), population=population, n=len(values),
                       mean_delta=float(values.mean()) if len(values) else None,
                       median_delta=float(np.median(values)) if len(values) else None,
                       min_delta=float(values.min()) if len(values) else None,
                       max_delta=float(values.max()) if len(values) else None,
                       negative=negative, ties=int(ties.sum()), positive=positive, sign_p=sign_p)


def aggregate_trials(trials):
    fields = (*IDENTITY[:3], "strategy")
    aggregates = []
    for key, group in sorted(grouping(trials, fields).items()):
        row = dict(zip(fields, key), trials=len(group))
        row["mango_specimen"] = ";".join(sorted({r["mango_specimen"] for r in group if r.get("mango_specimen")}))
        for metric in (*MILESTONES, *METRICS):
            values = [value for trial in group if (value := measured_value(trial, metric)) is not None]
            row[f"{metric}_n"] = len(values)
            row[metric] = int(sum(values)) if metric in MILESTONES else (float(np.median(values)) if values else None)
        aggregates.append(row)
    return aggregates


def wrench_summary(trial, wrench):
    for (phase, status), calls in sorted(grouping(wrench, ("phase", "status")).items()):
        solves = [call for call in calls if number(call.get("solve_us")) is not None]
        observed = [call for call in calls if number(call.get("valid")) != 0]
        row = dict(phase=phase, status=status, samples=len(calls), solver_calls=len(solves))
        for metric in WRENCH_METRICS:
            subset = observed if metric.startswith("observed_") else solves
            values = [value for call in subset if (value := number(call.get(metric))) is not None]
            row[f"{metric}_n"] = len(values)
            for stat, function in (("median", np.median), ("p95", lambda x: np.percentile(x, 95)), ("max", max)):
                row[f"{metric}_{stat}"] = float(function(values)) if values else None
        yield {**select(trial, (*IDENTITY, "strategy")), **row}


def slug(*parts):
    return re.sub(r"[^\w-]+", "_", "_".join(str(p) for p in parts if p)).strip("_")


def save(fig, out, name):
    for suffix in ("png", "svg"):
        fig.savefig(out / f"{name}.{suffix}", dpi=240)
    plt.close(fig)


def label_group(fruit, case):
    return " · ".join(part for part in (fruit.title(), case) if part)


def case_name(case):
    return case.replace("_", " ") if case else "Default"


def measured_value(row, metric):
    if (metric.startswith("pulse_") and metric != "pulse_delivered") or metric.startswith("recovery_"):
        if number(row.get("pulse_delivered")) == 0:
            return None
    return number(row.get(metric))


def cohort_points(axes, level_names, groups, metrics, *, connect=True):
    for strategy, direction in ((V1, -1), (V2, 1)):
        for ax, metric in zip(axes, metrics):
            x = np.arange(len(level_names)) + .075*direction
            rows = [groups.get((condition, strategy), []) for condition in level_names]
            points = [[value for r in group if (value := measured_value(r, metric)) is not None] for group in rows]
            style = STYLE[strategy]
            if metric == "success":
                y = [sum(p)/len(group) if group else np.nan for p, group in zip(points, rows)]
                ax.set_ylim(-.08, 1.20)
            else:
                y = [np.median(p) if p else np.nan for p in points]
                for position, p in zip(x, points):
                    offsets = np.linspace(-.023, .023, len(p)) if len(p) > 1 else np.zeros(len(p))
                    ax.scatter(position + offsets, p, color=style["color"], marker=style["marker"],
                               s=16, alpha=.35, linewidths=0)
            ax.plot(x, y, **(style if connect else {**style, "linestyle": "none"}), ms=4, lw=1.2, label=LABEL[strategy])
            ax.set_xlim(-.26, len(level_names)-.74)
            for position, items, group, value in zip(x, points, rows, y):
                if metric == "success" and group:
                    ax.annotate(f"{int(sum(items))}/{len(group)}", (position, value),
                                xytext=(0, 6), textcoords="offset points", color=style["color"],
                                ha="center", fontsize=8)
    for ax, metric in zip(axes, metrics):
        if metric != "success":
            ax.set_ylim(bottom=0.)


def stress_levels(settings, stress):
    sweep = {}
    for condition, config in settings.items():
        if stress == "pulse":
            pulse = config.get("pulse", config.get("disturbance", config)).get("force_world_n")
            if pulse is not None:
                level = float(np.linalg.norm(pulse))
                components = [f"{'−' if v < 0 else '+'}{axis}" for axis, v in zip("xyz", pulse) if v]
                sweep[condition] = (level, f"{level:g} {' '.join(components)}".rstrip())
        else:
            model = config.get("model", config)
            scale = model.get("sliding_scale", model.get("friction_scale", model.get("contact_friction_scale")))
            if scale is not None:
                level = number(scale)
                sweep[condition] = (level, f"{level:g}")
        if condition == "standard":
            sweep.setdefault(condition, (0., "0") if stress == "pulse" else (1., "1"))
        elif stress in condition.lower():
            sweep.setdefault(condition, (math.inf, case_name(condition)))
    return sweep if sweep.keys() - {"standard"} else {}


def plot_stress(trials, levels, out):
    written = []
    for (fruit, case), cohort in sorted(grouping(trials, ("fruit", "mango_case")).items()):
        groups = grouping(cohort, ("condition", "strategy"))
        conditions = {r["condition"] for r in cohort}
        setting = {k: levels.get(k, {}) for k in conditions}
        for stress, metrics, labels in (
            ("pulse", ("success", "peak_normal_n", "pulse_peak_delta_mm", "pulse_residual_delta_mm",
                       "recovery_time_s"),
             ("Full-cycle success", "Raw peak pad (N)", "Pulse peak (mm)", "Pulse residual (mm)",
              "Recovery time (s)")),
            ("friction", ("success", "peak_normal_n", "max_relative_displacement_mm"),
             ("Full-cycle success", "Raw peak pad (N)", "Wrist-relative drift (mm)")),
        ):
            sweep = stress_levels(setting, stress)
            if not sweep:
                continue
            ordered = sorted(sweep, key=lambda key: (sweep[key][0], key))
            available = [(metric, label) for metric, label in zip(metrics, labels)
                         if any(r["condition"] in sweep and measured_value(r, metric) is not None for r in cohort)]
            if not available:
                continue
            metrics, labels = zip(*available)
            fig, axes = plt.subplots(len(metrics), 1, sharex=True, figsize=(6.6, 1.35*len(metrics)+.85),
                                     squeeze=False, layout="constrained")
            axes = axes[:, 0]
            cohort_points(axes, ordered, groups, metrics)
            for ax, label in zip(axes, labels):
                ax.set_ylabel(label)
            axes[0].legend(ncols=2, loc="best")
            axes[-1].set_xticks(range(len(ordered)), [sweep[k][1] for k in ordered])
            axes[-1].set_xlabel("Applied pulse magnitude (N)" if stress == "pulse" else "Contact friction scale")
            if any(not math.isfinite(level) for level, _ in sweep.values()):
                axes[-1].set_xlabel(f"{stress.title()} condition")
            fig.suptitle(label_group(fruit, case))
            name = slug(stress, "sweep", fruit, case)
            save(fig, out, name)
            written.append(name)
    return written


def plot_mango(trials, levels, out):
    mango = [r for r in trials if r["fruit"] == "mango" and r["strategy"] in (V1, V2)]
    if not mango:
        return False
    geometry = [r for r in mango if r["condition"] == "standard" or "mango" in levels.get(r["condition"], {})
                or "mango" in r["condition"].lower()]
    groups = grouping(({**r, "cohort": (r["mango_case"], r["condition"])} for r in (geometry or mango)),
                      ("cohort", "strategy"))
    cases = sorted({cohort for cohort, _ in groups}, key=lambda key: (key[1] != "standard", key))
    fig, axes = plt.subplots(2, 1, figsize=(max(4.8, len(cases)*1.35), 4.0), sharex=True, layout="constrained")
    cohort_points(axes, cases, groups, ("success", "peak_normal_n"), connect=False)
    labels = [f"{case_name(case)}\n{case_name(condition)}" for case, condition in cases]
    axes[1].set_xticks(range(len(cases)), labels)
    axes[1].set_xlabel("Scanned case and condition")
    axes[0].set_ylabel("Full-cycle success")
    axes[1].set_ylabel("Raw peak pad (N)")
    axes[0].legend(ncols=2, loc="best")
    save(fig, out, "mango_generalization")
    return True


def series(rows, field):
    return np.array([np.nan if (v := number(row.get(field))) is None else v for row in rows])


def choose_pairs(pairs, minimum_sources=None):
    main = [(identity, left, right) for identity, left, right in pairs if identity["reference"] == V1
            and identity["strategy"] == V2 and (minimum_sources is None or minimum_sources(left, right))]
    result = {}
    for identity, left, right in sorted(main, key=lambda pair: (
        pair[0]["condition"] != "standard", not (success(pair[1]) and success(pair[2])), pair[0]["seed"],
        pair[0]["condition"],
    )):
        result.setdefault((identity["fruit"], identity["mango_case"]), (identity, left, right))
    return list(result.values())


def plot_wrench(pairs, out):
    written = []
    for identity, left, right in choose_pairs(pairs, lambda _a, b: b["has_wrench"]):
        keys = (("force_residual_n", "observed_force_residual_n"),
                ("torque_residual_nm", "observed_torque_residual_nm"), ("solve_us",), ("peak_target_n",))
        labels = ("Force residual (N)", "Torque residual (N·m)", "Allocation time (µs)", "Peak target (N)")
        fig, axes = plt.subplots(4, 1, sharex=True, figsize=(6.7, 6.3), layout="constrained")
        data = read_csv(right["trace_folder"] / "wrench_state.csv")
        baseline_data = read_csv(left["trace_folder"] / "wrench_state.csv")
        time = series(data, "time_s")
        solve = np.isfinite(series(data, "solve_us"))
        valid = series(data, "valid") != 0.
        previous = None
        for t, row in zip(time, data):
            phase = row["phase"]
            if phase != previous:
                for ax in axes:
                    ax.axvline(t, color="#7f8c9c", alpha=.26, lw=.7)
                previous = phase
        for ax, fields, label in zip(axes, keys, labels):
            for key in fields:
                values = series(data, key)
                observed = key.startswith("observed_")
                mask = np.isfinite(values) & (valid if observed else solve)
                if mask.any():
                    ax.plot(time[mask], values[mask], marker="." if not observed or mask.sum() == 1 else None, lw=.9,
                            color=STYLE[V2]["color"] if observed or len(fields) == 1 else "#976b23",
                            label=f"{LABEL[V2]} observed" if observed else (
                                f"{LABEL[V2]} allocated" if len(fields) > 1 else LABEL[V2]))
                if observed and baseline_data:
                    baseline_values = series(baseline_data, key)
                    baseline_valid = series(baseline_data, "valid") != 0.
                    mask = np.isfinite(baseline_values) & baseline_valid
                    if mask.any():
                        ax.plot(series(baseline_data, "time_s")[mask], baseline_values[mask], ls="--",
                                color=STYLE[V1]["color"], lw=.9, label=f"{LABEL[V1]} observed")
            ax.set_ylabel(label)
        baseline = read_csv(left["trace_folder"] / "five_finger_state.csv")
        timing = series(baseline, "solver_us")
        mask = np.isfinite(timing)
        if mask.any():
            axes[2].plot(series(baseline, "time_s")[mask], timing[mask], color=STYLE[V1]["color"],
                         ls="--", marker=".", ms=2.5, lw=.9, label=LABEL[V1])
        for ax in axes:
            ax.set_ylim(bottom=0.)
            if ax.get_legend_handles_labels()[0]:
                ax.legend(ncols=2, loc="best")
        axes[-1].set_xlabel("Simulation time (s)")
        fig.suptitle(f"{label_group(identity['fruit'], identity['mango_case'])} · "
                     f"{case_name(identity['condition'])} · seed {identity['seed']}")
        name = slug("wrench_trace", *(identity[k] for k in ("fruit", "mango_case", "condition", "seed")))
        save(fig, out, name)
        written.append(name)
    return written


def plot_stage_peaks(deltas, out):
    picked = [row for row in deltas if row["phase"] and row["metric"] == "peak_normal_n"
              and row["reference"] == V1 and row["strategy"] == V2 and row["both_completed"]]
    if not picked:
        return None
    order = ("APPROACH", "OPEN_APPROACH", "ALIGN_ABOVE", "SIZE_ESTIMATE", "PRESHAPE_AND_CLOSE",
             "CONTACT", "PROBE", "CONTACT_CONFIRMED", "FORCE_ADJUST", "WRAP", "GRASP_STABLE",
             "SUPPORT_CHECK", "LIFT", "HOLD", "TRANSPORT", "RECOVERY", "PLACE", "RELEASE", "RETREAT")
    fruits = sorted({row["fruit"] for row in picked})
    fig, axes = plt.subplots((len(fruits) + 1) // 2, 2, figsize=(10., 6.8), squeeze=False,
                             sharex=True, layout="constrained")
    for axis, fruit in zip(axes.flat, fruits):
        by_phase = grouping([row for row in picked if row["fruit"] == fruit], ("phase",))
        phases = [phase for phase in order if (phase,) in by_phase]
        pos = np.arange(len(phases))
        for shift, name, key in ((-.16, V1, "reference_value"), (.16, V2, "value")):
            peaks = [np.mean([row[key] for row in by_phase[(phase,)]]) for phase in phases]
            axis.barh(pos + shift, peaks, height=.29, color=STYLE[name]["color"], label=LABEL[name])
        axis.set_yticks(pos, [f"{phase.replace('_', ' ').title()} · {len(by_phase[(phase,)])}" for phase in phases])
        axis.invert_yaxis()
        axis.set_title(fruit.title())
    for axis in list(axes.flat)[len(fruits):]:
        axis.set_visible(False)
    handles, labels = axes.flat[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside upper center", ncols=2)
    fig.supxlabel("Mean single-finger phase peak (N) · jointly completed trials")
    name = "paired_stage_peaks"
    save(fig, out, name)
    return name


def plot_finger_trace(pairs, out):
    selected = next(((identity, left, right) for identity, left, right in pairs
                     if identity["reference"] == V1 and identity["strategy"] == V2
                     and identity["fruit"] == "mango" and identity["condition"] == "standard"
                     and success(left) and success(right)), None)
    if selected is None:
        return None
    identity, left, right = selected
    curves = [read_csv(trial["trace_folder"] / "five_finger_state.csv") for trial in (left, right)]
    if not all(curves):
        return None
    fig, axes = plt.subplots(5, 1, figsize=(8., 6.2), sharex=True, sharey=True, layout="constrained")
    for axis, digit in zip(axes, DIGITS):
        for strategy, rows in zip((V1, V2), curves):
            axis.plot(series(rows, "time_s"), series(rows, f"{digit}_normal_n"), label=LABEL[strategy],
                      color=STYLE[strategy]["color"], ls=STYLE[strategy]["linestyle"], lw=1.)
        axis.plot(series(curves[1], "time_s"), series(curves[1], f"{digit}_target_n"),
                  label="V2 target", color="#59616b", ls=":", lw=.8)
        axis.set_ylabel(digit.title())
    axes[0].legend(ncols=3, loc="upper left")
    axes[-1].set_xlabel("Simulation time (s)")
    fig.supylabel("Normal force (N)")
    fig.suptitle(f"Scanned mango · standard · seed {identity['seed']}")
    name = "mango_five_finger_loads"
    save(fig, out, name)
    return name


def plot_solver_times(trials, out):
    solved = [row for row in trials if row["strategy"] == V2 and number(row.get("solver_median_us")) is not None]
    if not solved:
        return None
    fig, axis = plt.subplots(figsize=(6.5, 3.1), layout="constrained")
    for index, ((fruit,), rows) in enumerate(sorted(grouping(solved, ("fruit",)).items())):
        for shift, key, marker, label in ((-.12, "solver_median_us", "o", "Trial median"),
                                         (.12, "solver_p95_us", "x", "Trial P95")):
            values = [value / 1000. for row in rows if (value := number(row.get(key))) is not None]
            axis.scatter(np.full(len(rows), index + shift), values, s=22, alpha=.63,
                         marker=marker, color=STYLE[V2]["color"], label=label if index == 0 else None)
        axis.text(index, 1.025, f"n={len(rows)}", ha="center", transform=axis.get_xaxis_transform())
    axis.set_xticks(range(len({row["fruit"] for row in solved})), sorted({row["fruit"].title() for row in solved}))
    axis.set_ylabel("Allocation time (ms)")
    axis.legend(ncols=2)
    name = "v2_solver_timing"
    save(fig, out, name)
    return name


def build_report(trials, levels, out, sources):
    phase_rows, wrench_rows, failures = [], [], []
    for trial in trials:
        identity = select(trial, (*IDENTITY, "strategy"))
        trial["phases"] = phase_peaks(trial)
        trace = trial["trace_folder"]
        wrench = read_csv(trace / "wrench_state.csv")
        trial["has_wrench"] = bool(wrench)
        phase_rows.extend(dict(**identity, phase=phase, **values) for phase, values in trial["phases"].items())
        wrench_rows.extend(wrench_summary(trial, wrench))
        if not success(trial) or number(trial.get("valid")) == 0:
            fields = (*MILESTONES, "failure_phase", "failure_reason", "peak_normal_n", "trace_folder")
            failures.append({**identity, **select(trial, fields)})
    audit, pairs = match_trials(trials)
    deltas = list(matched_deltas(pairs))
    aggregate = aggregate_trials(trials)
    aggregate_fields = list(aggregate[0])
    write_csv(out / "aggregate.csv", aggregate_fields, aggregate)
    write_csv(out / "mango_generalization.csv", aggregate_fields, [r for r in aggregate if r["fruit"] == "mango"])
    write_csv(out / "failures.csv", (*IDENTITY, "strategy", *MILESTONES, "failure_phase", "failure_reason",
                                    "peak_normal_n", "trace_folder"), failures)
    write_csv(out / "raw_phase_peaks.csv", (*IDENTITY, "strategy", "phase", "samples", *PHASE_METRICS), phase_rows)
    write_csv(out / "pair_audit.csv", (*PAIR_IDENTITY, "status", "checked_fields", "mismatched_fields"), audit)
    write_csv(out / "paired_deltas.csv", (*PAIR_IDENTITY, "both_completed", *DELTA_FIELDS), deltas)
    write_csv(out / "paired_summary.csv", (*IDENTITY[:3], "reference", "strategy", "phase", "metric", "population",
                                         "n", "mean_delta", "median_delta", "min_delta", "max_delta",
                                         "negative", "ties", "positive", "sign_p"), paired_summary(deltas))
    write_csv(out / "wrench_allocations.csv", (*IDENTITY, "strategy", *WRENCH_FIELDS), wrench_rows)
    plt.rcParams.update({"font.family": "serif", "font.serif": ["Times New Roman", "Liberation Serif", "DejaVu Serif"],
                         "svg.fonttype": "none", "font.size": 10, "axes.grid": True, "axes.axisbelow": True,
                         "grid.alpha": .23, "axes.spines.top": False, "axes.spines.right": False,
                         "legend.frameon": False})
    figures = plot_stress(trials, levels, out) + plot_wrench(pairs, out)
    figures.extend(name for name in (plot_stage_peaks(deltas, out), plot_finger_trace(pairs, out),
                                     plot_solver_times(trials, out)) if name)
    if plot_mango(trials, levels, out):
        figures.append("mango_generalization")
    write_report(out, sources, trials, audit, pairs, failures, figures)


def write_report(out, sources, trials, audit, pairs, failures, figures):
    complete = sum(success(row) for row in trials)
    main = [(left, right) for identity, left, right in pairs if identity["reference"] == V1]
    common = sum(success(left) and success(right) for left, right in main)
    only_v1 = sum(success(left) and not success(right) for left, right in main)
    only_v2 = sum(success(right) and not success(left) for left, right in main)
    neither = len(main) - common - only_v1 - only_v2
    lines = ["# V1 and V2 grasp benchmark", "", f"Across recorded strategies, {complete}/{len(trials)} trials completed the full cycle.",
             f"Among {len(main)} matched V1/V2 pairs, both completed in {common}, only V1 completed in {only_v1}, "
             f"only V2 completed in {only_v2}, and neither completed in {neither}.",
             f"Failure and invalid trial records: {len(failures)}.", "", "## Trial and pair results", "",
             "- [All trial groups](aggregate.csv) give success counts over scheduled trials and medians of finite measurements. Every metric has a measurement count.",
             "- [Failure records](failures.csv) include incomplete and invalid trials. Recorded failure phase and reason are preserved.",
             "- [Raw phase peaks](raw_phase_peaks.csv) use unsmoothed fruit-pad normal forces at physics cadence. Phase labels follow the recordings. An unreached or unrecorded phase has no row.",
             "- [Pair audit](pair_audit.csv) identifies pairs by condition, fruit, scanned mango case and seed. A metadata mismatch excludes that pair from the paired statistics. Partial metadata indicates which fields were checked.",
             "- [Paired deltas](paired_deltas.csv) subtract the reference strategy from the comparison. For V2 ablations the reference is full V2. [Paired summaries](paired_summary.csv) give all matched finite measurements and the subset where both strategies completed the cycle.",
             "- The paired summaries report direction counts, mean, median, range, and the exact two-sided sign-test p-value over nonzero differences. Ties use an absolute tolerance of 1e-9. The p-values are unadjusted and each cohort should be read with its sample size.",
             "- [Scanned mango cases](mango_generalization.csv) retain results for each evaluated case and condition.",
             "- [Wrench allocation statistics](wrench_allocations.csv) give finite-value counts and per-trial median, 95th percentile, and maximum by recorded phase and solver status. Predicted residuals, targets, and timings use solver-call rows. Observed residuals use valid sensing rows.", ""]
    incomplete = sum(r["status"] in {"mismatch", "missing_trial"} for r in audit)
    if incomplete:
        lines.extend([f"The pair audit records {incomplete} mismatched or missing comparisons.", ""])
    if figures:
        lines.extend(["## Figures", "", "Stress and mango plots show all-trial full-cycle success and finite metric values. "
                      "Faint points show individual trials and solid markers show group medians. Pulse displacement uses recorded deliveries. "
                      "Recovery timing includes trials that meet the recovery criterion. Censor counts are in the aggregate. "
                      "Wrench examples prefer standard conditions and the lowest seed completed by both strategies. "
                      "Vertical lines mark changes in the V2 sensing phase.", ""])
        lines.extend(f"- [{case_name(name)}]({name}.svg)" for name in figures)
    lines.extend(["", "## Source summaries", "", *(f"- `{source / 'summary.csv'}`" for source in sources), ""])
    (out / "report.md").write_text("\n".join(lines), encoding="utf-8")


def replay_files(trial):
    folder = trial["trace_folder"]
    names = ("scene.xml", "physics.npz", "telemetry.csv")
    if trial["fruit"] == "mango":
        return all((folder.parent / name).is_file() for name in names)
    return (folder / "grasp.xml").is_file() and (folder / "grasp_trajectory.csv").is_file()


def render_mango(folder, output, ffmpeg):
    from continuous_replay import ContinuousReplay, write_video

    folder = folder.absolute()
    replay = ContinuousReplay(folder)
    # The continuous renderer writes beside replay.folder. Stage only its scene and
    # resolve asset references against the original recording before writing there.
    with TemporaryDirectory(prefix="mango_replay_", dir=output.parent) as staging:
        replay.folder = Path(staging)
        scene = ET.parse(folder / "scene.xml")
        for element in scene.iter():
            for attribute, filename in element.attrib.items():
                if attribute.startswith("file") and filename:
                    element.set(attribute, str((folder / filename).resolve()))
        scene.write(replay.folder / "scene.xml", encoding="utf-8")
        movie, manifest = write_video(replay, ffmpeg, 15)
        movie.replace(output)
        manifest.replace(output.with_suffix(".frames.csv"))


def render_replays(pairs, out, ffmpeg):
    from report_tactile_benchmark import render_video

    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "mango"))
    selected = choose_pairs(pairs, lambda left, right: replay_files(left) and replay_files(right))
    if not selected:
        raise ValueError("No matched V1/V2 pairs have complete replay inputs")
    out.mkdir(exist_ok=True)
    for identity, left, right in selected:
        for trial in (left, right):
            strategy = trial["strategy"]
            name = slug(identity["fruit"], identity["mango_case"], identity["condition"], "seed", identity["seed"], strategy)
            output = out / f"{name}.mp4"
            if trial["fruit"] == "mango":
                render_mango(trial["trace_folder"].parent, output, ffmpeg)
            else:
                render_video(trial["trace_folder"], output, ffmpeg, trial.get("mode", "adaptive"), identity["seed"],
                             label=f"{identity['fruit'].title()} · {LABEL[strategy]}")
            subprocess.run([ffmpeg, "-nostdin", "-v", "error", "-xerror", "-i", str(output),
                            "-an", "-f", "null", "-"], check=True)
            print(output, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path, help="Campaign directory containing summary.csv")
    parser.add_argument("--additional-run", type=Path, action="append", default=[])
    parser.add_argument("--output", type=Path, help="Report directory (default: RUN/wrench_report)")
    parser.add_argument("--videos", action="store_true", help="Also render matched V1 and V2 replays")
    parser.add_argument("--videos-only", action="store_true", help="Render matched replays without rebuilding tables")
    parser.add_argument("--ffmpeg", default=shutil.which("ffmpeg"))
    args = parser.parse_args()
    if (args.videos or args.videos_only) and not args.ffmpeg:
        parser.error("Provide a libx264-enabled FFmpeg executable with --ffmpeg")
    sources = [source.resolve() for source in (args.run, *args.additional_run)]
    out = (args.output or sources[0] / "wrench_report").resolve()
    try:
        trials, levels = load_trials(sources)
        if out in sources:
            raise ValueError("Choose an output directory separate from the source summaries")
        out.mkdir(parents=True, exist_ok=True)
        if not args.videos_only:
            build_report(trials, levels, out, sources)
        if args.videos or args.videos_only:
            _, pairs = match_trials(trials)
            render_replays(pairs, out / "replays", args.ffmpeg)
    except (ValueError, KeyError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
