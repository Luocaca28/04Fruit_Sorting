"""Recompute paired V1 force peaks from archived physics and controller traces."""

import argparse
from collections import deque
from concurrent.futures import ProcessPoolExecutor
import csv
import json
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
from matplotlib import pyplot as plt
from matplotlib.lines import Line2D


PROJECT = Path(__file__).resolve().parents[3]
OUTPUTS = PROJECT / "outputs/sharpa"
CAMPAIGNS = tuple(OUTPUTS / f"core_algorithm_2026-11-30_{name}"
                  for name in ("formal", "standard_extension"))
DIGITS = ("thumb", "index", "middle", "ring", "pinky")
STRATEGIES = ("repaired", "ours_v1")
COLORS = {"repaired": "#26708B", "ours_v1": "#B14E36"}
LABELS = {"repaired": "Repaired", "ours_v1": "V1"}
PAIR_KEYS = ("condition", "fruit", "seed")
MATCHED_FIELDS = ("initial_x_m", "initial_y_m", "scene_sha256", "target_sha256")
PHASES = {
    "Approach": {"APPROACH", "OPEN_APPROACH", "ALIGN_ABOVE", "SIZE_ESTIMATE", "VISION_MEASUREMENT",
                 "PRE_TOUCH", "PRESHAPE", "PRESHAPE_AND_CLOSE"},
    "Contact": {"CONTACT", "FORCE_ADJUST", "PROBE", "CONTACT_CONFIRMED", "WRAP", "GRASP_STABLE"},
    "Support check": {"SUPPORT_CHECK", "SUPPORT_LOWER"},
    "Lift": {"LIFT"},
    "Hold": {"HOLD"},
    "Transport": {"TRANSPORT"},
    "Place": {"PLACE"},
    "Release / retreat": {"RELEASE", "RETREAT", "RETURN_HOME"},
    "Recovery": {"RECOVERY"},
    "Terminal": {"SUCCESS", "FAILED"},
}
PHASE_MAP = {phase: group for group, states in PHASES.items() for phase in states}
RAW_FORCE = [f"ball_normal_{digit}_n" for digit in DIGITS]
RAW_CONTEXT = ("ball_table_normal_n", "hand_vertical_support_n", "ball_nonpad_normal_n",
               "hand_self_normal_n", "hand_table_normal_n", "fruit_bin_normal_n",
               "ball_clearance_mm", "palm_gap_mm", "max_penetration_mm", "tip_count")
TARGET = [f"{digit}_target_n" for digit in DIGITS]
STIFFNESS = [f"{digit}_stiffness_confidence" for digit in DIGITS]
PROBE_PHASES = {"PROBE", "WRAP", "CONTACT", "FORCE_ADJUST"}
STIFFNESS_INPUTS = ("contacts", "confidence", "normal_n", "closing_m_s",
                    *(f"{key}_{axis}" for key in ("point_fruit_m", "normal_fruit") for axis in "xyz"))


def read_dicts(path):
    with path.open(newline="", encoding="utf-8") as stream:
        return list(csv.DictReader(stream))


def columns(path, numeric, *, phase_key="phase", optional=()):
    """Load selected columns without a dataframe dependency or whole-row dictionaries."""
    with path.open(newline="", encoding="utf-8") as stream:
        reader = csv.reader(stream)
        header = {name: i for i, name in enumerate(next(reader))}
        phase_index = header[phase_key]
        absent = set(numeric) - header.keys() - set(optional)
        if absent:
            raise ValueError(f"Missing columns {sorted(absent)} in {path}")
        selected = [(i, header[name]) for i, name in enumerate(numeric) if name in header]
        result = {name: [] for name in numeric}
        phases = []
        for row in reader:
            phases.append(row[phase_index])
            for output, input_index in selected:
                value = row[input_index]
                result[numeric[output]].append({"True": 1., "False": 0.}[value] if value in {"True", "False"}
                                               else float(value) if value else np.nan)
    if not phases:
        raise ValueError(f"Empty trace {path}")
    return {name: np.asarray(values, dtype=float) if values else np.full(len(phases), np.nan)
            for name, values in result.items()} | {"phase": np.asarray(phases)}


def align_previous(raw, sampled, values, max_age_s):
    raw_t, observed_t = raw["time_s"], sampled["time_s"]
    previous = np.maximum(0, np.searchsorted(observed_t, raw_t + 1e-8, side="right") - 1)
    starts = np.r_[True, raw["phase"][1:] != raw["phase"][:-1]]
    phase_from = np.maximum.accumulate(np.where(starts, raw_t, -np.inf))
    age = np.maximum(0., raw_t - observed_t[previous])
    match = ((observed_t[previous] + 1e-8 >= phase_from)
             & (observed_t[previous] <= raw_t + 1e-8)
             & (sampled["phase"][previous] == raw["phase"]) & (age <= max_age_s + 1e-8))
    return {key: np.where(match, sampled[key][previous], np.nan) for key in values}, np.where(match, age, np.nan)


def stiffness_attrition(state, trial, active_n):
    """Replay the archived effective-stiffness gates from the logged online inputs."""
    probing = np.isin(state["phase"], sorted(PROBE_PHASES)) & (state["valid"] == 1.)
    dt = state["sample_interval_s"]
    rows = []
    for digit in DIGITS:
        count, confidence, force, speed = (state[f"{digit}_{field}"] for field in STIFFNESS_INPUTS[:4])
        point, normal = (np.column_stack([state[f"{digit}_{key}_{axis}"] for axis in "xyz"])
                         for key in ("point_fruit_m", "normal_fruit"))
        eligible = probing & (count == 1) & (confidence >= .50)
        closing = eligible & np.isfinite(force) & np.isfinite(speed) & (speed >= 0.) & (speed <= .008)
        counters = dict(probing_valid_samples=int(probing.sum()),
                        probing_loaded_samples=int(np.count_nonzero(probing & (force >= active_n))),
                        probing_single_point_samples=int(np.count_nonzero(probing & (count == 1))),
                        eligible_single_point_samples=int(eligible.sum()),
                        eligible_and_loaded_samples=int(np.count_nonzero(eligible & (force >= active_n))),
                        eligible_closure_speed_samples=int(closing.sum()), locality_resets=0,
                        longest_window_samples=0, windows_ge_6_samples=0, max_excursion_m=0.,
                        windows_ge_35_um_and_ge_6_samples=0, windows_ge_25_mn_force_excursion=0,
                        positive_slope_r2_ge_0_70_windows=0, replay_confidence_ge_0_50=0)
        window = deque()
        elapsed = compression = 0.
        replayed = np.zeros(len(dt))
        for i in range(len(dt)):
            if not closing[i]:
                window.clear()
                elapsed = compression = 0.
                continue
            if window and (np.linalg.norm(point[i] - anchor_point) > .0012
                           or normal[i] @ anchor_normal < .97):
                window.clear()
                elapsed = compression = 0.
                counters["locality_resets"] += 1
            if window:
                compression += dt[i] * .5 * (speed[i] + window[-1][3])
            else:
                anchor_point, anchor_normal = point[i], normal[i]
            elapsed += dt[i]
            window.append((elapsed, compression, force[i], speed[i]))
            while window[0][0] < elapsed - .24:
                window.popleft()
            counters["longest_window_samples"] = max(counters["longest_window_samples"], len(window))
            span = window[-1][1] - window[0][1]
            counters["max_excursion_m"] = max(counters["max_excursion_m"], span)
            if len(window) < 6:
                continue
            counters["windows_ge_6_samples"] += 1
            if span < .000035:
                continue
            counters["windows_ge_35_um_and_ge_6_samples"] += 1
            x, y = np.asarray(window)[:, 1:3].T
            if np.ptp(y) < .025:
                continue
            counters["windows_ge_25_mn_force_excursion"] += 1
            dx, dy = x - x.mean(), y - y.mean()
            slope = (dx @ dy) / (dx @ dx)
            residual = dy - slope * dx
            fit = 1. - (residual @ residual) / (dy @ dy)
            if slope <= 0. or fit < .70:
                continue
            counters["positive_slope_r2_ge_0_70_windows"] += 1
            replayed[i] = min(1., span / (.000035 * 3)) * fit
        logged = state[f"{digit}_stiffness_confidence"]
        counters["replay_confidence_ge_0_50"] = int(np.count_nonzero(replayed >= .50))
        row = {field: trial[field] for field in (*PAIR_KEYS, "strategy", "success")}
        rows.append(dict(**row, digit=digit, **counters, logged_confidence_ge_0_50=int(np.count_nonzero(logged >= .50)),
                         logged_fit_windows=int(np.count_nonzero(logged > 0.)),
                         max_replay_confidence_delta=float(np.max(np.abs(logged - replayed)))))
    return rows


def trial_data(task):
    campaign, row, allocation = task
    mango = row["fruit"] == "mango"
    folder = campaign / row["trace_folder"]
    raw_path = folder / ("trajectory.csv" if mango else "grasp_trajectory.csv")
    round_targets = [f"v2_target_{digit}_n" for digit in DIGITS]
    round_filtered = [f"benchmark_filtered_{digit}_n" for digit in DIGITS]
    numeric = ["time_s", *RAW_FORCE, *RAW_CONTEXT] + ([] if mango else round_targets + round_filtered)
    raw = columns(raw_path, numeric, optional=("fruit_bin_normal_n",))
    dt = json.loads((folder / "five_finger_schema.json").read_text(encoding="utf-8"))["dt_s"]
    time = raw["time_s"]
    if not np.allclose(np.diff(time), dt, rtol=1e-5, atol=1e-8):
        raise ValueError(f"Physics trace is not a continuous {dt:g} s series at {raw_path}")
    state_names = ["time_s", "solve_count", "valid", "sample_interval_s", *TARGET, *STIFFNESS]
    state_names.extend(f"{digit}_{field}" for digit in DIGITS for field in STIFFNESS_INPUTS)
    state = columns(folder / "five_finger_state.csv", state_names)
    sampled, state_age = align_previous(raw, state, ["solve_count", *TARGET],
                                        allocation["sample_period_s"] + dt)
    if mango:
        targets = np.column_stack([sampled[key] for key in TARGET])
        filtered_names = [f"filtered_{digit}_n" for digit in DIGITS]
        normal_names = [f"normal_{digit}_n" for digit in DIGITS]
        readings = columns(folder / "finger_forces.csv", ["time_s", *filtered_names, *normal_names],
                           phase_key="state")
        if not np.array_equal(readings["time_s"], time) or not np.array_equal(readings["phase"], raw["phase"]):
            raise ValueError(f"Mango raw and feedback clocks disagree at {folder}")
        filtered = np.column_stack([readings[key] for key in filtered_names])
        target_source = "mango_wrap_reconstruction_previous_sample"
    else:
        targets = np.column_stack([raw[key] for key in round_targets])
        filtered = np.column_stack([raw[key] for key in round_filtered])
        target_source = "round_trajectory_same_step"
    forces = np.column_stack([raw[key] for key in RAW_FORCE])
    groups = np.asarray([PHASE_MAP[phase] for phase in raw["phase"]])
    if not np.isfinite(forces).all() or np.any(forces < 0.):
        raise ValueError(f"Invalid raw pad force in {raw_path}")
    if mango and not np.allclose(forces, np.column_stack([readings[key] for key in normal_names]), atol=1e-9):
        raise ValueError(f"Mango trajectory and feedback raw normals disagree at {folder}")
    key = {name: row[name] if name != "seed" else int(row[name]) for name in PAIR_KEYS}
    trial = dict(campaign=campaign.name, **key, strategy=row["strategy"], success=row["success"] == "True",
                 valid=row["valid"] == "True", failure_phase=row["failure_phase"],
                 failure_reason=row["failure_reason"], raw_trace=str(raw_path.relative_to(campaign)),
                 indexed_peak_n=float(row["peak_normal_n"]), dt_s=dt, total_raw_steps=len(time),
                 total_state_samples=len(state["time_s"]), total_solves=int(state["solve_count"].max()),
                 **{f"{digit}_stiffness_samples_ge_0_5": int(np.count_nonzero(state[col] >= .50))
                    for digit, col in zip(DIGITS, STIFFNESS)},
                 **{f"{digit}_max_stiffness_confidence": float(np.nanmax(state[col]))
                    for digit, col in zip(DIGITS, STIFFNESS)})
    i, finger = np.unravel_index(forces.argmax(), forces.shape)
    if not np.isclose(forces[i, finger], trial["indexed_peak_n"], rtol=0., atol=1e-9):
        raise ValueError(f"Recomputed peak disagrees with index at {raw_path}")
    starts = np.r_[True, raw["phase"][1:] != raw["phase"][:-1]]
    phase_t = time - np.maximum.accumulate(np.where(starts, time, -np.inf))
    first_place_support = np.flatnonzero((raw["phase"] == "PLACE") & (raw["ball_table_normal_n"] >= .10))
    support_time = time[first_place_support[0]] if first_place_support.size else np.nan
    freeze_time = np.nan
    if mango:
        freeze_time = next((float(event["time_s"]) for event in read_dicts(folder / "events.csv")
                            if event["state"] == "PLACE" and event["event"] == "table_contact"), np.nan)
    first_alloc = np.flatnonzero(state["solve_count"] > 0.)
    trial["first_observed_solve_s"] = state["time_s"][first_alloc[0]] if first_alloc.size else np.nan
    trial["first_place_table_ge_0_10_n_s"] = support_time

    def force_row(index, digit_index):
        measured = forces[index, digit_index]
        target = targets[index, digit_index]
        return dict(time_s=time[index], phase=raw["phase"][index], stage=groups[index],
                    phase_elapsed_s=phase_t[index], time_since_place_table_ge_0_10_n_s=time[index] - support_time,
                    time_since_mango_place_hold_event_s=time[index] - freeze_time,
                    digit=DIGITS[digit_index], raw_normal_n=measured, target_n=target,
                    raw_minus_target_n=measured - target, filtered_normal_n=filtered[index, digit_index],
                    target_source=target_source if np.isfinite(target) else "",
                    target_age_s=(state_age[index] if mango else 0.) if np.isfinite(target) else np.nan,
                    observed_solve_count=sampled["solve_count"][index],
                    **{name: raw[name][index] for name in RAW_CONTEXT})

    peak = trial | force_row(i, finger)
    if peak["raw_normal_n"] == 0.:
        peak["digit"] = ""  # All pads tie at zero before contact.
    per_phase = []
    for name in dict.fromkeys(raw["phase"]):
        indices = np.flatnonzero(raw["phase"] == name)
        for d in range(len(DIGITS)):
            j = indices[np.argmax(forces[indices, d])]
            per_phase.append(trial | force_row(j, d))
    trace = []
    for j in np.flatnonzero(np.abs(time - time[i]) <= .15 + 1e-8):
        trace.append(dict(**key, strategy=row["strategy"], success=trial["success"],
                          t_from_peak_s=time[j] - time[i], **force_row(j, finger),
                          **{name: raw[name][j] for name in RAW_FORCE}))
    return peak, per_phase, trace, stiffness_attrition(state, trial, allocation["active_n"])


def load_tasks(campaigns):
    tasks = []
    seen = set()
    counts = {}
    for campaign in campaigns:
        index = read_dicts(campaign / "summary.csv")
        config = json.loads((campaign / "experiment_config.json").read_text(encoding="utf-8"))
        allocation = config["suite"]["allocation"]
        audit = {tuple(r[key] for key in PAIR_KEYS): r for r in read_dicts(campaign / "pair_audit.csv")}
        grouped = {}
        for row in index:
            if row["strategy"] in STRATEGIES:
                key = tuple(row[field] for field in PAIR_KEYS)
                group = grouped.setdefault(key, {})
                if row["strategy"] in group or key in seen:
                    raise ValueError(f"Duplicate trial {key} {row['strategy']}")
                group[row["strategy"]] = row
        for key, group in grouped.items():
            if set(group) != set(STRATEGIES) or audit[key]["matched"] != "True":
                raise ValueError(f"Unmatched trial {key}")
            a, b = (group[s] for s in STRATEGIES)
            if any(not a[field] or a[field] != b[field] for field in MATCHED_FIELDS):
                raise ValueError(f"Scene, target or initial XY mismatch in {key}")
            if a["valid"] != "True" or b["valid"] != "True":
                raise ValueError(f"Invalid trial in paired benchmark {key}")
            tasks.extend((campaign, group[strategy], allocation) for strategy in STRATEGIES)
            seen.add(key)
        counts[campaign.name] = {"indexed_trials": len(index), "selected_trials": len(grouped) * len(STRATEGIES),
                                 "git_head": config["git_head"]}
    return tasks, counts


def pair_rows(peaks):
    grouped = {}
    for row in peaks:
        key = tuple(row[field] for field in PAIR_KEYS)
        grouped.setdefault(key, {})[row["strategy"]] = row
    pairs = []
    compared = ("success", "failure_phase", "failure_reason", "phase", "digit", "time_s", "raw_normal_n",
                "target_n", "raw_minus_target_n", "filtered_normal_n", "ball_table_normal_n",
                "time_since_place_table_ge_0_10_n_s", "observed_solve_count")
    for key, pair in grouped.items():
        repaired, v1 = (pair[s] for s in STRATEGIES)
        pairs.append(dict(zip(PAIR_KEYS, key), campaign=repaired["campaign"],
                          both_succeeded=repaired["success"] and v1["success"],
                          peak_delta_n=v1["raw_normal_n"] - repaired["raw_normal_n"],
                          target_at_peak_delta_n=v1["target_n"] - repaired["target_n"],
                          residual_at_peak_delta_n=v1["raw_minus_target_n"] - repaired["raw_minus_target_n"],
                          **{f"{strategy}_{field}": pair[strategy][field]
                             for strategy in STRATEGIES for field in compared}))
    return pairs


def stage_pairs(per_phase, pairs):
    strongest = {}
    for row in per_phase:
        key = (*(row[field] for field in PAIR_KEYS), row["strategy"], row["stage"])
        if key not in strongest or row["raw_normal_n"] > strongest[key]["raw_normal_n"]:
            strongest[key] = row
    results = []
    for pair in pairs:
        key = tuple(pair[field] for field in PAIR_KEYS)
        for stage in PHASES:
            a, b = (strongest.get((*key, strategy, stage)) for strategy in STRATEGIES)
            if a is None or b is None:
                continue
            results.append(dict(zip(PAIR_KEYS, key), stage=stage, both_succeeded=pair["both_succeeded"],
                                repaired_peak_n=a["raw_normal_n"], ours_v1_peak_n=b["raw_normal_n"],
                                peak_delta_n=b["raw_normal_n"] - a["raw_normal_n"],
                                repaired_phase=a["phase"], repaired_digit=a["digit"],
                                ours_v1_phase=b["phase"], ours_v1_digit=b["digit"]))
    return results


def write_csv(path, rows):
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        for row in rows:
            writer.writerow({key: "" if isinstance(value, (float, np.floating)) and np.isnan(value) else value
                             for key, value in row.items()})


def save_figure(fig, path):
    with matplotlib.rc_context({"svg.fonttype": "none"}):
        for extension in ("png", "svg"):
            fig.savefig(path.with_suffix(f".{extension}"), dpi=180)
    plt.close(fig)


def render_phases(stages, output):
    fruits = [fruit for fruit in ("apple", "orange", "tomato", "mango")
              if any(row["both_succeeded"] and row["fruit"] == fruit for row in stages)]
    phases = [group for group in PHASES if any(r["stage"] == group and r["both_succeeded"] for r in stages)]
    fig, axes = plt.subplots(2, 2, figsize=(10.6, 6.9), layout="constrained", sharex=True, sharey=True)
    for ax, fruit in zip(axes.flat, fruits):
        for j, phase in enumerate(phases):
            for condition, x, marker, color in (("standard", -.10, "o", "#26708B"),
                                                ("carry_pulse", .10, "^", "#B14E36")):
                values = [row["peak_delta_n"] for row in stages if row["both_succeeded"]
                          and row["fruit"] == fruit and row["stage"] == phase and row["condition"] == condition]
                if values:
                    ax.scatter(j + x + np.linspace(-.055, .055, len(values)), values, marker=marker,
                               color=color, s=16, alpha=.68, edgecolors="none")
        ax.axhline(0., color="#747B80", lw=.8, zorder=0)
        if "Place" in phases:
            ax.axvspan(phases.index("Place") - .28, phases.index("Place") + .28, color="#EFECE2", zorder=-1)
        ax.set_title(fruit.capitalize(), loc="left")
        ax.set_xticks(range(len(phases)), phases, rotation=28, ha="right")
        ax.grid(axis="y", alpha=.18)
    handles = [Line2D([0], [0], color=color, marker=marker, linestyle="none", label=label)
               for color, marker, label in (("#26708B", "o", "Standard"), ("#B14E36", "^", "Carry pulse"))]
    fig.legend(handles=handles, loc="outside upper right", ncol=2, frameon=False)
    fig.suptitle("Paired change in peak force by phase", x=.09, ha="left")
    fig.supylabel("V1 − Repaired peak single-pad normal force (N)")
    save_figure(fig, output / "phase_peak_deltas")


def render_traces(pairs, traces, output):
    grouped = {}
    for row in traces:
        key = tuple(row[field] for field in PAIR_KEYS)
        grouped.setdefault((*key, row["strategy"]), []).append(row)
    placed = [row for row in pairs if row["both_succeeded"] and all(
        row[f"{strategy}_phase"] == "PLACE" and row[f"{strategy}_digit"] == "thumb" for strategy in STRATEGIES)]
    selected = [max((row for row in placed if row["fruit"] == fruit), key=lambda row: row["peak_delta_n"])
                for fruit in ("apple", "orange", "tomato", "mango") if any(row["fruit"] == fruit for row in placed)]
    if not selected:
        return
    fig, axes = plt.subplots(2, 2, figsize=(10.6, 6.5), layout="constrained", sharex=True)
    for ax, pair in zip(axes.flat, selected):
        key = tuple(pair[field] for field in PAIR_KEYS)
        for strategy in STRATEGIES:
            rows = grouped[(*key, strategy)]
            time_ms = np.asarray([r["t_from_peak_s"] for r in rows]) * 1000.
            ax.plot(time_ms, [r["raw_normal_n"] for r in rows], color=COLORS[strategy], lw=1.6)
            ax.plot(time_ms, [r["target_n"] for r in rows], color=COLORS[strategy], ls="--", lw=1.1)
            ax.scatter([0.], [pair[f"{strategy}_raw_normal_n"]], color=COLORS[strategy], s=20, zorder=3)
        ax.axvline(0., color="#747B80", lw=.8, zorder=0)
        ax.grid(axis="y", alpha=.18)
        ax.set_title(f"{pair['fruit'].capitalize()} · seed {pair['seed']} · Δ {pair['peak_delta_n']:+.3f} N",
                     loc="left", fontsize=10)
    handles = [Line2D([0], [0], color=COLORS[s], label=LABELS[s]) for s in STRATEGIES]
    handles.extend(Line2D([0], [0], color="#333333", ls=style, label=label)
                   for style, label in (("-", "Raw"), ("--", "Target")))
    fig.legend(handles=handles, loc="outside upper right", ncol=4, frameon=False)
    fig.suptitle("Thumb force around PLACE peaks", x=.09, ha="left")
    fig.supxlabel("Time relative to each trial's own peak (ms)")
    fig.supylabel("Thumb normal force (N)")
    save_figure(fig, output / "place_peak_traces")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--campaign", type=Path, action="append", help="Campaign folder; repeat to combine.")
    parser.add_argument("--output", type=Path, default=OUTPUTS / "wrench_v2_v1_diagnosis")
    parser.add_argument("--jobs", type=int, default=6)
    args = parser.parse_args()
    if args.jobs < 1:
        parser.error("--jobs must be positive")
    campaigns = args.campaign or CAMPAIGNS
    output = args.output.resolve()
    if any(output.is_relative_to(campaign.resolve()) for campaign in campaigns):
        parser.error("Use an output directory outside the input campaigns")
    tasks, counts = load_tasks(campaigns)
    if not tasks:
        parser.error("No paired V1 and Repaired trials found")
    print(f"Reading {len(tasks)} trials from {len(counts)} campaign indices", flush=True)
    with ProcessPoolExecutor(max_workers=args.jobs) as pool:
        trials = list(pool.map(trial_data, tasks))
    peaks = [peak for peak, _, _, _ in trials]
    phases = [row for _, per_phase, _, _ in trials for row in per_phase]
    traces = [row for _, _, trace, _ in trials for row in trace]
    stiffness = [row for _, _, _, diagnostics in trials for row in diagnostics]
    pairs = pair_rows(peaks)
    stages = stage_pairs(phases, pairs)
    output.mkdir(parents=True, exist_ok=True)
    for name, rows in (("trial_peaks", peaks), ("phase_digit_peaks", phases), ("peak_windows", traces),
                       ("paired_trial_peaks", pairs), ("paired_stage_peaks", stages), ("stiffness_attrition", stiffness)):
        write_csv(output / f"{name}.csv", rows)
    successful = [pair for pair in pairs if pair["both_succeeded"]]
    report = dict(campaigns=counts, trials=len(peaks), pairs=len(pairs), jointly_successful_pairs=len(successful),
                  failed_or_split_pairs=len(pairs) - len(successful),
                  positive_deltas_in_successful_pairs=sum(1 for p in successful if p["peak_delta_n"] > 0.),
                  phase_map={name: sorted(states) for name, states in PHASES.items()})
    (output / "diagnosis_index.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    if successful:
        render_phases(stages, output)
        render_traces(pairs, traces, output)
    print(f"Wrote {len(pairs)} paired trials to {output}", flush=True)


if __name__ == "__main__":
    main()
