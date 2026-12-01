"""Produce paired statistics and plots for the independent reserve competition."""

import argparse
from collections import defaultdict
from pathlib import Path

import numpy as np

from report_trwo_v3 import (
    finite_stat, pulse_limits, pulse_metrics, raw_path, stats, trace_timing,
)
from report_wrench_v2 import (
    DIGITS, MATCH_FIELDS, PHASE_METRICS, grouping, load_trials, number, paired_summary,
    phase_peaks, plt, read_csv, save, select, series, success, write_csv,
)

REPAIRED, V2, FIXED, ADAPTIVE = STRATEGIES = ("repaired", "ours_v2", "v3_no_reserve", "ours_v3")
LABELS = ("Repaired", "V2", "V3 fixed reserve", "V3 adaptive reserve")
COLORS = ("#61666d", "#4173ac", "#ae632f", "#0c7967")
LABEL = dict(zip(STRATEGIES, LABELS))
INK = dict(zip(STRATEGIES, COLORS))
CONDITIONS = {
    "standard": "Standard", "pulse_050": "0.50 N −Y\n180 ms", "pulse_070": "0.70 N −Y\n180 ms",
    "pulse_diagonal_050": "0.50 N +X/−Y\n180 ms", "pulse_050_long": "0.50 N −Y\n300 ms",
}
ID = ("condition", "fruit", "seed")
TRIAL_ID = (*ID, "strategy")
METRICS = {
    "success": "Full-task success",
    "peak_normal_n": "Full-cycle pad peak (N)",
    "pulse_peak_normal_n": "Pulse pad peak (N)",
    "carry_force_mean_n": "Mean carry normal force (N)",
    "max_relative_displacement_mm": "Maximum carry displacement (mm)",
    "max_relative_rotation_deg": "Maximum carry rotation (°)",
    "pulse_max_relative_displacement_mm": "Pulse-relative shift (mm)",
    "pulse_max_relative_rotation_deg": "Pulse-relative rotation (°)",
    "target_reserve_ns": "Commanded reserve impulse (N·s)",
    "pulse_target_reserve_ns": "Pulse commanded reserve impulse (N·s)",
    "pulse_upward_excess_ns": "Pulse upward support above baseline (N·s)",
    "reflex_trigger_delay_s": "Reflex trigger delay (s)",
    "reference_recovery_s": "Return to low-force reference (s)",
    "recovery_time_s": "Wrist displacement recovery (s)",
    "pulse_min_support_n": "Minimum pulse/post-pulse pad support (N)",
}
MOTION_KEYS = ("pulse_max_relative_displacement_mm", "pulse_max_relative_rotation_deg")
PAIR_CHECK = (*ID, "match", "fields", "mismatches")
PULSE_KEYS = ("pulse_delivered", "pulse_start_s", "pulse_end_s", "delivered_pulse_duration_s",
              "reference_recovery_censored", "recovery_censored")
TIMING_STATS = ("n", "median", "p95", "p99", "maximum", "median_hz")


def held_integral(time, load, start, stop):
    """Integrate samples held to the next observed timestamp inside the window."""
    widths = np.maximum(0., np.minimum(time[1:], stop) - np.maximum(time[:-1], start))
    known = np.isfinite(load[:-1]) & (widths > 0.)
    return float(widths[known] @ load[:-1][known]) if known.any() else None


def reserve_metrics(trial, tactile, reflex):
    limits = pulse_limits(trial)
    time = series(reflex, "time_s")
    delta = np.maximum(0., np.array([series(reflex, f"{digit}_delta_n") for digit in DIGITS])).sum(axis=0)
    no_reflex = trial["strategy"] in (REPAIRED, V2)
    total = held_integral(time, delta, time[0], time[-1]) if len(time) > 1 else (0. if no_reflex else None)
    result = dict(target_reserve_ns=total)
    if limits is None:
        return result
    onset, offset = limits
    sense_time = series(tactile, "time_s")
    measured = series(tactile, "net_force_n_z")
    valid = series(tactile, "valid") == 1.
    preceding = (sense_time < onset - 1e-9) & (sense_time >= onset - .10 - 1e-9) & valid
    baseline_n = finite_stat(measured[preceding], np.median)
    upward_impulse = None
    if baseline_n is not None:
        upward_excess = np.where(valid, np.maximum(measured - baseline_n, 0.), np.nan)
        upward_impulse = held_integral(sense_time, upward_excess, onset, offset)
    reserve_impulse = held_integral(time, delta, onset, offset) if len(time) > 1 else (0. if no_reflex else None)
    return dict(**result, pulse_target_reserve_ns=reserve_impulse, pulse_upward_excess_ns=upward_impulse,
                delivered_pulse_duration_s=offset-onset)


def compare(trials):
    audits, cases = [], []
    for key, rows in sorted(grouping(trials, ID).items()):
        methods = {r["strategy"]: r for r in rows}
        missing = set(STRATEGIES) - methods.keys()
        bad = [k for k in MATCH_FIELDS if any(r.get(k) in ("", None) for r in rows)
               or len({r[k] for r in rows}) != 1]
        matched = not missing and not bad and len(rows) == len(STRATEGIES)
        identity = dict(zip(ID, key))
        audits.append(dict(**identity, match=matched, fields=" ".join(MATCH_FIELDS),
                           mismatches=" ".join(sorted(missing) + bad)))
        if matched:
            cases.append((identity, methods))
    return audits, cases


def paired_deltas(cases):
    for identity, lookup in cases:
        for baseline in STRATEGIES[:-1]:
            left, right = lookup[baseline], lookup[ADAPTIVE]
            pair = dict(**identity, mango_case="", reference=baseline, strategy=ADAPTIVE,
                        both_completed=success(left) and success(right), phase="")
            for metric in METRICS:
                x, y = map(number, (left.get(metric), right.get(metric)))
                if x is not None and y is not None:
                    yield dict(**pair, metric=metric, reference_value=x, value=y, delta=y-x)


def cohort_table(trials, cases):
    matched_id = {tuple(identity[k] for k in ID) for identity, _ in cases}
    cohorts = grouping(trials, ("fruit", "condition", "strategy"))
    for (fruit, condition, strategy), rows in sorted(cohorts.items()):
        paired = [r for r in rows if tuple(r[k] for k in ID) in matched_id]
        subset = [r for r in paired if success(r)]
        out = dict(fruit=fruit, condition=condition, strategy=strategy, trials=len(rows), matched=len(paired),
                   valid=sum(number(r["valid"]) == 1. for r in rows), success=len(subset),
                   delivered=sum(pulse_limits(r) is not None for r in paired))
        for metric in tuple(METRICS)[1:]:
            for name, candidates in (("all", paired), ("completed", subset)):
                values = [value for r in candidates if (value := number(r.get(metric))) is not None]
                out[f"{metric}_{name}_n"] = len(values)
                out[f"{metric}_{name}_median"] = float(np.median(values)) if values else None
        yield out


def draw_outcomes(cases, out):
    fig, axes = plt.subplots(2, 2, figsize=(10.8, 6.0), sharex=True, sharey="row", layout="constrained")
    for j, fruit in enumerate(("apple", "tomato")):
        for i, condition in enumerate(CONDITIONS):
            cohort = [methods for case, methods in cases if case["fruit"] == fruit and case["condition"] == condition]
            if not cohort:
                continue
            for slot, strategy in enumerate(STRATEGIES):
                x = i + .17 * (slot - 1.5)
                rows = [lookup[strategy] for lookup in cohort]
                passed = sum(success(r) for r in rows)
                ratio = passed / len(rows)
                ax = axes[0, j]
                ax.bar(x, ratio, width=.145, color=INK[strategy],
                       label=LABEL[strategy] if i == j == 0 else None)
                ax.annotate(f"{passed}/{len(rows)}", (x, ratio), xytext=(0, 3),
                            textcoords="offset points", ha="center", fontsize=7.5)
                for jitter, row in zip(np.linspace(-.032, .032, len(rows)), rows):
                    force = number(row.get("peak_normal_n"))
                    if force is not None:
                        axes[1, j].scatter(x+jitter, force, s=16, edgecolors=INK[strategy],
                                           facecolors=INK[strategy] if success(row) else "none", linewidths=.9)
        axes[0, j].set_title(fruit.title())
        axes[0, j].set_ylim(0., 1.20)
        axes[1, j].set_xticks(range(len(CONDITIONS)), CONDITIONS.values())
    axes[0, 0].set_ylabel("Completion fraction")
    axes[1, 0].set_ylabel("Full-cycle pad peak (N)")
    handles, labels = axes[0, 0].get_legend_handles_labels()
    if handles:
        fig.legend(handles, labels, loc="outside upper center", ncols=4)
    save(fig, out, "reserve_outcomes")


def draw_matched(deltas, out):
    metrics = ("peak_normal_n", "carry_force_mean_n", *MOTION_KEYS,
               "target_reserve_ns", "reference_recovery_s")
    matches = [r for r in deltas if r["reference"] == FIXED and r["both_completed"]]
    fig, axes = plt.subplots(3, 2, figsize=(11.2, 7.5), sharex=True, layout="constrained")
    for ax, metric in zip(axes.flat, metrics):
        for i, condition in enumerate(CONDITIONS):
            for j, (fruit, color, mark) in enumerate((
                ("apple", "#325d99", "o"), ("tomato", "#a05164", "s"),
            )):
                sample = [r["delta"] for r in matches if (r["fruit"], r["condition"], r["metric"]) ==
                          (fruit, condition, metric)]
                point = i + .17 * (j - .5)
                ax.scatter(point + np.linspace(-.047, .047, len(sample)), sample, c=color, marker=mark, s=15,
                           alpha=.7, label=fruit.title() if i == 0 and metric == metrics[0] else None)
                if sample:
                    ax.plot([point-.065, point+.065], [np.median(sample)]*2, color=color, lw=1.8)
        ax.axhline(0., c="#646a73", lw=.75)
        ax.set_ylabel(METRICS[metric])
    for ax in axes[-1]:
        ax.set_xticks(range(len(CONDITIONS)), CONDITIONS.values())
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside upper center", ncols=2,
               title="Adaptive minus fixed among jointly completed pairs")
    save(fig, out, "adaptive_minus_fixed")


def draw_strong_failure(cases, out):
    candidates = {}
    for identity, trials in cases:
        if identity["condition"] == "pulse_070" and all(not success(trials[key]) and pulse_limits(trials[key])
                                                       for key in (FIXED, ADAPTIVE)):
            candidates.setdefault(identity["fruit"], (identity, trials))
    if not candidates:
        return
    metrics = (("effective_pads", "Effective pads"), ("reflex_peak_delta_n", "Peak reserve (N)"),
               ("support_up_n", "Effective upward support (N)"))
    fig, axes = plt.subplots(3, len(candidates), figsize=(4.9 * len(candidates), 5.6), sharex=True, sharey="row",
                             squeeze=False, layout="constrained")
    for column, (fruit, (identity, trials)) in enumerate(candidates.items()):
        axes[0, column].set_title(f"{fruit.title()} · seed {identity['seed']}")
        end = min(pulse_limits(trials[m])[1] - pulse_limits(trials[m])[0] for m in (FIXED, ADAPTIVE))
        for ax in axes[:, column]:
            ax.axvspan(0., 1000. * end, color="#bc8e50", alpha=.13, lw=0)
            ax.set_xlim(-18., 140.)
        for strategy, line in ((FIXED, "--"), (ADAPTIVE, "-")):
            trial = trials[strategy]
            frame = read_csv(trial["trace_folder"] / "reflex_state.csv")
            time = 1000. * (series(frame, "time_s") - pulse_limits(trial)[0])
            for row, (key, label) in enumerate(metrics):
                ax = axes[row, column]
                ax.plot(time, series(frame, key), color=INK[strategy], ls=line, lw=1.15,
                        label=LABEL[strategy] if row == column == 0 else None)
                if column == 0:
                    ax.set_ylabel(label)
            axes[-1, column].set_xlabel("Time from pulse onset (ms)")
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside upper center", ncols=2,
               title="0.70 N −Y · shading shows actual delivery")
    save(fig, out, "strong_pulse_support_loss")


def build_report(run, out):
    trials, _ = load_trials([run])
    stamp = read_csv(run / "scheduled_trials.csv")
    expected = {tuple(int(r[k]) if k == "seed" else r[k] for k in TRIAL_ID) for r in stamp}
    actual = {tuple(r[k] for k in TRIAL_ID) for r in trials}
    if not expected or actual != expected:
        raise ValueError("The formal summary does not cover all scheduled trial identities")

    out.mkdir(parents=True, exist_ok=True)
    phases, failures, per_trial_timing = [], [], []
    pooled_timing = defaultdict(list)
    plt.rcParams.update({"font.family": "serif", "font.serif": ["Times New Roman", "Liberation Serif"],
                         "svg.fonttype": "none", "font.size": 10, "axes.grid": True, "axes.axisbelow": True,
                         "grid.alpha": .22, "axes.spines.top": False, "axes.spines.right": False,
                         "legend.frameon": False})
    for trial in trials:
        identity = select(trial, TRIAL_ID)
        folder = trial["trace_folder"]
        tactile = read_csv(folder / "five_finger_state.csv")
        reflex = read_csv(folder / "reflex_state.csv")
        wrench = read_csv(folder / "wrench_state.csv")
        if pulse_limits(trial):
            trial.update(pulse_metrics(trial, read_csv(raw_path(trial)), tactile, reflex))
        trial.update(reserve_metrics(trial, tactile, reflex))
        phases.extend(dict(**identity, phase=phase, **values) for phase, values in phase_peaks(trial).items())
        for key, values in trace_timing(trial, tactile, reflex, wrench).items():
            per_trial_timing.append(dict(**identity, metric=key, **stats(values, key)))
            if len(values):
                pooled_timing[(trial["strategy"], key)].append(values)
        if not success(trial) or number(trial.get("valid")) == 0.:
            failures.append(dict(**identity, **select(trial, ("valid", "failure_phase", "failure_reason"))))
    audit, cases = compare(trials)
    if len(cases) * len(STRATEGIES) != len(trials):
        raise ValueError("Formal summaries have unmatched scene or target identities")
    deltas = list(paired_deltas(cases))
    cohorts = list(cohort_table(trials, cases))
    write_csv(out / "trial_metrics.csv", (*TRIAL_ID, "valid", *PULSE_KEYS, *METRICS),
              (select(r, ("valid", *TRIAL_ID, *PULSE_KEYS, *METRICS)) for r in trials))
    write_csv(out / "cohort_summary.csv", list(cohorts[0]), cohorts)
    write_csv(out / "pair_audit.csv", PAIR_CHECK, audit)
    write_csv(out / "failures.csv", (*TRIAL_ID, "valid", "failure_phase", "failure_reason"), failures)
    write_csv(out / "raw_phase_peaks.csv", (*TRIAL_ID, "phase", "samples", *PHASE_METRICS), phases)
    write_csv(out / "paired_deltas.csv", list(deltas[0]), deltas)
    summaries = list(paired_summary(deltas))
    write_csv(out / "paired_summary.csv", list(summaries[0]), summaries)
    write_csv(out / "timing_by_trial.csv", (*TRIAL_ID, "metric", *TIMING_STATS), per_trial_timing)
    write_csv(out / "timing_pooled.csv", ("strategy", "metric", *TIMING_STATS),
              (dict(strategy=strategy, metric=key, **stats(np.concatenate(series_by_case), key))
               for (strategy, key), series_by_case in sorted(pooled_timing.items())))
    if {r["fruit"] for r in trials} == {"apple", "tomato"}:
        draw_outcomes(cases, out)
        draw_matched(deltas, out)
        draw_strong_failure(cases, out)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    build_report(args.run.resolve(), args.output.resolve())


if __name__ == "__main__":
    main()
