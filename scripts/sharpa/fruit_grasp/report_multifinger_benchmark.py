"""Generate matched-trial figures and uncut replay from recorded physics."""

import argparse
import json
from pathlib import Path
import shutil
import subprocess
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from multifinger_benchmark import DIGITS, FRUITS, PROJECT, STRATEGIES, read_rows, signal
from grasp_roll_v2 import write_rows


LABELS = dict(zip(STRATEGIES, ("Baseline", "Original", "Repaired", "Ours-V1")))
COLORS = dict(zip(STRATEGIES, ("#64748b", "#bc512d", "#3e6ca9", "#147d6f")))
FINGERS = ("Thumb", "Index", "Middle", "Ring", "Little")
DIGIT_COLORS = ("#21638e", "#bf6531", "#23875f", "#84559d", "#9f375a")
CARRY = {"HOLD", "TRANSPORT"}
AIR = CARRY | {"LIFT", "SUPPORT_CHECK"}
PHASES = {"CONTACT", "FORCE_ADJUST", "SUPPORT_CHECK", "LIFT", "HOLD", "TRANSPORT", "PLACE", "RECOVERY",
          "PROBE", "WRAP", "GRASP_STABLE", "RELEASE"}


def save(fig, out, name):
    for suffix in ("png", "svg"):
        fig.savefig(out / f"{name}.{suffix}", dpi=240)
    plt.close(fig)


def traces(root, row, *, active_only=True):
    rows = read_rows(root / row["trace_folder"] / "five_finger_state.csv")
    return [r for r in rows if r["phase"] in PHASES] if active_only else rows


def yes(row, key):
    return row.get(key) == "True"


def mean(values):
    values = values[np.isfinite(values)]
    return float(values.mean()) if len(values) else None


def outcomes(groups, out):
    summary = []
    for (cond, fruit, strategy), group in sorted(groups.items()):
        row = dict(condition=cond, fruit=fruit, strategy=strategy, trials=len(group))
        row.update({key: sum(yes(t, key) for t in group) for key in
                    ("valid", "grasp_success", "lift_success", "transport_success", "success",
                     "drop_observed", "pulse_delivered")})
        keys = ("peak_normal_n", "peak_total_normal_n", "above_proxy_s", "above_proxy_integral_ns",
                "carry_force_mean_n", "carry_force_std_n", "carry_concentration", "max_relative_displacement_mm",
                "max_relative_rotation_deg", "tracking_mae_n", "solver_median_us", "solver_p95_us",
                "pulse_peak_delta_mm", "pulse_residual_delta_mm", "duration_s", "recoveries",
                "self_contact_episodes", "finger_contact_losses", "solves", "infeasible_solves")
        row.update({key: mean(signal(group, key)) for key in keys})
        row.update({f"peak_{d}_n": mean(signal(group, f"peak_{d}_n")) for d in DIGITS})
        summary.append(row)
    write_rows(out / "aggregate.csv", summary)
    conditions = sorted({k[0] for k in groups}, key=lambda c: c != "standard")
    active_strategies = [s for s in STRATEGIES if any(k[-1] == s for k in groups)]
    for metric, name, ylabel in (("grasp_success", "01_grasp_success", "Grasp success (%)"),
                                 ("peak_normal_n", "02_peak_force", "Peak single-pad force (N)"),
                                 ("success", "11_complete_success", "Full-cycle success (%)")):
        fig, axes = plt.subplots(1, len(conditions), figsize=(5.1*len(conditions), 3.45), squeeze=False,
                                 layout="constrained", sharey=True)
        for ax, cond in zip(axes[0], conditions):
            centers = np.arange(len(FRUITS))
            for k, strategy in enumerate(active_strategies):
                width = .18
                x = centers + width * (k - (len(active_strategies)-1)/2.)
                for i, fruit in enumerate(FRUITS):
                    rows = groups.get((cond, fruit, strategy))
                    if not rows:
                        continue
                    values = signal(rows, metric) if metric == "peak_normal_n" else np.array(
                        [100. * yes(r, metric) for r in rows])
                    value = mean(values)
                    if value is None:
                        continue
                    ax.bar(x[i], value, width * .92, color=COLORS[strategy], alpha=.82)
                    if metric != "peak_normal_n":
                        ax.annotate(f"{int(sum(values)/100)}/{len(values)}", (x[i], value),
                                    xytext=(0, 2 + 8 * (k % 2)), textcoords="offset points", ha="center", fontsize=7)
                    else:
                        jitter = np.linspace(-.045, .045, len(values))
                        ax.scatter(x[i]+jitter, values, color="#202c39", s=8, zorder=3, linewidths=0.)
            ax.set_xticks(centers, [f.title() for f in FRUITS])
            ax.set_title(cond.replace("_", " ").capitalize())
            if metric != "peak_normal_n":
                ax.set_ylim(0, 120)
        axes[0, 0].set_ylabel(ylabel)
        handles = [plt.Rectangle((0, 0), 1, 1, fc=COLORS[s]) for s in active_strategies]
        fig.legend(handles, [LABELS[s] for s in active_strategies], loc="outside upper center",
                   ncol=len(active_strategies), frameon=False)
        save(fig, out, name)


def paired_series(root, groups, out):
    seed = min(int(r["seed"]) for group in groups.values() for r in group)
    selected = {(c, f, s): row for (c, f, s), group in groups.items()
                for row in group if int(row["seed"]) == seed}
    mango = selected.get(("standard", "mango", "ours_v1"))
    if mango:
        rows = traces(root, mango)
        time = signal(rows, "time_s")
        fig, ax = plt.subplots(figsize=(6.6, 3.1), layout="constrained")
        for digit, color, label in zip(DIGITS, DIGIT_COLORS, FINGERS):
            ax.plot(time, signal(rows, f"{digit}_normal_n"), color=color, label=label)
        ax.set(xlabel="Simulation time (s)", ylabel="Fruit-pad normal force (N)",
               title=f"Scanned mango · Ours-V1 · seed {seed}")
        ax.legend(ncol=5, fontsize=8)
        save(fig, out, "03_mango_five_finger_normal")
        fig, axes = plt.subplots(5, 1, figsize=(6.6, 6.2), sharex=True, sharey=True, layout="constrained")
        allocated = time[np.isfinite(signal(rows, "solver_us"))]
        for ax, digit, color, label in zip(axes, DIGITS, DIGIT_COLORS, FINGERS):
            if len(allocated):
                ax.axvspan(allocated[0], allocated[-1], color="#e2ebe8", alpha=.8, label="V1 allocation")
            ax.plot(time, signal(rows, f"{digit}_normal_n"), color=color, label="Measured")
            ax.plot(time, signal(rows, f"{digit}_target_n"), color="#222333", ls="--", lw=1., label="Controller target")
            ax.set_ylabel(label)
        axes[0].legend(ncol=3, fontsize=8)
        axes[-1].set_xlabel("Simulation time (s)")
        fig.supylabel("Normal force (N)")
        fig.suptitle(f"Scanned mango · seed {seed}")
        save(fig, out, "04_mango_tracking")

    box = [groups.get(("standard", "mango", name), []) for name in STRATEGIES]
    if any(box):
        fig, ax = plt.subplots(figsize=(6.3, 3.4), layout="constrained")
        for k, (name, trials) in enumerate(zip(STRATEGIES, box)):
            if not trials:
                continue
            xs = np.arange(5) + (k - 1.5) * .18
            vals = [signal(trials, f"peak_{d}_n") for d in DIGITS]
            means = np.array([np.nan if mean(v) is None else mean(v) for v in vals])
            ax.bar(xs, means, .16, color=COLORS[name], alpha=.8, label=LABELS[name])
            for x, v in zip(xs, vals):
                ax.scatter(x + np.linspace(-.04, .04, len(v)), v, s=8, c="#202c39", zorder=3)
        ax.set_xticks(np.arange(5), FINGERS)
        ax.set(ylabel="Per-trial peak normal force (N)", title="Scanned mango · standard trials")
        ax.legend(ncol=2)
        save(fig, out, "05_mango_force_distribution")

    tomato = [(s, selected.get(("standard", "tomato", s))) for s in ("original", "repaired", "ours_v1")]
    if any(t for _, t in tomato):
        fig, (ax, safety) = plt.subplots(2, 1, figsize=(6.6, 4.4), sharex=True, layout="constrained")
        for name, row in tomato:
            if not row:
                continue
            data = traces(root, row)
            t = signal(data, "time_s")
            label = LABELS[name] + (" · complete" if yes(row, "success") else " · interrupted")
            ax.plot(t-t[0], signal(data, "normal_total_n"), color=COLORS[name], label=label)
            safety.plot(t-t[0], signal(data, "self_contact_normal_n"), color=COLORS[name])
        ax.set(ylabel="Total normal (N)", title=f"Tomato · seed {seed}")
        ax.legend(fontsize=8)
        safety.set(xlabel="Time since contact phase entry (s)", ylabel="Hand self-contact (N)")
        save(fig, out, "06_tomato_repair")

    ours = selected.get(("carry_pulse", "mango", "ours_v1")) or mango
    if ours:
        data = traces(root, ours)
        t = signal(data, "time_s")
        fig, axes = plt.subplots(2, 1, figsize=(6.6, 4.3), sharex=True, layout="constrained")
        for d, color, label in zip(DIGITS, DIGIT_COLORS, FINGERS):
            axes[0].plot(t, signal(data, f"{d}_slip_risk"), color=color, label=label)
        axes[0].set(ylabel="Slip risk (0–1)", ylim=(-.02, 1.03))
        axes[0].legend(ncol=5, fontsize=7)
        axes[1].plot(t, signal(data, "normal_total_n"), color=COLORS["ours_v1"], label="Measured")
        axes[1].plot(t, signal(data, "target_total_n"), color="#2a3340", ls="--", label="Target")
        axes[1].set(xlabel="Simulation time (s)", ylabel="Total normal (N)")
        axes[1].legend(ncol=2)
        fig.suptitle(f"Scanned mango · {ours['condition'].replace('_', ' ')} · seed {seed}")
        save(fig, out, "07_slip_and_force")

        fig, ax = plt.subplots(figsize=(6.6, 2.75), layout="constrained")
        timing = signal(data, "solver_us")
        if np.isfinite(timing).any():
            ax.plot(t, timing, lw=.75, color=COLORS["ours_v1"])
            ax.axhline(np.nanpercentile(timing, 95), ls="--", lw=.9, c="#44535e", label="95th percentile")
            ax.legend()
            ax.set(xlabel="Simulation time (s)", ylabel="Allocation call (µs)", title=f"Scanned mango · seed {seed}")
            save(fig, out, "09_solver_time")
        else:
            plt.close(fig)

    fig, axes = plt.subplots(2, 2, figsize=(8., 5.1), sharex=True, layout="constrained")
    for ax, fruit in zip(axes.flat, FRUITS):
        for name in STRATEGIES:
            sample = selected.get(("standard", fruit, name))
            if not sample:
                continue
            series = [r for r in traces(root, sample) if r["phase"] in AIR]
            if series:
                t = signal(series, "time_s")
                ax.plot(t-t[0], signal(series, "relative_displacement_mm"), color=COLORS[name], label=LABELS[name])
        ax.set_title(fruit.title())
    fig.supxlabel("Time since first lift motion (s)")
    fig.supylabel("Fruit displacement relative to wrist (mm)")
    handles, labels = axes.flat[0].get_legend_handles_labels()
    if handles:
        fig.legend(handles, labels, loc="outside upper center", ncol=len(labels))
    save(fig, out, "08_wrist_relative_displacement")

    fig, axes = plt.subplots(2, 2, figsize=(8., 5.25), sharex=True, layout="constrained")
    count = 0
    for ax, fruit in zip(axes.flat, FRUITS):
        elapsed_duration = []
        for name in STRATEGIES:
            sample = selected.get(("carry_pulse", fruit, name))
            if not sample or not yes(sample, "pulse_delivered"):
                continue
            data = traces(root, sample)
            t = signal(data, "time_s") - float(sample["pulse_start_s"])
            position = np.array([signal(data, f"fruit_wrist_m_{axis}") for axis in "xyz"]).T
            span = (t >= -.25) & (t <= .85)
            before = position[(t <= 0.) & np.isfinite(position).all(axis=1)]
            if not len(before):
                continue
            delta = 1000. * np.linalg.norm(position - before[-1], axis=1)
            ax.plot(t[span], delta[span], color=COLORS[name], label=LABELS[name])
            elapsed_duration.append(float(sample["pulse_end_s"])-float(sample["pulse_start_s"]))
            count += 1
        if elapsed_duration:
            ax.axvspan(0., min(elapsed_duration), color="#d0dae1", alpha=.72, zorder=0)
        ax.axhline(0., color="#667787", lw=.7, ls=":")
        ax.set_title(fruit.title())
    if count:
        fig.supxlabel("Time relative to force pulse (s)")
        fig.supylabel("Change in wrist-relative displacement (mm)")
        handles, labels = axes.flat[0].get_legend_handles_labels()
        if handles:
            fig.legend(handles, labels, loc="outside upper center", ncol=len(labels))
        save(fig, out, "10_carry_pulse_recovery")
    else:
        plt.close(fig)


def videos(root, out, rows, ffmpeg):
    sys.path.insert(0, str(PROJECT / "scripts/sharpa/mango"))
    from continuous_replay import ContinuousReplay, write_video
    from report_tactile_benchmark import render_video

    for fruit in ("mango", "tomato"):
        candidates = sorted((r for r in rows if r["condition"] == "standard" and r["fruit"] == fruit
                             and r["strategy"] == "ours_v1"), key=lambda r: int(r["seed"]))
        if not candidates:
            continue
        row = candidates[0]
        seed = int(row["seed"])
        folder = root / row["trace_folder"]
        output = out / f"{fruit}_ours_v1_seed_{seed}.mp4"
        if fruit == "mango":
            replay = ContinuousReplay(folder.parent)
            movie, manifest = write_video(replay, ffmpeg, 15)
            shutil.copy2(movie, output)
            shutil.copy2(manifest, output.with_suffix(".frames.csv"))
        else:
            render_video(folder, output, ffmpeg, "adaptive", seed, label="Tomato · Ours-V1")
        subprocess.run([ffmpeg, "-nostdin", "-v", "error", "-xerror", "-i", str(output),
                        "-an", "-f", "null", "-"], check=True)
        print(output, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--additional-run", type=Path, action="append", default=[],
                        help="Append an independent seed batch with the same protocol")
    parser.add_argument("--ffmpeg", default=shutil.which("ffmpeg"))
    parser.add_argument("--videos", action="store_true")
    parser.add_argument("--videos-only", action="store_true")
    args = parser.parse_args()
    if (args.videos or args.videos_only) and not args.ffmpeg:
        parser.error("Provide a libx264-enabled FFmpeg executable")
    root = args.run.resolve()
    rows = []
    identity = set()
    expected_protocol = None
    for source in (root, *args.additional_run):
        source = source.resolve()
        batch = read_rows(source / "summary.csv")
        if not batch:
            parser.error(f"Benchmark summary is missing or empty in {source}")
        config = json.loads((source / "experiment_config.json").read_text())
        protocol = tuple(config[key] for key in ("suite", "protocol", "v2_options", "code_sha256"))
        if expected_protocol is not None and protocol != expected_protocol:
            parser.error(f"Incompatible benchmark protocol or code hashes in {source}")
        expected_protocol = protocol
        for row in batch:
            key = tuple(row[field] for field in ("condition", "fruit", "strategy", "seed"))
            if key in identity:
                parser.error(f"Duplicate paired trial {key}")
            identity.add(key)
            rows.append({**row, "trace_folder": str(source / row["trace_folder"])})
    out = (args.output or root / "report").resolve()
    out.mkdir(parents=True, exist_ok=False)
    if not args.videos_only:
        plt.rcParams.update({"font.family": "DejaVu Sans", "svg.fonttype": "none", "font.size": 9,
                             "axes.grid": True, "axes.axisbelow": True, "grid.alpha": .23,
                             "axes.spines.top": False, "axes.spines.right": False, "legend.frameon": False})
        groups = {}
        for row in rows:
            key = (row["condition"], row["fruit"], row["strategy"])
            groups.setdefault(key, []).append(row)
        outcomes(groups, out)
        paired_series(root, groups, out)
    if args.videos or args.videos_only:
        videos(root, out, rows, args.ffmpeg)


if __name__ == "__main__":
    main()
