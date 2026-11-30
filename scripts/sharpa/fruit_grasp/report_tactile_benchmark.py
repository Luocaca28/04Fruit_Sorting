"""Summarize recorded tactile trials and optionally render a paired MP4 replay."""

import argparse
from collections import defaultdict
from pathlib import Path
import shutil
import subprocess

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from grasp_roll_v2 import DIGITS, Replay, columns, mujoco, read_rows, write_rows
from render_utils import orbit_camera


MODES = ("baseline", "adaptive")
LABELS = {"baseline": "Baseline", "adaptive": "Ours"}
COLORS = {"baseline": "#345c91", "adaptive": "#c0532d"}
STATES = ("APPROACH", "CONTACT", "FORCE_ADJUST", "LIFT", "HOLD", "TRANSPORT", "PLACE",
          "RELEASE", "RETREAT", "RECOVERY", "SUCCESS", "FAILED")


def is_true(row, key):
    return row[key] == "True"


def aggregate_metrics(groups):
    fields = ("peak_pad_n", "peak_total_n", "carry_mean_n", "carry_std_n", "above_limit_s",
              "max_relative_displacement_mm", "contact_loss_count", "recoveries", "grasp_time_s", "duration_s")
    for (fruit, mode), attempts in groups.items():
        valid = [row for row in attempts if is_true(row, "valid")]
        size = len(valid)
        counts = {key: sum(is_true(row, key) for row in valid)
                  for key in ("grasp_success", "transport_success", "success", "dropped")}
        result = dict(fruit=fruit, mode=mode, attempted=len(attempts), valid=size,
                      invalid=len(attempts)-size, **counts, failures=size-counts["success"])
        for key in counts:
            result[f"{key}_rate"] = counts[key] / size if size else None
        for key in fields:
            samples = [float(row[key]) for row in valid if row[key]]
            result[f"mean_{key}"] = float(np.mean(samples)) if samples else None
            result[f"max_{key}"] = max(samples, default=None)
        yield result


def representative(groups, fruit):
    by_seed = defaultdict(dict)
    for mode in MODES:
        for row in groups.get((fruit, mode), ()):
            if is_true(row, "valid"):
                by_seed[int(row["seed"])][mode] = row
    if not by_seed:
        raise ValueError("No valid physics trials to plot")
    seed, runs = max(sorted(by_seed.items()), key=lambda item: (
        len(item[1]), sum(is_true(row, "success") for row in item[1].values())))
    return seed, runs


def traces(root, runs):
    for mode, trial in runs.items():
        path = root / mode / f"seed_{trial['seed']}"
        yield mode, path, read_rows(path / "grasp_trajectory.csv")


def finish_plot(fig, ax, path, title, y_label, x_label="Simulation time (s)"):
    ax.set(title=title, xlabel=x_label, ylabel=y_label)
    ax.grid(axis="y", alpha=.25)
    if ax.get_legend_handles_labels()[0]:
        ax.legend(loc="best")
    fig.savefig(path, dpi=165, bbox_inches="tight")
    plt.close(fig)


def plot_time_series(root, plot_dir, fruit, seed, runs):
    caption = f"{fruit.title()} · paired seed {seed} · Panda–Sharpa"
    samples = list(traces(root, runs))
    fig, axes = plt.subplots(len(runs), 1, sharex=True, squeeze=False, figsize=(9, 3.3*len(runs)),
                             layout="constrained")
    for (mode, _, rows), ax in zip(samples, axes.flat, strict=True):
        fields = ("time_s", "touch_left_raw_n", "touch_left_filtered_n",
                  "touch_right_raw_n", "touch_right_filtered_n")
        t, raw_left, left, raw_right, right = columns(rows, fields).T
        for side, raw, filtered, color in (("Left digit group", raw_left, left, "#1b7c75"),
                                          ("Right thumb", raw_right, right, "#a24d7f")):
            ax.plot(t, raw, color=color, alpha=.32, lw=.8, label=f"{side} raw")
            ax.plot(t, filtered, color=color, lw=1.3, label=f"{side} EMA")
        ax.set(title=LABELS[mode], ylabel="Site-normal load (N)")
        ax.grid(alpha=.2)
        ax.legend(ncols=2)
    axes[-1, 0].set_xlabel("Simulation time (s)")
    fig.suptitle(f"Opposing tactile loads · {caption}")
    fig.savefig(plot_dir / "01_left_right_force.png", dpi=165)
    plt.close(fig)

    channels = (
        ("02_total_force.png", "Summed tactile load", "Raw site-normal load (N)", "touch_total_raw_n"),
        ("05_wrist_relative_displacement.png", "Fruit displacement relative to wrist at lift", "Displacement (mm)",
         "relative_slip_mm"),
    )
    for filename, title, units, key in channels:
        fig, ax = plt.subplots(figsize=(9, 4))
        for mode, _, rows in samples:
            if key == "relative_slip_mm":
                rows = [r for r in rows if r["phase"] in {"LIFT", "HOLD", "TRANSPORT", "PLACE"} and r[key]]
            if rows:
                t, values = columns(rows, ["time_s", key]).T
                ax.plot(t, values, label=LABELS[mode], color=COLORS[mode])
        finish_plot(fig, ax, plot_dir / filename, f"{title} · {caption}", units)

    if "adaptive" in runs:
        rows = next(rows for mode, _, rows in samples if mode == "adaptive")
        rows = [row for row in rows if row["target_total_n"]]
        if rows:
            fig, ax = plt.subplots(figsize=(9, 4))
            t, target, actual = columns(rows, ["time_s", "target_total_n", "touch_total_filtered_n"]).T
            ax.plot(t, target, "--", color="#555555", label="Sum of pad targets")
            ax.plot(t, actual, color=COLORS["adaptive"], label="Summed EMA")
            finish_plot(fig, ax, plot_dir / "03_adaptive_target.png", f"Ours force tracking · {caption}", "Load (N)")

    fig, ax = plt.subplots(figsize=(9, 4))
    for mode, _, rows in samples:
        hand = [field for field in rows[0] if field.startswith("ctrl_wave_left_")]
        t = columns(rows, ["time_s"])[:, 0]
        posture = columns(rows, hand)
        ax.plot(t, np.linalg.norm(posture - posture[0], axis=1), color=COLORS[mode], label=LABELS[mode])
    finish_plot(fig, ax, plot_dir / "04_hand_command.png", f"Applied 22-joint command · {caption}",
                "Change from initial target, L2 (rad)")

    fig, ax = plt.subplots(figsize=(10, 5))
    for mode, path, _ in samples:
        events = [row for row in read_rows(path / "grasp_events.csv")
                  if row["event"] == "enter" and row["state"] in STATES]
        ts = [float(e["time_s"]) for e in events]
        states = [STATES.index(e["state"]) for e in events]
        ax.step(ts, states, where="post", color=COLORS[mode], label=LABELS[mode])
        ax.scatter(ts, states, color=COLORS[mode], s=12)
    ax.set_yticks(range(len(STATES)), STATES)
    finish_plot(fig, ax, plot_dir / "06_state_sequence.png", f"State transitions · {caption}", "State")


def plot_statistics(plot_dir, fruit, groups, totals):
    present = [mode for mode in MODES if (fruit, mode) in groups]
    fig, ax = plt.subplots(figsize=(7, 4))
    for i, mode in enumerate(present):
        peaks = [float(r["peak_pad_n"]) for r in groups[fruit, mode] if is_true(r, "valid") and r["peak_pad_n"]]
        if peaks:
            offsets = np.linspace(-.12, .12, len(peaks))
            ax.scatter(i + offsets, peaks, s=26, alpha=.75, color=COLORS[mode])
            ax.plot([i-.19, i+.19], [np.median(peaks)]*2, color="#242424", lw=1.5)
    ax.set_xticks(range(len(present)), [LABELS[m] for m in present])
    finish_plot(fig, ax, plot_dir / "07_peak_force.png", f"{fruit.title()} · per-trial peak fingertip force",
                "Maximum raw site-normal load (N)", "Policy")

    fig, ax = plt.subplots(figsize=(8, 4))
    titles = ("Grasp", "Transport", "Full cycle")
    keys = ("grasp_success", "transport_success", "success")
    for i, mode in enumerate(present):
        row = totals[fruit, mode]
        rates = [row[f"{key}_rate"] or 0. for key in keys]
        bars = ax.bar(np.arange(len(keys)) + .32*(i-(len(present)-1)/2), rates, width=.29,
                      color=COLORS[mode], label=LABELS[mode])
        ax.bar_label(bars, labels=[f"{row[key]}/{row['valid']}" for key in keys], padding=3)
    ax.set_xticks(range(len(keys)), titles)
    ax.set_ylim(0., 1.13)
    finish_plot(fig, ax, plot_dir / "08_success_rates.png", f"{fruit.title()} · paired trial outcomes",
                "Fraction of valid trials", "Milestone")


def render_video(folder, output, ffmpeg, mode, seed, *, label=None):
    replay = Replay(folder)
    model, data = replay.model, replay.data
    width, height, fps = 960, 540, 15
    model.vis.global_.offwidth, model.vis.global_.offheight = width, height
    model.vis.quality.shadowsize = 1024
    camera = orbit_camera(model, [.59, .10, .73], [1., .25, .38], .90)
    options = mujoco.MjvOption()
    options.geomgroup[3:] = 0
    options.sitegroup[:] = 0
    pending = output.with_name(output.stem + ".tmp.mp4")
    command = [str(ffmpeg), "-v", "error", "-n", "-f", "rawvideo", "-pix_fmt", "rgb24",
               "-video_size", f"{width}x{height}", "-framerate", str(fps), "-i", "-",
               "-an", "-c:v", "libx264", "-threads", "2", "-preset", "fast", "-crf", "20",
               "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(pending)]
    manifest = []
    font = ImageFont.load_default(size=18)
    try:
        with mujoco.Renderer(model, height=height, width=width) as renderer:
            with subprocess.Popen(command, stdin=subprocess.PIPE) as encoder:
                # Include the terminal state in the final frame and hold it for half a second.
                times = np.minimum(np.arange(np.ceil((replay.times[-1] + .5)*fps))/fps, replay.times[-1])
                for frame, when in enumerate(times):
                    index, state = replay.seek(when)
                    row = replay.rows[index]
                    renderer.update_scene(data, camera=camera, scene_option=options)
                    image = Image.fromarray(renderer.render())
                    draw = ImageDraw.Draw(image)
                    draw.rectangle((0, 0, width, 37), fill="#182632")
                    load = sum(float(row[f"touch_{digit}_n"]) for digit in DIGITS)
                    status = f"{label or LABELS[mode]}   Seed {seed}   {when:5.2f} s   {state}   Raw touch {load:4.2f} N"
                    draw.text((14, 7), status, fill="white", font=font)
                    encoder.stdin.write(image.tobytes())
                    manifest.append(dict(frame=frame, video_time_s=frame/fps, simulation_time_s=when,
                                         sample_time_s=replay.times[index], state=state, touch_total_raw_n=load))
                encoder.stdin.close()
                if encoder.wait() != 0:
                    raise RuntimeError("FFmpeg replay encoding failed")
        pending.rename(output)
        write_rows(output.with_suffix(".frames.csv"), manifest)
    finally:
        pending.unlink(missing_ok=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--videos", action="store_true")
    parser.add_argument("--ffmpeg", default=shutil.which("ffmpeg"))
    args = parser.parse_args()
    groups = defaultdict(list)
    for row in read_rows(args.root / "summary.csv"):
        groups[row["fruit"], row["mode"]].append(row)
    totals = {(r["fruit"], r["mode"]): r for r in aggregate_metrics(groups)}
    plots = args.root / "plots"
    comparison = args.root / "comparison"
    videos = args.root / "videos"
    for path in (plots, comparison):
        path.mkdir(exist_ok=True)
    if args.videos:
        if not args.ffmpeg:
            parser.error("Pass --ffmpeg or add ffmpeg to PATH")
        videos.mkdir(exist_ok=True)
    write_rows(comparison / "aggregate.csv", list(totals.values()))
    for fruit in sorted({f for f, _ in groups}):
        seed, runs = representative(groups, fruit)
        write_rows(comparison / f"{fruit}_representative.csv", list(runs.values()))
        plot_time_series(args.root, plots, fruit, seed, runs)
        plot_statistics(plots, fruit, groups, totals)
        if args.videos:
            for mode, path, _ in traces(args.root, runs):
                output = videos / f"{fruit}_{mode}_seed_{seed}.mp4"
                if output.exists():
                    raise FileExistsError(output)
                render_video(path, output, args.ffmpeg, mode, seed)


if __name__ == "__main__":
    main()
