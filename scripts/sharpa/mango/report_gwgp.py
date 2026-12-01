"""Plot observed GWGP trials and optionally replay a supported physical retry."""

import argparse
from contextlib import ExitStack
import csv
from dataclasses import dataclass
from itertools import product
import json
from pathlib import Path
import shutil
import subprocess

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.lines import Line2D
import numpy as np


SCAN_NAMES = {"mango_002": "scan002", "mango_003": "scan003", "mango_004_pose": "scan004"}
POLICIES = {"A": "Legacy geometry", "B": "GWGP ranking", "C": "GWGP + verification"}
DIGITS = ("thumb", "index", "middle", "ring", "pinky")
DIGIT_COLORS = ("#ad3a37", "#3973a7", "#087a67", "#a06217", "#815296")
POLICY_COLORS = {"A": "#496378", "B": "#117e70", "C": "#985331"}


@dataclass(frozen=True)
class Trial:
    condition: str
    strategy: str
    seed: int
    folder: Path

    @property
    def first(self):
        return self.folder / "track_01"


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8")) if path.is_file() else {}


def read_rows(path):
    if not path.is_file():
        return []
    with path.open(newline="", encoding="utf-8") as stream:
        return list(csv.DictReader(stream))


def write_rows(path, rows):
    if rows:
        with path.open("w", newline="", encoding="utf-8") as stream:
            table = csv.DictWriter(stream, fieldnames=list(rows[0]))
            table.writeheader()
            table.writerows(rows)


def write_json(path, payload):
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def collect(root, allow_partial):
    index = read_json(root / "experiment_config.json")
    if not index:
        raise ValueError(f"Missing campaign manifest under {root}")
    expected = set(product(index["configuration"]["scans"], index["configuration"]["strategies"],
                           index["selection"]["seeds"]))
    trials = {}
    for outcome in root.glob("mango_*/*/seed_*/*/D/outcome.json"):
        folder = outcome.parent
        condition, strategy, seed = folder.relative_to(root).parts[:3]
        trial = Trial(condition, strategy, int(seed.removeprefix("seed_")), folder)
        key = condition, strategy, trial.seed
        if key not in expected or key in trials:
            raise ValueError(f"Unexpected or duplicate result {folder}")
        trials[key] = trial
    missing = sorted(expected - set(trials))
    if missing and not allow_partial:
        raise ValueError(f"{len(missing)} of {len(expected)} trials have no terminal outcome")
    return trials, len(expected), missing


def pick_pairs(trials):
    """Use the lowest shared completed seed with A/B and observed input geometry."""
    selected = {}
    for scan in SCAN_NAMES:
        seeds = sorted({seed for condition, _, seed in trials if condition == scan})
        for seed in seeds:
            pair = tuple(trials.get((scan, policy, seed)) for policy in ("A", "B"))
            if all(pair) and all(read_json(t.first / "adaptive_candidates.json") for t in pair):
                selected[scan] = pair
                break
    return selected


def chosen(trial):
    report = read_json(trial.first / "adaptive_candidates.json")
    row = next((row for row in report.get("candidates", ()) if row["id"] == report["selected"]), {})
    return report, row


def cloud_geometry(trial, report):
    points = np.load(trial.folder / "scans/scan_01/visible_points_world_m.npy", allow_pickle=False)
    points = (points - report["center_world_m"]) * 1000.
    return points


def plotting_style():
    selection = font_manager.FontProperties(family=["Times New Roman", "Liberation Serif"])
    font = font_manager.findfont(selection, fallback_to_default=True)
    name = font_manager.FontProperties(fname=font).get_name()
    plt.rcParams.update({"font.family": name, "font.size": 10, "axes.spines.top": False,
                         "axes.spines.right": False, "axes.titleweight": "bold", "axes.labelcolor": "#253642",
                         "axes.edgecolor": "#536471", "xtick.color": "#253642", "ytick.color": "#253642",
                         "savefig.facecolor": "white", "pdf.fonttype": 42})


def save_figure(fig, output, name):
    for extension in ("png", "pdf"):
        fig.savefig(output / f"{name}.{extension}", dpi=210)
    plt.close(fig)


def points_background(ax, points, *, xlim=(-75., 75.), ylim=(-75., 75.)):
    ax.scatter(*points.T, s=2., alpha=.26, color="#7c9ba1", edgecolors="none", rasterized=True)
    ax.set(xlim=xlim, ylim=ylim, aspect="equal")
    ax.grid(color="#dbe4e5", linewidth=.45)


def figure_point_cloud(pairs, output):
    fig, axs = plt.subplots(2, 3, figsize=(10.5, 5.85), layout="constrained")
    for column, (scan, title) in enumerate(SCAN_NAMES.items()):
        axes = axs[:, column]
        if scan not in pairs:
            for ax in axes:
                ax.set_axis_off()
            continue
        source = pairs[scan][0]
        report, _ = chosen(source)
        points = cloud_geometry(source, report)
        axes[0].set_title(f"{title}   •   {source.seed}")
        points_background(axes[0], points[:, :2])
        axes[0].set(xlabel="X from visual center (mm)", ylabel="Y from visual center (mm)" if column == 0 else None)
        direction = np.asarray(report["direction_world_xy"])
        along = points[:, :2] @ direction
        dims = " × ".join(f"{1000.*d:.1f}" for d in report["dimensions_m"])
        points_background(axes[1], np.c_[along, points[:, 2]], ylim=(-33., 55.))
        axes[1].text(.04, .94, f"{dims} mm", transform=axes[1].transAxes, va="top", color="#253642")
        axes[1].set(xlabel="Major-axis projection (mm)", ylabel="Z from visual center (mm)" if column == 0 else None)
    fig.suptitle("Visible RGB-D geometry of the three scanned mangoes", fontsize=15)
    save_figure(fig, output, "scan_point_cloud_geometry")


def figure_candidate_scores(pairs, output):
    fig, axs = plt.subplots(1, 3, figsize=(13., 4.65), layout="constrained")
    machine_rows = []
    for ax, (scan, title) in zip(axs, SCAN_NAMES.items()):
        if scan not in pairs:
            ax.set_axis_off()
            continue
        a, b = pairs[scan]
        original, _ = chosen(a)
        joint, _ = chosen(b)
        for candidate in joint["candidates"]:
            quality = candidate.get("gwgp_quality", {})
            machine_rows.append(dict(scan=title, seed=b.seed, candidate=candidate["id"],
                                     selected_by_A=original["selected"] == candidate["id"],
                                     selected_by_B=joint["selected"] == candidate["id"],
                                     executable=candidate["executable"], failure=candidate.get("failure"),
                                     support_capacity_n=quality.get("support_capacity_n"),
                                     support_load_n=quality.get("requested_support_n"),
                                     minimum_peak_n=quality.get("minimum_peak_n"),
                                     lateral_margin_n=quality.get("lateral_margin_n"),
                                     torque_margin_nm=quality.get("torque_margin_nm"),
                                     nominal_feasible=quality.get("nominal_feasible"),
                                     gwgp_score=quality.get("score"),
                                     legacy_score=candidate.get("legacy_score"), final_score=candidate.get("score")))
        items = [row for row in joint["candidates"] if row.get("gwgp_quality")]
        items.sort(key=lambda row: (row["executable"], row["gwgp_quality"]["score"]
                                    if row["gwgp_quality"]["score"] is not None else -np.inf), reverse=True)
        support = [r["gwgp_quality"]["support_capacity_n"] for r in items]
        weight = next((r["gwgp_quality"]["requested_support_n"] for r in items), 1.)
        y = np.arange(len(items))
        maximum = max([weight, *support])
        colors = [POLICY_COLORS["B"] if r["id"] == joint["selected"] else "#80afb0" if r["executable"]
                  else "#c7ced0" for r in items]
        ax.barh(y, support, height=.67, color=colors)
        ax.axvline(weight, ls="--", color="#a35e30", lw=1.4)
        labels = [r["id"].replace("_", " ") +
                  ("  [A/B]" if r["id"] == original["selected"] == joint["selected"] else
                   "  [A]" if r["id"] == original["selected"] else "  [B]" if r["id"] == joint["selected"] else "")
                  for r in items]
        ax.set(yticks=y, yticklabels=labels, xlabel="Predicted support capacity (N)",
               xlim=(0., maximum * 1.23), title=f"{title}   •   {b.seed}")
        ax.invert_yaxis()
        ax.grid(axis="x", alpha=.22)
        for y_index, r in enumerate(items):
            peak = r["gwgp_quality"]["minimum_peak_n"]
            quality = r["gwgp_quality"]
            if quality["score"] is not None:
                label = f"Score {quality['score']:.2f}"
                if peak is not None:
                    label += f" • peak {peak:.2f} N"
                ax.text(.04 * maximum, y_index, label, va="center", color="#172f36", fontsize=9)
            elif not quality["safe"]:
                ax.text(.04 * maximum, y_index, "Safety reject", va="center", color="#566370", fontsize=9)
    fig.suptitle("Predicted support capacity across grasp candidates", fontsize=15)
    fig.legend(handles=(Line2D([0], [0], color="#a35e30", ls="--", label="Measured support load"),
                        Line2D([0], [0], color="#80afb0", lw=6, label="Executable"),
                        Line2D([0], [0], color="#c7ced0", lw=6, label="Rejected")),
               loc="outside lower center", ncols=3, frameon=False)
    save_figure(fig, output, "candidate_wrench_scores")
    write_rows(output / "representative_candidate_scores.csv", machine_rows)


def plot_prediction(ax, trial):
    report, candidate = chosen(trial)
    points_background(ax, cloud_geometry(trial, report)[:, :2], ylim=(-132., 75.))
    center = report["center_world_m"]
    if not candidate:
        ax.text(.05, .9, "No candidate selected", transform=ax.transAxes)
        return
    for contact in candidate["contacts"]:
        digit = DIGITS.index(contact["digit"])
        point = ((np.asarray(contact["xyz_m"]) - center) * 1000.)[:2]
        delta = np.asarray(contact["inward_normal"])[:2] * 13.
        color = DIGIT_COLORS[digit]
        ax.scatter(*point, s=36, facecolors=color if contact["reachable_on_proxy"] else "none",
                   edgecolors=color, zorder=4)
        ax.arrow(*point, *delta, head_width=1.65, length_includes_head=True, color=color, zorder=4)
    wrist = ((np.asarray(candidate["wrist_center_world_m"]) - center) * 1000.)[:2]
    local_z = np.asarray(candidate["wrist_rotation_world"])[:2, 2] * 18.
    ax.scatter(*wrist, s=40., marker="^", color="#253642", zorder=4)
    ax.arrow(*wrist, *local_z, head_width=2., length_includes_head=True, color="#253642", zorder=4)
    ax.text(.04, .95, candidate["id"].replace("_", " "), transform=ax.transAxes, va="top")


def paired_panels(pairs, output, draw, suptitle, name, legends):
    fig, axs = plt.subplots(2, 3, figsize=(10.8, 7.), layout="constrained")
    provenance = []
    for column, (scan, title) in enumerate(SCAN_NAMES.items()):
        for row, policy in enumerate(("A", "B")):
            ax = axs[row, column]
            if scan not in pairs:
                ax.set_axis_off()
                continue
            trial = pairs[scan][row]
            evidence = draw(ax, trial)
            if evidence:
                provenance.append(evidence)
            ax.set_title(f"{title}   •   {policy}   •   {trial.seed}")
            if row == 1:
                ax.set_xlabel("X from visual center (mm)")
            if column == 0:
                ax.set_ylabel("Y from visual center (mm)")
    fig.suptitle(suptitle, fontsize=15)
    fig.legend(handles=legends, loc="outside lower center", ncols=len(legends), frameon=False)
    save_figure(fig, output, name)
    return provenance


def plot_contact_match(ax, trial):
    report, candidate = chosen(trial)
    points_background(ax, cloud_geometry(trial, report)[:, :2])
    rows = read_rows(trial.first / "gwgp_tactile_validation.csv")
    row = None
    for phase in ("GRASP_STABLE", "WRAP", "PROBE"):
        eligible = [r for r in rows if r["phase"] == phase and int(r["effective_pads"]) > 0]
        if eligible:
            row = max(eligible, key=lambda r: (int(r["effective_pads"]), float(r["time_s"])))
            break
    provenance = dict(scan=trial.condition, policy=trial.strategy, seed=trial.seed,
                      candidate=candidate.get("id"), phase=row["phase"] if row else None,
                      time_s=float(row["time_s"]) if row else None, paired_pads=0, mean_error_mm=None)
    if row is None:
        ax.text(.04, .95, "No observed pad contact", transform=ax.transAxes, va="top")
        return provenance
    center = np.asarray(report["center_world_m"])
    errors = []
    for digit, color in zip(DIGITS, DIGIT_COLORS):
        pred = np.asarray([float(row[f"{digit}_predicted_m_{axis}"]) for axis in "xyz"])
        p = ((pred - center) * 1000.)[:2]
        ax.scatter(*p, s=29., facecolors="none", edgecolors=color, zorder=4)
        if row[f"{digit}_actual_m_x"] and float(row[f"{digit}_normal_n"]) >= .10:
            observed = np.asarray([float(row[f"{digit}_actual_m_{axis}"]) for axis in "xyz"])
            q = ((observed - center) * 1000.)[:2]
            errors.append(1000. * float(row[f"{digit}_prediction_error_m"]))
            ax.plot([p[0], q[0]], [p[1], q[1]], color=color, alpha=.8, lw=.9)
            ax.scatter(*q, marker="x", color=color, s=31., zorder=5)
    error = float(np.mean(errors)) if errors else None
    phase = row["phase"].replace("_", " ").title()
    label = f"{phase}   •   {float(row['time_s']):.3f} s"
    if error is not None:
        label += f"\nMean 3D error {error:.1f} mm"
    ax.text(.04, .045, label, transform=ax.transAxes, va="bottom",
            bbox=dict(facecolor="white", edgecolor="none", alpha=.80, pad=1.))
    return {**provenance, "paired_pads": len(errors), "mean_error_mm": error}


STAGES = {
    "planned": "Plan",
    "preformed": "Preshape",
    "touched": "Probe",
    "stable_grasp": "Grasp",
    "transferred": "Transfer",
    "transported": "Carry",
    "success": "Sort",
}


def stage_rows(trials):
    result = []
    for trial in trials.values():
        folder = trial.folder
        plan, _ = chosen(trial)
        outcome = read_json(folder / "outcome.json")
        phases = set()
        trajectory = trial.first / "trajectory.csv"
        if trajectory.is_file():
            with trajectory.open(newline="", encoding="utf-8") as stream:
                phases = {r["phase"] for r in csv.DictReader(stream)}
        first = read_json(trial.first / "first_attempt_metrics.json") or read_json(trial.first / "metrics.json")
        retry = read_json(trial.first / "physical_regrasp.json")
        retried_transport = False
        if retry.get("retry_directory"):
            retried_transport = read_json(folder / retry["retry_directory"] / "metrics.json").get("transport_passed", False)
        result.append(dict(condition=trial.condition, strategy=trial.strategy, seed=trial.seed,
                           selected=plan.get("selected"), failed_phase=outcome.get("failure_phase"),
                           failure=outcome.get("error"), planned=bool(plan.get("selected")),
                           preformed="PROBE" in phases, touched="CONTACT_CONFIRMED" in phases,
                           stable_grasp="LIFT" in phases, transferred="HOLD" in phases,
                           transported=bool(first.get("transport_passed") or retried_transport),
                           success=outcome["passed"], first_success=retry.get("first_attempt_success", outcome["passed"]),
                           supported_withdrawal=retry.get("retreat_completed", False),
                           physical_retries=retry.get("physical_regrasp_count", 0)))
    return result


def paired_outcomes(rows):
    grouped = {}
    for row in rows:
        grouped.setdefault((row["condition"], row["seed"]), {})[row["strategy"]] = row
    output = []
    for (condition, seed), group in sorted(grouped.items()):
        if all(policy in group for policy in POLICIES):
            key_fields = ("selected", "touched", "stable_grasp", "transferred", "transported",
                          "first_success", "success", "supported_withdrawal", "physical_retries", "failed_phase")
            output.append(dict(condition=condition, seed=seed, **{
                f"{policy}_{key}": group[policy][key] for policy, key in product(POLICIES, key_fields)}))
    return output


def figure_stages(rows, output):
    fig, axs = plt.subplots(3, 1, figsize=(10.5, 5.5), layout="constrained")
    for ax, (scan, title) in zip(axs, SCAN_NAMES.items()):
        statistics = [[(sum(trial[stage] for trial in rows if trial["condition"] == scan and trial["strategy"] == method),
                        sum(trial["condition"] == scan and trial["strategy"] == method for trial in rows))
                       for stage in STAGES] for method in POLICIES]
        fractions = [[yes / total if total else np.nan for yes, total in policy] for policy in statistics]
        ax.imshow(fractions, aspect="auto", vmin=0., vmax=1., cmap="YlGnBu")
        for i, values in enumerate(statistics):
            for j, (yes, total) in enumerate(values):
                ax.text(j, i, f"{yes}/{total}" if total else "—", ha="center", va="center",
                        color="white" if total and yes / total >= .68 else "#182e3b")
        ax.set(title=title, xticks=np.arange(len(STAGES)), xticklabels=STAGES.values(),
               yticks=np.arange(len(POLICIES)),
               yticklabels=[f"{policy}  {label}" for policy, label in POLICIES.items()])
        ax.tick_params(length=0)
    fig.suptitle("Mango stage completion by planner", fontsize=15)
    fig.supxlabel("Plan through transfer use first approaches. Carry and sort include physical retries.",
                   fontsize=9)
    save_figure(fig, output, "stage_completion")


def replay_source(trials):
    eligible = []
    for trial in trials.values():
        recovery = read_json(trial.first / "physical_regrasp.json")
        if recovery.get("retreat_completed") and recovery.get("physical_regrasp_count", 0):
            outcome = read_json(trial.folder / "outcome.json")
            eligible.append((not outcome["passed"], trial.condition, trial.seed, trial.folder))
    return sorted(eligible)[0][-1] if eligible else None


def write_replay(folder, output, ffmpeg, fps, name):
    from PIL import ImageDraw
    from continuous_replay import ContinuousReplay, ContinuousViews, WIDTH, HEIGHT
    from single_scan_replay import font

    replay = ContinuousReplay(folder)
    recovery = read_json(folder / "track_01/physical_regrasp.json")
    if not recovery.get("retreat_completed") or not recovery.get("physical_regrasp_count"):
        raise ValueError(f"No verified supported retreat and second physical approach under {folder}")
    if not np.allclose(np.diff(replay.times), replay.summary["dt_s"], atol=1e-9, rtol=0.):
        raise ValueError(f"Replay has gaps in its physics clock: {folder}")
    events = recovery["events"]
    first_failure = next(event["time_s"] for event in events if event["event"] == "first_failure")
    labels = {"first_failure": "First attempt stopped", "support_confirmed": "Table support confirmed",
              "released": "Fruit released", "retreated": "Physical retreat complete",
              "reobserved": "Fresh RGB-D association", "retry_grasp_completed": "Second grasp complete",
              "safe_stop": "Second attempt stopped"}
    samples = replay.video_samples(fps)
    samples = samples[replay.times[samples] >= first_failure - 1.]
    pending = output / f"{name}.temporary.mp4"
    target = output / f"{name}.mp4"
    frames = []
    command = [ffmpeg, "-hide_banner", "-loglevel", "error", "-y", "-f", "rawvideo",
               "-pix_fmt", "rgb24", "-s", f"{WIDTH}x{HEIGHT}", "-r", str(fps), "-i", "pipe:0",
               "-c:v", "libx264", "-crf", "19", "-pix_fmt", "yuv420p", "-threads", "2",
               "-movflags", "+faststart", str(pending)]
    try:
        with ExitStack() as stack, subprocess.Popen(command, stdin=subprocess.PIPE) as encoder:
            views = ContinuousViews(replay, stack)
            previous = -1
            typeface = font(14, bold=True)
            for index, sample in enumerate(samples):
                seconds = float(replay.times[sample])
                marker = next((labels[e["event"]] for e in reversed(events)
                               if e["event"] in labels and 0. <= seconds - e["time_s"] <= 1.15), "")
                if previous != sample:
                    frame = views.draw(sample)
                    draw = ImageDraw.Draw(frame)
                    title = "FROZEN V3 RETRY" if name.startswith("historical") else "GWGP-C PHYSICAL RETRY"
                    draw.text((570, 9), title, fill="#7ee7cf", font=typeface, anchor="ma")
                    if marker:
                        draw.text((570, 35), marker, fill="#e5ebed", font=typeface, anchor="ma")
                    pixels = frame.tobytes()
                    previous = sample
                encoder.stdin.write(pixels)
                frames.append(dict(frame=index, media_time_s=index / fps, source_sample_index=int(sample),
                                   source_time_s=seconds, phase=replay.telemetry[sample]["phase"], event=marker))
            encoder.stdin.close()
            if encoder.wait():
                raise RuntimeError("FFmpeg failed to encode the physical replay")
        pending.replace(target)
    finally:
        pending.unlink(missing_ok=True)
    write_rows(output / f"{name}.frames.csv", frames)
    return dict(source=str(folder), video=target.name, frames=len(frames), source_start_s=frames[0]["source_time_s"],
                source_end_s=frames[-1]["source_time_s"], sorting_passed=replay.summary["passed"],
                recovery_events=recovery["events"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--allow-partial", action="store_true")
    parser.add_argument("--replay", action="store_true")
    parser.add_argument("--historical-retry", type=Path)
    parser.add_argument("--ffmpeg", default=shutil.which("ffmpeg"))
    parser.add_argument("--fps", default=12, type=int)
    args = parser.parse_args()
    run = args.run.resolve()
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    trials, expected, missing = collect(run, args.allow_partial)
    pairs = pick_pairs(trials)
    rows = stage_rows(trials)
    plotting_style()
    figure_point_cloud(pairs, output)
    figure_candidate_scores(pairs, output)
    digit_legend = [Line2D([0], [0], color=color, marker="o", lw=1., label=digit.capitalize())
                    for digit, color in zip(DIGITS, DIGIT_COLORS)]
    wrist_key = Line2D([0], [0], color="#253642", marker="^", lw=1., label="Wrist origin and local +Z")
    paired_panels(pairs, output, plot_prediction, "Selected wrist poses and predicted contact normals",
                  "selected_candidate_poses", [*digit_legend, wrist_key])
    contact_legend = [Line2D([0], [0], color="#31434d", marker="o", markerfacecolor="none", lw=0.,
                             label="Predicted contact"),
                      Line2D([0], [0], color="#31434d", marker="x", lw=0., label="Measured pad contact")]
    contact_evidence = paired_panels(pairs, output, plot_contact_match,
                                    "Predicted and measured contacts at a recorded tactile frame",
                                    "predicted_actual_contacts", contact_legend)
    figure_stages(rows, output)
    write_rows(output / "trial_stage_outcomes.csv", rows)
    write_rows(output / "paired_policy_outcomes.csv", paired_outcomes(rows))
    replay_meta = None
    if args.replay:
        current_source = replay_source(trials)
        source = current_source or args.historical_retry
        if source is not None:
            if not args.ffmpeg or args.fps < 1:
                parser.error("A replay needs FFmpeg and a positive frame rate")
            historical = current_source is None
            name = "historical_v3_supported_retry" if historical else "gwgp_supported_retry"
            replay_meta = {**write_replay(source, output, args.ffmpeg, args.fps, name), "historical": historical}
    write_json(output / "report_manifest.json", dict(
        batch=str(run), completed=len(rows), expected=expected, missing=missing, replay=replay_meta,
        representative_rule="Lowest completed A and B seed per scan with both candidate files",
        contact_frame_rule="Prioritize GRASP_STABLE then WRAP then PROBE, maximizing loaded pads then time",
        stage_rules={"planned": "selected candidate", "preformed": "first PROBE",
                     "touched": "first CONTACT_CONFIRMED", "stable_grasp": "first LIFT",
                     "transferred": "first HOLD", "transported": "verified carry in any attempt",
                     "success": "recorded sorting outcome"},
        observed_contact_rows=contact_evidence, representative_sources={
            scan: [str(t.folder.relative_to(run)) for t in group] for scan, group in pairs.items()}))


if __name__ == "__main__":
    main()
