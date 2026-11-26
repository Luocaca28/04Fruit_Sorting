"""Summarize immutable V2 campaign logs and plot paired outcomes and raw load."""

import argparse
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
import csv
from functools import lru_cache
import hashlib
import json
from pathlib import Path
import xml.etree.ElementTree as ET

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from diagnose_tactile_v1 import read_rows
from grasp_roll_v2 import DIGITS, write_rows


FRUITS = ("apple", "orange", "tomato")
MAIN = ("baseline", "v1", "v2")
ABLATIONS = ("v1", "preshape_only", "contact_only", "support_only", "v2")
NAMES = dict(baseline="Baseline", v1="Ours V1", v2="Ours V2",
             preshape_only="Preshape", contact_only="Contact", support_only="Support")
COLOR = dict(baseline="#6f7782", v1="#ba5d2c", v2="#007778",
             preshape_only="#8663a4", contact_only="#4691c4", support_only="#b38726")


def aggregate(rows, suite):
    groups = defaultdict(list)
    for r in rows:
        groups[r["fruit"], r["strategy"]].append(r)
    for (fruit, strategy), attempts in groups.items():
        group = [r for r in attempts if r["valid"] == "True"]
        info = dict(suite=suite, fruit=fruit, strategy=strategy, attempted=len(attempts), valid=len(group),
                    setup_rejected=len(attempts)-len(group))
        for key in ("grasp_success", "transport_success", "success", "dropped", "probe_drop"):
            info[key] = sum(r[key] == "True" for r in group)
        for key in ("recoveries", "self_contact_episodes", "self_contact_limit_episodes", "contact_loss_count"):
            info[key] = sum(int(r[key]) for r in group if r[key])
        for key in ("contact_peak_n", "peak_pad_n", "carry_mean_n", "carry_std_n", "hold_transport_mean_n",
                    "hold_transport_std_n", "max_relative_displacement_mm", "prelift_relative_displacement_mm",
                    "grasp_time_s", "above_limit_s"):
            values = [float(r[key]) for r in group if r[key]]
            info[f"mean_{key}"] = float(np.mean(values)) if values else None
        info["failure_causes"] = " | ".join(sorted({r["failure_reason"] for r in group if r["failure_reason"]}))
        yield info


def plot_rates(summary, path, suite, strategies):
    lookup = {(r["fruit"], r["strategy"]): r for r in summary if r["suite"] == suite}
    fig, axes = plt.subplots(1, 2, figsize=(12, 4), layout="constrained", sharey=True)
    for ax, metric, title in zip(axes, ("grasp_success", "success"), ("Grasp and hold", "Full cycle")):
        for i, strategy in enumerate(strategies):
            groups = [lookup[(f, strategy)] for f in FRUITS]
            rates = [r[metric] / r["valid"] if r["valid"] else 0. for r in groups]
            step = .76 / len(strategies)
            x = np.arange(len(FRUITS)) + step * (i - (len(strategies)-1)/2)
            bars = ax.bar(x, rates, width=step*.90, label=NAMES[strategy], color=COLOR[strategy])
            ax.bar_label(bars, [f"{r[metric]}/{r['valid']}" for r in groups], padding=3, fontsize=7)
        ax.set(xticks=range(len(FRUITS)), xticklabels=[f.title() for f in FRUITS],
               ylim=(0, 1.16), title=title, ylabel="Fraction of valid trials")
        ax.grid(axis="y", alpha=.2)
    axes[0].legend(loc="lower left", fontsize=8)
    fig.suptitle(f"Panda–Sharpa paired benchmark · {suite}")
    fig.savefig(path, dpi=170)
    plt.close(fig)


def force_trace(root, fruit, strategy, seed):
    trial = root / fruit / strategy / f"seed_{seed}"
    rows = [r for r in read_rows(trial / "grasp_trajectory.csv") if r["phase"] in {"CONTACT", "FORCE_ADJUST"}]
    t = np.array([float(r["time_s"]) for r in rows])
    peak = np.array([max(float(r[f"touch_{d}_n"]) for d in DIGITS) for r in rows])
    return t-t[0], peak


def plot_contact_traces(roots, out, seed):
    fig, axes = plt.subplots(1, len(FRUITS), figsize=(15, 4), layout="constrained", sharey=True)
    for i, fruit in enumerate(FRUITS):
        for strategy in MAIN:
            t, raw = force_trace(roots[fruit], fruit, strategy, seed)
            axes[i].plot(t, raw, label=NAMES[strategy], color=COLOR[strategy], lw=.95)
        axes[i].set(title=fruit.title(), xlabel="Time after start of closure (s)", ylabel="Maximum raw pad load (N)")
        axes[i].grid(alpha=.2)
    axes[0].legend()
    fig.suptitle(f"Contact acquisition force · paired seed {seed} · raw 2 ms samples")
    fig.savefig(out, dpi=170)
    plt.close(fig)


def plot_apple_impact(v1_root, out, seed=112610):
    folder = v1_root / "adaptive" / f"seed_{seed}"
    rows = read_rows(folder / "grasp_trajectory.csv")
    contact = [r for r in rows if r["phase"] in {"CONTACT", "FORCE_ADJUST"}]
    impact = max(contact, key=lambda r: float(r["touch_thumb_n"]))
    t0 = float(impact["time_s"])
    rows = [r for r in contact if abs(float(r["time_s"])-t0) <= .15]
    times = np.array([float(r["time_s"])-t0 for r in rows])
    fig, axes = plt.subplots(2, 1, figsize=(9, 6), sharex=True, layout="constrained")
    for name, label in (("touch_thumb_n", "Raw thumb site"),
                        ("benchmark_filtered_thumb_n", "EMA"),
                        ("ball_normal_thumb_n", "Fruit–thumb normal")):
        axes[0].plot(times, [float(r[name]) for r in rows], label=label)
    keys = ("thumb_CMC_FE", "thumb_MCP_FE")
    for i, key in enumerate(keys):
        for prefix, style, label in (("ctrl", "-", "target"), ("qpos", "--", "measured")):
            axes[1].plot(times, [float(r[f"{prefix}_wave_left_{key}_rad"]) for r in rows], style,
                         label=f"{key} {label}", color=("C0", "C1")[i])
    axes[0].set(ylabel="Normal load (N)")
    axes[1].set(xlabel="Time relative to raw peak (s)", ylabel="Joint angle (rad)")
    for ax in axes:
        ax.axvline(0., color="#808080", ls=":")
        ax.legend(fontsize=8)
        ax.grid(alpha=.2)
    fig.suptitle(f"Apple V1 thumb impact · paired seed {seed} · {float(impact['touch_thumb_n']):.3f} N")
    fig.savefig(out, dpi=170)
    plt.close(fig)


def probe_audit(path, evaluation):
    """Audit the extra prelift window without changing V1's official evaluator."""
    pose_keys = [f"ball_rel_wrist_m_{axis}" for axis in "xyz"]
    air_phases = {"SUPPORT_CHECK", "LIFT", "HOLD", "TRANSPORT"}
    if not path.is_file():
        return None, False
    reference = previous = None
    max_delta = 0.
    probe_airborne = probe_drop = False
    below_count = 0
    with path.open(newline="") as stream:
        for row in csv.DictReader(stream):
            phase = row["phase"]
            if phase == "PLACE":
                break
            pose = np.array([float(row[k]) for k in pose_keys])
            if phase in air_phases:
                if reference is None:
                    reference = previous if previous is not None else pose
                max_delta = max(max_delta, float(np.linalg.norm(pose - reference)))
            previous = pose
            if phase != "SUPPORT_CHECK":
                probe_airborne, below_count = False, 0
                continue
            z = float(row["ball_clearance_mm"]) / 1000.
            threshold = evaluation["drop_clearance_m"]
            if z >= threshold and float(row["ball_table_normal_n"]) < evaluation["maximum_air_support_n"]:
                probe_airborne = True
            below_count = below_count+1 if probe_airborne and z < threshold else 0
            probe_drop |= below_count * .002 >= evaluation["drop_dwell_s"] - 1e-9
    return (1000. * max_delta if reference is not None else None), probe_drop


def audit_runs(cases, root):
    evaluation = json.loads((root/"formal_tomato/experiment_config.json").read_text())["protocol"]["evaluation"]
    selected = {}
    for row, directory in cases:
        key = (directory, row["fruit"], row["strategy"], row["seed"])
        if row["strategy"] in {"v2", "support_only"}:
            selected[key] = directory/row["fruit"]/row["strategy"]/f"seed_{row['seed']}"/"grasp_trajectory.csv"
    audit = {}
    with ProcessPoolExecutor(max_workers=6) as pool:
        futures = {key: pool.submit(probe_audit, path, evaluation) for key, path in selected.items()}
        for key, future in futures.items():
            audit[key] = future.result()
    for row, directory in cases:
        key = (directory, row["fruit"], row["strategy"], row["seed"])
        value, drop = audit.get(key, (row["max_relative_displacement_mm"], False))
        row["prelift_relative_displacement_mm"] = "" if value is None else str(value)
        row["probe_drop"] = str(drop)


@lru_cache(maxsize=None)
def asset_digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def scene_signature(path):
    """Compare XML and referenced asset contents across output-directory depths."""
    scene = ET.parse(path).getroot()
    for element in scene.iter():
        for key, value in element.attrib.items():
            if key.startswith("file"):
                element.set(key, asset_digest((path.parent / value).resolve()))
    return ET.tostring(scene)


def verify(reference, root, suites, source):
    verification = {}
    for name, rows, strategies in suites:
        grouped = defaultdict(dict)
        for row in rows:
            group = grouped[row["fruit"], row["seed"]]
            assert row["strategy"] not in group, row
            group[row["strategy"]] = row
        seeds = range(112700,112705) if name == "holdout" else range(112610,112620)
        assert set(grouped) == {(fruit, str(seed)) for fruit in FRUITS for seed in seeds}
        for (fruit, seed), group in grouped.items():
            assert set(group) == set(strategies), group
            assert all(row["valid"] == "True" for row in group.values()), group
            assert len({(row["initial_x_m"], row["initial_y_m"]) for row in group.values()}) == 1
            paths = {}
            for strategy in group:
                folder = root/"holdout" if name == "holdout" else source[fruit]
                if strategy == "support_only":
                    folder = root/"ablation_support_final"
                elif strategy in {"contact_only", "preshape_only"}:
                    folder = root/"ablation"
                paths[strategy] = folder/fruit/strategy/f"seed_{seed}"
            for filename in ("grasp.xml", "fruit_parameters.json", "target_input.json"):
                assert len({(p/filename).read_bytes() for p in paths.values()}) == 1, (fruit, seed, filename)
            if reference is not None and name == "formal":
                old_root = reference if fruit == "apple" else reference/"extensions"/fruit
                for new, old in (("baseline","baseline"),("v1","adaptive")):
                    original = old_root/old/f"seed_{seed}"
                    assert scene_signature(paths[new]/"grasp.xml") == scene_signature(original/"grasp.xml"), (
                        fruit, seed, "normalized scene and assets")
                    for name_to_compare in ("grasp_events.csv","metrics.json"):
                        assert (paths[new]/name_to_compare).read_bytes() == (original/name_to_compare).read_bytes(), (
                            fruit, seed, name_to_compare)
        verification[name] = dict(trials=len(rows), matched_conditions=len(grouped), valid=len(rows),
                                  probe_drops=sum(r["probe_drop"] == "True" for r in rows))
    verification["archived_baseline_v1_exact"] = reference is not None
    (root/"report"/"integration_verification.json").write_text(json.dumps(verification,indent=2)+"\n")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("--reference", type=Path, help="Archived V1 batch to verify scenes, event logs and metrics")
    args = p.parse_args()
    root = args.root
    out = root / "report"
    out.mkdir(exist_ok=True)
    source = dict(tomato=root/"formal_tomato", apple=root/"formal_apple_orange", orange=root/"formal_apple_orange")
    trials = read_rows(source["tomato"]/"summary.csv")+read_rows(source["apple"]/"summary.csv")
    holdout = read_rows(root/"holdout"/"summary.csv")
    ablated = [r for r in read_rows(root/"ablation"/"summary.csv") if r["strategy"] != "support_only"]
    support = read_rows(root/"ablation_support_final"/"summary.csv")
    ablation = [row for row in trials if row["strategy"] in {"v1", "v2"}] + ablated + support
    cases = [(row, source[row["fruit"]]) for row in trials] + [(row, root/"holdout") for row in holdout]
    cases += [(row, root/"ablation") for row in ablated] + [(row, root/"ablation_support_final") for row in support]
    audit_runs(cases, root)
    grouped = [("formal", trials, MAIN), ("holdout", holdout, MAIN), ("ablation", ablation, ABLATIONS)]
    verify(args.reference, root, grouped, source)
    summary = []
    for suite, rows, strategies in grouped:
        write_rows(out/f"{suite}_trials.csv", rows)
        summary.extend(aggregate(rows, suite))
        plot_rates(summary, out/f"{suite}_success_rates.png", suite, strategies)
    write_rows(out/"aggregate.csv", summary)
    plot_contact_traces(source, out/"contact_peak_trace.png", 112610)


if __name__ == "__main__":
    main()
