"""Derive failure and impact timelines from the original tactile benchmark logs."""

import argparse
import csv
import json
from collections import Counter
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from grasp_roll_v2 import DIGITS, mujoco, write_rows


def read_rows(path):
    with path.open(newline="") as file:
        return list(csv.DictReader(file))


def analyze(folder, targets, self_limit):
    trajectory = read_rows(folder / "grasp_trajectory.csv")
    events = read_rows(folder / "grasp_events.csv")
    times = np.array([float(r["time_s"]) for r in trajectory])
    states = np.array([r["phase"] for r in trajectory])
    raw = np.array([[float(row[f"touch_{d}_n"]) for d in DIGITS] for row in trajectory])
    filtered = np.array([[float(row[f"benchmark_filtered_{d}_n"]) for d in DIGITS] for row in trajectory])
    ctrl_keys = [key for key in trajectory[0] if key.startswith("ctrl_wave_left_")]
    ctrl = np.array([[float(row[key]) for key in ctrl_keys] for row in trajectory])
    model = mujoco.MjModel.from_xml_path(str(folder / "grasp.xml"))
    hand_bounds = model.actuator_ctrlrange[7:]
    before = trajectory[np.flatnonzero(states == "CONTACT")[0] - 1]
    close_start = float(before["time_s"])
    attach = np.flatnonzero(np.isin(states, ["CONTACT", "FORCE_ADJUST"]))
    peak_index, peak_digit = np.unravel_index(np.argmax(raw[attach]), raw[attach].shape)
    peak_frame = attach[peak_index]
    lift_idx = np.flatnonzero(states == "LIFT")
    rec_idx = np.flatnonzero(states == "RECOVERY")
    lift_last = lift_idx[-1] if len(lift_idx) else attach[-1]
    before_recovery = rec_idx[0] if len(rec_idx) else lift_last
    peak_contacts, self_contacts = [], []
    for contact in read_rows(folder / "grasp_contact_pairs.csv"):
        a, b = contact["geom_a"], contact["geom_b"]
        t, n = float(contact["time_s"]), float(contact["normal_n"])
        if t == times[peak_frame] and DIGITS[peak_digit] in a + b and n > 0:
            peak_contacts.append(f"{a}/{b}={n:.3f}N")
        if a.startswith("wave_left_") and b.startswith("wave_left_") and n > 0:
            self_contacts.append((t, a, b, n))
    incident = np.flatnonzero(np.array([float(r["hand_self_normal_n"]) for r in trajectory]) > self_limit)
    incidents = []
    for i in incident:
        older = int(np.searchsorted(times, times[i] - .10))
        involved = sorted({g.split("_")[2] for t, a, b, _ in self_contacts if t == times[i] for g in (a, b)})
        incidents.append(dict(time_s=float(times[i]), pairs=[(a, b, n) for t, a, b, n in self_contacts if t == times[i]],
                              joints={k: [float(ctrl[older, j]), float(ctrl[i, j]),
                                         float(trajectory[i][k.replace("ctrl_", "qpos_")])]
                                      for j, k in enumerate(ctrl_keys) if any(f"_{d}_" in k for d in involved)}))
    preshape = json.loads((folder/"scene_geometry.json").read_text())
    lift_start = lift_idx[0] if len(lift_idx) else attach[-1]
    data = {
        "seed": int(folder.name.removeprefix("seed_")),
        "onset_s_from_close": {d: next((round(float(times[i]-close_start), 4)
                                          for i in attach if raw[i, j] >= .10), None) for j, d in enumerate(DIGITS)},
        "preshape_progress": preshape["preshape_progress"],
        "closing_gap_change_m": preshape["positive_closure_gap_change_m"],
        "contact_peak_n": float(raw[peak_frame, peak_digit]), "contact_peak_digit": DIGITS[peak_digit],
        "contact_peak_phase": str(states[peak_frame]), "contact_peak_s": float(times[peak_frame]),
        "contact_peak_pairs": peak_contacts,
        "peak_command_delta_20ms_rad": float(np.max(np.abs(ctrl[peak_frame]-ctrl[max(0, peak_frame-10)]))),
        "lift_start_filtered_n": dict(zip(DIGITS, filtered[lift_start].tolist())),
        "lift_start_target_error_n": dict(zip(DIGITS, (targets-filtered[lift_start]).tolist())),
        "lift_start_normal_directions_cosine": float(trajectory[lift_start]["opposing_pad_cosine"]),
        "lift_end_table_n": float(trajectory[lift_last]["ball_table_normal_n"]),
        "maximum_lift_clearance_mm": max(float(trajectory[i]["ball_clearance_mm"]) for i in lift_idx),
        "minimum_wrist_ctrl_margin_rad": float(np.min(np.minimum(ctrl-hand_bounds[:,0], hand_bounds[:,1]-ctrl))),
        "risk_start_s": next((float(e["time_s"]) for e in events if e["event"] == "slip_risk"), None),
        "recovery_start_s": float(times[rec_idx[0]]) if len(rec_idx) else None,
        "recovery_end_s": float(times[rec_idx[-1]]) if len(rec_idx) else None,
        "recovery_start_filtered_n": dict(zip(DIGITS, filtered[before_recovery].tolist())),
        "recovery_end_filtered_n": dict(zip(DIGITS, filtered[-1].tolist())),
        "positive_self_pairs": [(*pair, count) for pair, count in Counter((a, b) for _, a,b,_ in self_contacts).items()],
        "self_contact_trips": incidents,
        "failure": next((e["reason"] for e in events if e["event"] == "failure"), ""),
    }
    return data, (trajectory, times, states, raw)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("v1_root", type=Path)
    p.add_argument("output", type=Path)
    args = p.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    cases = {}
    for fruit, folder in (("tomato", args.v1_root/"extensions/tomato"), ("apple", args.v1_root)):
        config = json.loads((folder/"experiment_config.json").read_text())
        for mode in ("baseline", "adaptive"):
            all_rows = []
            for trial in sorted((folder/mode).glob("seed_*")):
                evidence, trace = analyze(trial, np.array(config["protocol"]["target_pad_n"]),
                                          config["controller_config"]["self_contact_abort_n"])
                all_rows.append(evidence)
                if evidence["seed"] == 112610:
                    cases[fruit, mode] = trace
            (args.output/f"{fruit}_{mode}.json").write_text(json.dumps(all_rows, indent=2)+"\n")
            write_rows(args.output/f"{fruit}_{mode}_timeline.csv",
                       [{k: v if isinstance(v, (str,float,int)) else json.dumps(v)
                         for k, v in r.items()} for r in all_rows])
    fig, axes = plt.subplots(3, 2, figsize=(13, 8), layout="constrained")
    for i, mode in enumerate(("baseline", "adaptive")):
        rows, t, states, raw = cases["tomato", mode]
        initial = np.flatnonzero(states == "CONTACT")[0]
        end = np.flatnonzero(states == ("HOLD" if mode == "baseline" else "RECOVERY"))[0]
        mask = (t >= t[initial]-.1) & (t < t[end]+.7)
        x = t[mask] - t[initial]
        for j, d in enumerate(DIGITS):
            axes[0,i].plot(x, raw[mask,j], label=d)
        for ax, field, label in ((axes[1,i], "ball_clearance_mm", "Fruit clearance (mm)"),
                                 (axes[2,i], "hand_self_normal_n", "Self-contact load (N)")):
            ax.plot(x, np.array([float(r[field]) for r in rows])[mask], color="#704690")
            ax.set_ylabel(label)
        axes[0,i].set_title(mode)
        axes[0,i].set_ylabel("Raw pad force (N)")
        axes[0,i].legend(ncol=2, fontsize=8)
        for ax in axes[:,i]:
            for phase in ("FORCE_ADJUST","LIFT","RECOVERY"):
                index=np.flatnonzero(states == phase)
                if len(index):
                    ax.axvline(t[index[0]]-t[initial], color="#808080", ls="--", lw=.8)
            ax.set_xlabel("Time since closure (s)")
            ax.grid(alpha=.2)
    fig.suptitle("Tomato V1 failure versus fixed target · paired seed 112610")
    fig.savefig(args.output/"tomato_failure_timeline.png", dpi=160)
    plt.close(fig)

if __name__ == "__main__":
    main()
