"""Summarize matched adaptive-grasp runs and plot measured and predicted quantities."""

import argparse
from collections import Counter
import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import mujoco
import numpy as np

from adaptive_grasp import DIGITS, OUTPUT, consecutive_spans, load, save_rows, write_json

COLORS = ("#d47143", "#2770ab", "#1a907f", "#6757a9", "#bc4f91")
PHASE_COLORS = {"PROBE": "#e9c46a", "WRAP": "#f4a261", "LIFT": "#9fd0ca",
                "HOLD": "#67b7ae", "TRANSPORT": "#a0bef0", "PLACE": "#c4b5e6"}
PHYSICAL = ("scan004_nominal", "scan002_thin_fixture", "scan003_boundary")
PORTABLE = ("scene_sha256", "scene_assets", "initial_qpos", "initial_ctrl", "mass_kg", "inertia_kg_m2",
            "friction_pad_fruit", "explicit_pair_friction", "collision_geoms", "gravity_m_s2",
            "step_s", "force_limits_n", "model_nu", "tactile_sensors", "seed")


def rows(path):
    if not path.is_file():
        return []
    with path.open(newline="") as stream:
        return list(csv.DictReader(stream))


def numbers(records, key, missing=np.nan):
    return np.asarray([float(r[key]) if r.get(key) else missing for r in records])


def peak(records, key):
    data = numbers(records, key)
    return float(np.nanmax(data)) if np.any(np.isfinite(data)) else None


def minimum(records, key):
    data = numbers(records, key)
    return float(np.nanmin(data)) if np.any(np.isfinite(data)) else None


def phase_span(trajectory, phase):
    return [row for row in trajectory if row["phase"] == phase]


def support_transfer(trajectory, weight, dt):
    lift = phase_span(trajectory, "LIFT")
    if not lift or weight is None:
        return dict(start_s=None, unload_below_90_percent_s=None, free_support_s=None, transfer_time_s=None,
                    peak_hand_support_n=None, maximum_lift_height_mm=None)
    time = numbers(lift, "time_s")
    table = numbers(lift, "ball_table_normal_n")
    hand = numbers(lift, "hand_vertical_support_n")
    duration = max(1, round(.060/dt))
    unload = consecutive_spans(table <= .90*weight, duration)
    supported = consecutive_spans((table < .02) & (hand >= .85*weight), duration)
    t0 = float(time[0]) - dt
    t1 = float(time[unload[0][0]]) if unload else None
    t2 = float(time[supported[0][0]]) if supported else None
    return dict(start_s=t0, unload_below_90_percent_s=t1, free_support_s=t2,
                transfer_time_s=t2 - t0 if t2 is not None else None,
                release_interval_s=t2-t1 if t2 is not None and t1 is not None else None,
                peak_hand_support_n=float(hand.max()), maximum_lift_height_mm=peak(lift, "ball_clearance_mm"))


def loss_events(trajectory, dt):
    """Count loss episodes only after a pad was loaded and movement requires support."""
    output = {}
    for digit in DIGITS:
        key = f"ball_normal_{digit}_n"
        values = numbers(trajectory, key, 0.)
        sample_times = numbers(trajectory, "time_s")
        active = values > .02
        previously_active = np.maximum.accumulate(active) if len(active) else active
        free_motion = np.array([r["phase"] in ("LIFT","HOLD","TRANSPORT") for r in trajectory], dtype=bool)
        episodes = consecutive_spans(free_motion & previously_active & ~active, max(1, round(.020/dt)))
        output[digit] = [dict(time_s=float(sample_times[a]), duration_s=(b-a)*dt,
                              phase=trajectory[a]["phase"]) for a, b in episodes]
    return output


def trace_report(folder):
    summary = load(folder/"summary.json")
    outcome = load(folder/"outcome.json")
    run = load(folder/"manifest.json")
    track = next(iter(folder.glob("track_*")), folder/"workspace")
    trajectory = rows(track/"trajectory.csv")
    force = rows(track/"finger_forces.csv")
    events = rows(track/"events.csv")
    trial = summary["trials"][0] if summary["trials"] else {}
    target = load(track/"grasp_target.json") if (track/"grasp_target.json").is_file() else {}
    weight = target.get("support_weight_N")
    dt = run["step_s"]
    loss = loss_events(trajectory, dt)
    warnings = Counter(w for rec in force for w in rec.get("warning", "").split(" | ") if w)
    saturations = Counter(name for rec in trajectory for name in rec.get("saturated_actuators", "").split())
    plan_info = load(track/"adaptive_candidates.json") if (track/"adaptive_candidates.json").is_file() else {}
    elapsed = (load(track/"planning_wall_time.json")["wall_time_s"]
               if (track/"planning_wall_time.json").is_file() else plan_info.get("online_planning_time_s"))
    sensor = {}
    for digit in DIGITS:
        values = numbers(trajectory, f"ball_normal_{digit}_n", 0)
        filtered_values = numbers(force, f"filtered_{digit}_n")
        indices = np.flatnonzero(values > .02)
        sensor[digit] = dict(peak_n=float(values.max()) if len(values) else None,
                             first_contact_s=float(trajectory[int(indices[0])]["time_s"]) if len(indices) else None,
                             max_filtered_abs_rate_n_s=float(np.max(np.abs(np.diff(filtered_values)))/dt)
                             if len(filtered_values)>1 and np.all(np.isfinite(filtered_values)) else None,
                             soft_limit_samples=int(np.count_nonzero(values > 2.4)),
                             hard_limit_samples=int(np.count_nonzero(values > 3.0)))
    placement = (trial.get("placement") or {})
    memo = {
        "run_folder": str(folder),
        "protocol_sha256": run["protocol_sha256"], "code_sha256": run["code_sha256"],
        "case": run["case"]["id"], "specimen": run["case"]["specimen"], "strategy": run["strategy"],
        "passed": bool(summary["passed"]), "observe_only": bool(outcome["observe_only"]),
        "failure_phase": outcome["failure_phase"], "failure_reason": outcome["error"],
        "safe_stop": any(row["state"] == "SAFE_STOP" for row in rows(folder/"events.csv")),
        "physical_clock_complete": summary["complete_physics_clock"], "abnormal_collisions": summary["abnormal_collisions"],
        "candidate": plan_info.get("selected"), "candidate_count": len(plan_info.get("candidates", [])),
        "eligible_candidates": sum(bool(c["executable"]) for c in plan_info.get("candidates", [])),
        "planning_wall_s": elapsed, "support_weight_n": weight, "lift_slip_mm": peak(phase_span(trajectory,"LIFT"),"relative_slip_mm"),
        "hold_passed": (trial.get("hold") or {}).get("passed"), "hold_s": (trial.get("hold") or {}).get("duration_s"),
        "hold_slip_mm": (trial.get("hold") or {}).get("max_slip_mm"),
        "transport_passed": trial.get("transport_passed"), "transport_slip_mm": trial.get("transport_max_slip_mm"),
        "placement_passed": placement.get("passed"), "placement_margin_mm": placement.get("min_footprint_margin_mm"),
        "transfer": support_transfer(trajectory, weight, dt),
        "placed_peak_table_n": trial.get("place_peak_table_n"), "contact_loss": loss,
        "contact_loss_events": sum(map(len, loss.values())), "finger": sensor,
        "warnings_samples_by_message": dict(warnings), "force_events": [e for e in events if e["event"] in ("warning","force_guard")],
        "minimum_arm_position_margin_rad": minimum(trajectory,"minimum_arm_position_margin_rad"),
        "minimum_hand_position_margin_rad": minimum(trajectory,"minimum_hand_position_margin_rad"),
        "minimum_hand_command_margin_rad": minimum(trajectory,"minimum_hand_command_margin_rad"),
        "max_arm_actuator_utilization": peak(trajectory, "max_arm_actuator_utilization"),
        "max_hand_actuator_utilization": peak(trajectory, "max_hand_actuator_utilization"),
        "saturated_actuator_samples": dict(saturations),
        "saturation_any_sample_count": sum(bool(r.get("saturated_actuators")) for r in trajectory),
        "safety_evidence": outcome["safety"],
        "terminal_trajectory_row": ({k: trajectory[-1][k] for k in ("time_s","tip_count", "ball_clearance_mm",
                                    "hand_self_normal_n","ball_nonpad_normal_n","ball_table_normal_n",
                                    "hand_table_normal_n","palm_gap_mm") if k in trajectory[-1]} if trajectory else {}),
    }
    return memo, track, trajectory, force


def fixture_audit(b, d):
    mb, md = (load(p/"manifest.json") for p in (b,d))
    sb, sd = (load(p/"vision_decisions.json")[0] for p in (b,d))
    mismatched = [field for field in PORTABLE if mb[field] != md[field]]
    for name in ("rgb.png","depth_m.npy","calibration.json","visible_points_world_m.npy"):
        f1, f2 = (p/"scans/scan_01"/name for p in (b,d))
        if f1.read_bytes() != f2.read_bytes():
            mismatched.append(name)
    if sb != sd:
        mismatched.append("initial RGB-D detections")
    if mismatched:
        raise RuntimeError(f"{b.parent.name} mismatch: {mismatched}")
    assert mb["force_limits_n"] == [2.4,3.0] and mb["model_nu"] == 29 and mb["tactile_sensors"] == 5
    return dict(case=b.parent.name, matched=True, checked=list(PORTABLE),
                identical_initial_rgbd=True, collision_count=len(mb["collision_geoms"]), mass_kg=mb["mass_kg"],
                run_folders={"B":str(b), "D":str(d)}, protocol_sha256={"B":mb["protocol_sha256"], "D":md["protocol_sha256"]},
                code_sha256={"B":mb["code_sha256"], "D":md["code_sha256"]})


def candidate_figure(folder, track, path):
    audit_path = track/"adaptive_candidates.json"
    if not audit_path.is_file():
        return False
    audit = load(audit_path)
    with np.load(track/"observed_surface.npz") as raw:
        point = raw["points_world_m"]
        risk = raw["risk_mask"]
    center = np.array(audit["center_world_m"])
    points = 1000*(point-center)
    model = mujoco.MjModel.from_xml_path(str(folder/"scene.xml"))
    data = mujoco.MjData(model)
    wrist = model.site("wave_wrist_site").id
    tips = [model.site(f"wave_left_{finger}_fingertip").id for finger in DIGITS]
    fig, axes = plt.subplots(2, 4, figsize=(13, 7), layout="constrained", sharex=True, sharey=True)
    for pos, node in enumerate(audit["candidates"]):
        ax = axes.ravel()[pos]
        ax.scatter(points[::4,0],points[::4,1],s=4,c="#c4d2cd",edgecolors="none", rasterized=True)
        ax.scatter(points[risk,0][::3],points[risk,1][::3],s=5,c="#e0ad7e",edgecolors="none",alpha=.6)
        if "arm_qpos_rad" in node and "preshape_hand_qpos_rad" in node:
            data.qpos[:29] = [*node["arm_qpos_rad"],*node["preshape_hand_qpos_rad"]]
            mujoco.mj_kinematics(model,data)
            joints = 1000*(data.site_xpos[[wrist,*tips]]-center)
            for i, one in enumerate(joints[1:]):
                ax.plot([joints[0,0],one[0]],[joints[0,1],one[1]],color=COLORS[i],lw=.9,alpha=.72)
                ax.plot(*one[:2],marker="s",mec=COLORS[i],mfc="white",ms=4)
            ax.plot(*joints[0,:2],marker="+",c="#20282b",ms=10)
        for i, contact in enumerate(node["contacts"]):
            xyz = 1000*(np.asarray(contact["xyz_m"])-center)
            n = np.asarray(contact["inward_normal"])*8.
            ax.plot(*xyz[:2],marker="o",mec=COLORS[i],mfc=COLORS[i] if contact["visible_evidence"] else "white",ms=4)
            ax.arrow(*xyz[:2],*n[:2],width=.30,length_includes_head=True,color=COLORS[i],alpha=.8)
        suffix = "Selected" if node["id"] == audit["selected"] else "Feasible" if node["executable"] else "Rejected"
        ax.set_title(node["id"].replace("_"," ")+"\n"+suffix,fontsize=10,
                     color="#11776c" if node["executable"] else "#59636a")
        ax.set_aspect("equal")
        if node["id"] == audit["selected"]:
            for spine in ax.spines.values():
                spine.set_color("#119383")
                spine.set_linewidth(2)
        ax.grid(alpha=.2)
    profile = axes.ravel()[-1]
    profile.remove()
    profile = fig.add_subplot(2,4,8)
    profile.plot(np.array(audit["width_stations_m"])*1000,np.array(audit["width_profile_m"])*1000,"o-",color="#11776c",ms=4)
    profile.axvline(audit["preferred_s_m"]*1000,color="#d47143",lw=1,ls="--",label="Preferred region")
    profile.set(xlabel="Long-axis station (mm)",ylabel="Observed width (mm)",title="Fruit width profile")
    profile.legend(fontsize=7)
    profile.grid(alpha=.2)
    fig.supxlabel("World X from RGB-D center (mm)   ·   squares: fingertip pose   ·   circles/arrows: predicted contact and inward direction")
    fig.supylabel("World Y from RGB-D center (mm)")
    fig.suptitle(folder.parent.name + " · visible RGB-D cloud and candidate geometry",fontsize=15,weight="bold")
    fig.savefig(path,dpi=175)
    plt.close(fig)
    return True


def curve_figure(folder, records, path):
    fig, panels = plt.subplots(2, 2, figsize=(13, 6.5), layout="constrained", sharex="col")
    for col, (strategy, (memo, _, trace, force)) in enumerate(records.items()):
        top, bottom = panels[:,col]
        top.set_title(strategy + ("  ·  Full cycle passed" if memo["passed"] else "  ·  "+str(memo["failure_phase"])), loc="left")
        time = numbers(trace,"time_s")
        if not len(time):
            top.text(.15,.50,"No motion trials",transform=top.transAxes)
            continue
        for digit, color in zip(DIGITS, COLORS, strict=True):
            top.plot(time, numbers(trace,f"ball_normal_{digit}_n"),c=color,lw=1.25,label=digit)
        top.axhline(2.4, color="#ad7331",lw=.8,ls="--",label="2.40 N soft")
        top.axhline(3.0,color="#a83b39",lw=.8,ls=":",label="3.00 N hard")
        top.set_ylim(bottom=-.07)
        bottom.plot(time,numbers(trace,"ball_table_normal_n"),c="#466682",lw=1.4,label="Table normal")
        bottom.plot(time,numbers(trace,"hand_vertical_support_n"),c="#118977",lw=1.2,label="Hand vertical")
        slip_axis = bottom.twinx()
        slip_axis.plot(time,numbers(trace,"relative_slip_mm"),c="#b75b44",lw=.8,alpha=.8,label="Wrist relative slip")
        slip_axis.set_ylabel("Slip (mm)",color="#ab503a")
        for name,color in PHASE_COLORS.items():
            selected = [i for i, r in enumerate(trace) if r["phase"] == name]
            if not selected:
                continue
            for ax in (top,bottom):
                ax.axvspan(time[selected[0]], time[selected[-1]],color=color,alpha=.14,lw=0)
            end = time[selected[-1]]
            start = time[selected[0]]
            if end - start > .9:
                top.text((start+end)/2,.97,name,ha="center",va="top",fontsize=7,transform=top.get_xaxis_transform())
        top.set_ylabel("Pad–fruit normal (N)")
        bottom.set(xlabel="Simulation time (s)",ylabel="Support force (N)")
        top.legend(loc="upper left",bbox_to_anchor=(0,-.03),ncol=4,fontsize=7)
        bottom.legend(loc="upper left",fontsize=8)
        top.grid(axis="y",alpha=.20)
        bottom.grid(axis="y",alpha=.20)
    fig.suptitle(folder.name+" · measured finger force, support and slip",fontsize=15,weight="bold")
    fig.savefig(path,dpi=170)
    plt.close(fig)


def layout_figure(result, path):
    _, track, trace, _ = result
    lines = rows(track/"contact_pairs.csv")
    if not lines or not trace:
        return False
    times = numbers(trace,"time_s")
    hold = [i for i,r in enumerate(trace) if r["phase"] == "HOLD"]
    loaded = np.array([int(r["tip_count"]) for r in trace])
    loadable = np.flatnonzero(loaded == loaded.max())
    if not len(loadable) or loaded.max() == 0:
        return False
    index = hold[len(hold)//2] if hold else int(loadable[-1])
    center = np.array([float(trace[index][f"ball_m_{axis}"]) for axis in "xyz"])
    contact = [row for row in lines if abs(float(row["time_s"])-times[index])<1e-9]
    fig, axes = plt.subplots(1, 2, figsize=(9.7, 4), layout="constrained")
    for i,digit in enumerate(DIGITS):
        name = f"wave_left_{digit}_fingertip_collision"
        paired = []
        for row in contact:
            a,b = row["geom_a"],row["geom_b"]
            if name not in (a,b) or not (a.startswith("fruit_01_collision") or b.startswith("fruit_01_collision")):
                continue
            force = float(row["normal_n"])
            if force <= 0:
                continue
            p = 1000*(np.array([float(row[f"point_m_{axis}"]) for axis in "xyz"])-center)
            n = np.array([float(row[f"normal_world_{axis}"]) for axis in "xyz"]) * (1 if a == name else -1)
            paired.append((p,n,force))
        for k,(p,n,f) in enumerate(paired):
            for ax, j, label_axis in zip(axes,(1,2),("Y","Z"),strict=True):
                ax.plot(p[0],p[j],"o",ms=4+min(3*f,8),color=COLORS[i],label=digit if k == 0 else None)
                ax.arrow(p[0],p[j],n[0]*f*7,n[j]*f*7,color=COLORS[i],
                         width=.28,length_includes_head=True)
                ax.set(xlabel="X from fruit body origin (mm)",ylabel=f"{label_axis} from fruit body origin (mm)")
    for ax in axes:
        ax.axhline(0,color="#99a5a1",lw=.7)
        ax.axvline(0,color="#99a5a1",lw=.7)
        ax.set_xlim(-55,55)
        ax.set_ylim(-55,55)
        ax.set_aspect("equal")
        ax.grid(alpha=.2)
        ax.legend(fontsize=7,loc="upper right")
    meta = result[0]
    fig.suptitle(f"{meta['case']} · {meta['strategy']} · measured contact at {times[index]:.3f} s ({trace[index]['phase']})")
    fig.savefig(path,dpi=175)
    plt.close(fig)
    return True


def analyze(root, d_folder, thin_d_folder=None):
    out = root/"figures"
    out.mkdir(exist_ok=True)
    recorded = root/"paired_runs"
    adaptive = root/d_folder
    audits, summary, table = [], {}, []
    for case in PHYSICAL:
        d_source = root/thin_d_folder if thin_d_folder and case == "scan002_thin_fixture" else adaptive
        runs = {"B": recorded/case/"B", "D": d_source/case/"D"}
        audits.append(fixture_audit(*runs.values()))
        comparison = {tag:trace_report(folder) for tag,folder in runs.items()}
        summary[case] = {tag: record[0] for tag,record in comparison.items()}
        curve_figure(recorded/case, comparison, out / f"{case}_force_transfer.png")
        candidate_figure(runs["D"], comparison["D"][1], out/f"{case}_candidates.png")
        for tag, rec in comparison.items():
            memo = rec[0]
            layout_figure(rec,out/f"{case}_{tag}_contact_layout.png")
            fields = ("case","strategy","run_folder","passed","failure_phase","failure_reason","candidate","candidate_count",
                      "eligible_candidates","planning_wall_s","support_weight_n","lift_slip_mm","hold_passed","hold_s",
                      "hold_slip_mm","transport_passed","placement_passed","placement_margin_mm","contact_loss_events",
                      "minimum_arm_position_margin_rad","minimum_hand_position_margin_rad","max_arm_actuator_utilization",
                      "max_hand_actuator_utilization","saturation_any_sample_count","safe_stop","abnormal_collisions")
            table.append({**{key:memo[key] for key in fields}, "transfer_time_s":memo["transfer"]["transfer_time_s"],
                          **{f"{digit}_peak_n":memo["finger"][digit]["peak_n"] for digit in DIGITS}})
    workspace = adaptive/"scan001_workspace/D"
    candidate_figure(workspace,workspace/"workspace",out/"scan001_workspace_candidates.png")
    write_json(root/"pair_consistency.json", audits)
    write_json(root/"metrics.json",summary)
    save_rows(root/"paired_results.csv",table)
    print("Matched experiments and measured plots:",root)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output",type=Path,default=OUTPUT)
    p.add_argument("--d-folder",default="completed_runs")
    p.add_argument("--thin-d-folder")
    args = p.parse_args()
    analyze(args.output.resolve(),args.d_folder,args.thin_d_folder)


if __name__ == "__main__":
    main()
