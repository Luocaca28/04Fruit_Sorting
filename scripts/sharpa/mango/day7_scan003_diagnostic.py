"""Offline analysis of the three existing scan_003 lift failures."""

import argparse
from collections import defaultdict
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import mujoco
import numpy as np

from day7_analysis import ACTIVE_N, DIGITS, load, rows, save_csv, save_json, signal


def vec(row, prefix, axes="xyz"):
    return np.array([float(row[f"{prefix}_{axis}"]) for axis in axes])


def unit(vector):
    magnitude = np.linalg.norm(vector)
    return vector / magnitude if magnitude else None


def opposition(contacts, com):
    result = []
    for digit in DIGITS[1:]:
        if "thumb" not in contacts or digit not in contacts:
            continue
        thumb, other = contacts["thumb"], contacts[digit]
        a, b = np.asarray(thumb["point_m"]), np.asarray(other["point_m"])
        axis = b-a
        u = np.clip((com-a)@axis/(axis@axis), 0., 1.) if np.any(axis) else 0.
        result.append(dict(other=digit, normal_cosine=float(np.dot(thumb["normal_into_fruit"],
                           other["normal_into_fruit"])), contact_separation_mm=float(1000*np.linalg.norm(axis)),
                           com_distance_to_segment_mm=float(1000*np.linalg.norm(com-a-u*axis))))
    return result


def reconstruct(folder):
    model = mujoco.MjModel.from_xml_path(str(folder / "grasp.xml"))
    data = mujoco.MjData(model)
    body = model.body("test_fruit").id
    wrist = model.site("wave_wrist_site").id
    config = load(folder / "trial_config.json")
    target = load(folder / "grasp_target.json")
    geometry = load(folder / "scene_geometry.json")
    wrist_reference = np.array(geometry["hover_wrist_m"]) - [0, 0, geometry["hover_raise_from_grasp_m"]]
    trace = rows(folder / "grasp_trajectory.csv")
    finger = rows(folder / "grasp_contact_force.csv")
    lift = [r for r in trace if r["phase"] == "LIFT"]
    at_time = defaultdict(list)
    for contact in rows(folder / "grasp_contact_pairs.csv"):
        if contact["geom_a"] == "fruit_collision" or contact["geom_b"] == "fruit_collision":
            at_time[contact["time_s"]].append(contact)
    finger_at_time = {r["time_s"]: r for r in finger}
    first_lift = trace.index(lift[0])
    snapshots = {}
    contact_rows = []
    joint_rows = []
    selection = {
        "before_lift": trace[first_lift-1],
        "peak_clearance": max(lift, key=lambda r: float(r["ball_clearance_mm"])),
        "peak_pad_force_during_lift": max(lift, key=lambda r: max(float(r[f"ball_normal_{d}_n"]) for d in DIGITS)),
        "last_lift_sample": lift[-1],
    }
    for tag, frame in selection.items():
        data.qpos[:29] = [float(frame[f"qpos_{model.joint(i).name}_rad"]) for i in range(29)]
        data.qvel[:29] = [float(frame[f"qvel_{model.joint(i).name}_rad_s"]) for i in range(29)]
        data.ctrl[:] = [float(frame[f"ctrl_{model.actuator(i).name}_rad"]) for i in range(29)]
        data.qpos[29:36] = np.r_[vec(frame, "ball_m"), vec(frame, "ball_quat", "wxyz")]
        mujoco.mj_forward(model, data)
        com = data.xipos[body].copy()
        wrist_position = data.site_xpos[wrist].copy()
        force_row = finger_at_time[frame["time_s"]]
        force = np.array([float(force_row[f"pad_net_force_{axis}_n"]) for axis in "xyz"])
        torque = np.array([float(force_row[f"pad_net_torque_{axis}_nm"]) for axis in "xyz"])
        origin = np.array(target["center_world_m"])
        if frame["phase"] == "LIFT":
            origin += wrist_position-wrist_reference
        tau_com = torque + np.cross(origin-com, force)
        accum = defaultdict(list)
        for row in at_time[frame["time_s"]]:
            a_is_fruit = row["geom_a"] == "fruit_collision"
            other = row["geom_b"] if a_is_fruit else row["geom_a"]
            digit = next((d for d in DIGITS if other == f"wave_left_{d}_fingertip_collision"), None)
            if digit is None or float(row["normal_n"]) <= 0:
                continue
            accum[digit].append((float(row["normal_n"]), vec(row, "point_m"),
                                 (-1 if a_is_fruit else 1)*vec(row, "normal_world")))
        per_pad = {}
        for digit, parts in accum.items():
            total = sum(p[0] for p in parts)
            if total <= ACTIVE_N:
                continue
            point = sum(p[0]*p[1] for p in parts)/total
            normal = unit(sum(p[0]*p[2] for p in parts))
            pad_force = [float(force_row[f"pad_force_{digit}_{axis}_n"]) for axis in "xyz"]
            per_pad[digit] = dict(normal_n=total, point_m=point.tolist(), normal_into_fruit=normal.tolist(),
                                  point_relative_to_com_mm=(1000*(point-com)).tolist(), force_on_fruit_n=pad_force)
            contact_rows.append(dict(run=folder.name, snapshot=tag, time_s=float(frame["time_s"]), digit=digit,
                                     **per_pad[digit]))
        positions = data.qpos[7:29]
        joint_ranges = model.jnt_range[7:29]
        margins = np.min(np.column_stack((positions-joint_ranges[:, 0],
                                          joint_ranges[:, 1]-positions)), axis=1)
        forces = data.actuator_force[7:29]
        limits = model.actuator_forcerange[7:29]
        near_force_limit = np.where(forces >= 0, forces / limits[:, 1], forces / limits[:, 0])
        for i in range(22):
            joint_rows.append(dict(run=folder.name, snapshot=tag, joint=model.joint(i+7).name,
                                   qpos_rad=float(positions[i]), ctrl_rad=float(data.ctrl[i+7]),
                                   range_low_rad=float(joint_ranges[i, 0]), range_high_rad=float(joint_ranges[i, 1]),
                                   nearest_range_margin_rad=float(margins[i]),
                                   reconstructed_actuator_force_nm=float(forces[i]),
                                   actuator_force_limit_fraction=float(near_force_limit[i])))
        snapshots[tag] = dict(time_s=float(frame["time_s"]), active_digits=list(per_pad),
                              actual_clearance_mm=float(frame["ball_clearance_mm"]),
                              slip_mm=float(frame["relative_slip_mm"]),
                              table_support_n=float(frame["ball_table_normal_n"]),
                              fruit_com_m=com.tolist(),
                              com_offset_from_rgbd_target_mm=(1000*(com-np.array(target["center_world_m"]))).tolist(),
                              com_offset_from_wrist_carried_target_mm=(1000*(com-origin)).tolist(),
                              wrist_to_com_distance_mm=float(1000*np.linalg.norm(com-wrist_position)),
                              pad_net_force_world_n=force.tolist(),
                              pad_point_force_torque_about_com_nm=tau_com.tolist(), pads=per_pad,
                              thumb_opposition=opposition(per_pad, com),
                              close_to_joint_limit=[model.joint(i+7).name for i in np.flatnonzero(margins < .015)],
                              actuator_limit_fraction_max=float(near_force_limit.max()))
    return dict(historical_path=str(folder), mass_kg=float(model.body_mass[body]),
                settled_weight_n=target["support_weight_N"], trial_arguments=config,
                failure=load(folder / "metrics.json")["error"], snapshots=snapshots), lift, contact_rows, joint_rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--history", type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    diagnostics, links, joints = [], [], []
    fig, axes = plt.subplots(3, 3, figsize=(12, 8), constrained_layout=True)
    for i, key in enumerate(("boundary003", "boundary003_slow", "boundary003_pad_reserve")):
        diagnostic, lift, contacts, joint_rows = reconstruct(args.history / key)
        diagnostics.append(diagnostic)
        links.extend(contacts)
        joints.extend(joint_rows)
        t = signal(lift, "time_s")-float(lift[0]["time_s"])
        a, b, c = axes[i]
        for digit in DIGITS:
            a.plot(t, signal(lift, f"ball_normal_{digit}_n"), lw=.9, label=digit)
        a.axhline(2.4, ls="--", lw=.7, color="#777777")
        a.set(ylabel=f"{key}\nPad force (N)")
        b.plot(t, signal(lift, "ball_table_normal_n"), label="table", color="#b07840")
        b.plot(t, signal(lift, "hand_vertical_support_n"), label="hand", color="#187580")
        b.axhline(diagnostic["settled_weight_n"], lw=.7, ls=":", color="#777777")
        b.set_ylabel("Vertical support (N)")
        c.plot(t, signal(lift, "relative_slip_mm"), color="#187580", label="slip")
        c.plot(t, signal(lift, "ball_clearance_mm"), color="#b07840", label="clearance")
        c.set_ylabel("Slip / clearance (mm)")
        if i == 0:
            a.legend(loc="upper left", ncol=2, fontsize=8)
            b.legend(loc="upper right", fontsize=8)
            c.legend(loc="upper left", fontsize=8)
        if i == 2:
            for ax in axes[i]:
                ax.set_xlabel("Time from first lift sample (s)")
    save_json(args.output / "scan003_diagnostics.json", diagnostics)
    save_csv(args.output / "scan003_contact_snapshots.csv", links)
    save_csv(args.output / "scan003_joint_snapshots.csv", joints)
    fig.savefig(args.output / "scan003_support_transfer.png", dpi=180)
    plt.close(fig)


if __name__ == "__main__":
    main()
