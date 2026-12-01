"""Stage, contact, and measured-joint diagnostics for fine tuning."""

import json
import csv

import numpy as np

from grasp_roll_v2 import DIGITS, columns, read_rows

STAGES = {
    "APPROACH": ("APPROACH", "PRE_TOUCH"),
    "FIRST_CONTACT": ("PROBE", "CONTACT_CONFIRMED"),
    "WRAP": ("WRAP", "GRASP_STABLE"),
    "LIFT": ("LIFT",),
    "TRANSPORT": ("TRANSPORT",),
    "PLACE": ("PLACE",),
    "RELEASE": ("RELEASE",),
}


def finite_differences(actual_qpos, dt):
    """Unfiltered velocity, acceleration, and jerk from actual joint positions."""
    velocity = np.diff(actual_qpos, axis=0)/dt
    acceleration = np.diff(velocity, axis=0)/dt
    jerk = np.diff(acceleration, axis=0)/dt
    return velocity, acceleration, jerk


def aligned_joint_derivatives(actual_qpos, dt):
    """Align backward differences to sample time; unavailable values stay NaN."""
    count, joints = actual_qpos.shape
    velocity = np.full((count, joints), np.nan)
    acceleration = np.full((count, joints), np.nan)
    jerk = np.full((count, joints), np.nan)
    velocity[1:] = np.diff(actual_qpos, axis=0)/dt
    acceleration[2:] = np.diff(velocity[1:], axis=0)/dt
    jerk[3:] = np.diff(acceleration[2:], axis=0)/dt
    return velocity, acceleration, jerk


def xy_stage_motion(xy):
    distance = 1000*np.linalg.norm(xy-xy[0], axis=1)
    return dict(max_from_stage_start_mm=float(np.max(distance)),
                end_from_stage_start_mm=float(distance[-1]))


def _kinematics(qpos, dt):
    if len(qpos) < 4:
        return {}
    velocity, acceleration, jerk = finite_differences(qpos, dt)
    result = {}
    for label, segment in (("arm", slice(0, 7)), ("hand", slice(7, 29))):
        for quantity, values in (("speed_rad_s", velocity),
                                 ("accel_rad_s2", acceleration),
                                 ("jerk_rad_s3", jerk)):
            actual = np.abs(values[:, segment])
            result[f"p99_{label}_{quantity}"] = float(np.percentile(actual, 99))
            result[f"max_{label}_{quantity}"] = float(np.max(actual))
    return result


def analyze(folder):
    trajectory = read_rows(folder/"grasp_trajectory.csv")
    force = read_rows(folder/"grasp_contact_force.csv")
    events = read_rows(folder/"grasp_events.csv")
    time = columns(trajectory, ["time_s"])[:, 0]
    dt = float(np.median(np.diff(time)))
    xy = columns(trajectory, ["ball_m_x", "ball_m_y"])
    height = columns(trajectory, ["ball_m_z"])[:, 0]
    qnames = [key for key in trajectory[0] if key.startswith("qpos_") and key.endswith("_rad")]
    if len(qnames) != 29:
        raise ValueError(f"Expected 29 measured joint coordinates, got {len(qnames)}")
    qpos = columns(trajectory, qnames)
    normal = columns(force, [f"normal_{digit}_n" for digit in DIGITS])
    net_xy = columns(force, ["pad_net_force_x_n", "pad_net_force_y_n"])
    torque = columns(force, ["pad_net_torque_nm"])[:, 0]
    table = columns(trajectory, ["ball_table_normal_n"])[:, 0]
    clearance = columns(trajectory, ["ball_clearance_mm"])[:, 0]
    vz = columns(trajectory, ["ball_v_m_s_z"])[:, 0]
    relative = columns(trajectory, [f"ball_rel_wrist_m_{axis}" for axis in "xyz"])
    stages = {}
    for label, phases in STAGES.items():
        index = np.flatnonzero([row["phase"] in phases for row in trajectory])
        if not len(index):
            continue
        n = normal[index]
        x = xy[index]
        r = relative[index]
        stage = dict(start_s=float(time[index[0]]), end_s=float(time[index[-1]]),
                     duration_s=float(len(index)*dt),
                     max_xy_from_initial_mm=float(1000*np.max(np.linalg.norm(x-xy[0], axis=1))),
                     max_relative_motion_mm=float(1000*np.max(np.linalg.norm(r-r[0], axis=1))),
                     peak_finger_normal_n=float(np.max(n)),
                     max_finger_force_rate_n_s=float(np.max(np.abs(np.diff(n, axis=0))/dt)),
                     max_table_normal_n=float(np.max(table[index])),
                     max_table_force_rate_n_s=float(np.max(np.abs(np.diff(table[index]))/dt)),
                     max_net_horizontal_force_n=float(np.max(np.linalg.norm(net_xy[index], axis=1))),
                     max_pad_torque_nm=float(np.max(torque[index])),
                     self_contact_steps=sum(float(trajectory[i]["hand_self_normal_n"]) > .001 for i in index),
                     nonpad_contact_steps=sum(float(trajectory[i]["ball_nonpad_normal_n"]) > .001 for i in index))
        stage.update(xy_stage_motion(x))
        stage.update(_kinematics(qpos[index], dt))
        if label == "RELEASE":
            stage["max_downward_speed_m_s"] = float(max(0., -np.min(vz[index])))
            stage["max_ball_drop_from_start_mm"] = float(max(0., 1000*(height[index[0]]-np.min(height[index]))))
            stage["min_table_normal_n"] = float(np.min(table[index]))
        stages[label] = stage
    place_index = np.flatnonzero([row["phase"] == "PLACE" for row in trajectory])
    impact_index = int(place_index[np.argmax(table[place_index])]) if len(place_index) else None
    contact_index = next((i for i, row in enumerate(trajectory) if int(row["tip_count"]) > 0), None)
    three_index = (next((i for i in range(contact_index, len(trajectory))
                         if int(trajectory[i]["tip_count"]) >= 3), None)
                   if contact_index is not None else None)
    early = slice(contact_index, three_index+1) if three_index is not None else slice(0, 0)
    kinematics_all = _kinematics(qpos, dt)
    return dict(complete=events[-1]["event"] == "complete", error=(events[-1]["reason"]
                if events[-1]["event"] == "failure" else ""), duration_s=float(time[-1]),
                stages=stages, actual_joint_kinematics=kinematics_all,
                max_pre_lift_xy_mm=max((stages[s]["max_xy_from_initial_mm"]
                                       for s in ("FIRST_CONTACT", "WRAP") if s in stages), default=None),
                first_contact_to_three_fingers=dict(
                    start_s=float(time[contact_index]) if contact_index is not None else None,
                    three_fingers_s=float(time[three_index]) if three_index is not None else None,
                    horizontal_pad_impulse_ns=(dt*np.sum(net_xy[early], axis=0)).tolist(),
                    max_horizontal_pad_force_n=float(np.max(np.linalg.norm(net_xy[early], axis=1)))
                    if three_index is not None else None,
                    max_pad_torque_nm=float(np.max(torque[early])) if three_index is not None else None),
                place_impact=(dict(time_s=float(time[impact_index]),
                                   table_normal_n=float(table[impact_index]),
                                   ball_clearance_mm=float(clearance[impact_index]),
                                   ball_vertical_velocity_m_s=float(vz[impact_index]))
                              if impact_index is not None else None),
                peak_finger_normal_n=dict(zip(DIGITS, map(float, np.max(normal, axis=0)))),
                peak_finger_force_rate_n_s=dict(zip(DIGITS, map(float, np.max(np.abs(np.diff(normal, axis=0))/dt, axis=0)))))


def write_analysis(folder, baseline, cfg):
    """Write stage comparison, measured-joint diagnostics, and static figures."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    old, new = analyze(baseline), analyze(folder)
    package = dict(baseline=old, refined=new, config=cfg)
    (folder/"stage_comparison.json").write_text(json.dumps(package, indent=2)+"\n")
    lines = ["# 五指抓取精修对照", "", "基线为已通过的 humanlike_optimization，精修为独立目录。两者使用相同 Panda、Sharpa Wave、150 g/35 mm 自由刚体球、重力、摩擦及接触参数。", "",
             f"基线完成：{old['complete']}；精修完成：{new['complete']}。", "",
             "| 阶段 | 基线 XY 阶段内最大位移 (mm) | 精修 (mm) | 基线力峰 (N) | 精修 (N) | 基线台面峰 (N) | 精修 (N) |", "| --- | ---: | ---: | ---: | ---: | ---: | ---: |"]
    for stage in STAGES:
        if stage not in old["stages"] or stage not in new["stages"]:
            continue
        a, b = old["stages"][stage], new["stages"][stage]
        lines.append(f"| {stage} | {a['max_from_stage_start_mm']:.3f} | {b['max_from_stage_start_mm']:.3f} | {a['peak_finger_normal_n']:.3f} | {b['peak_finger_normal_n']:.3f} | {a['max_table_normal_n']:.3f} | {b['max_table_normal_n']:.3f} |")
    lines += ["", "| 全程指标 | 基线 | 精修 |", "| --- | ---: | ---: |"]
    fields = [("抓取前最大 XY 偏移 (mm)", "max_pre_lift_xy_mm"),
              ("台面接触峰值 (N)", "place_impact", "table_normal_n"),
              ("全程拇指峰值 (N)", "peak_finger_normal_n", "thumb"),
              ("拇指最大逐步力变化率 (N/s)", "peak_finger_force_rate_n_s", "thumb")]
    for item in fields:
        label, key, *sub = item
        a, b = old[key], new[key]
        if sub:
            a, b = a[sub[0]], b[sub[0]]
        lines.append(f"| {label} | {a:.4f} | {b:.4f} |")
    for stage in ("PLACE", "RELEASE"):
        if stage in old["stages"] and stage in new["stages"]:
            for key in ("max_relative_motion_mm", "max_table_normal_n", "max_table_force_rate_n_s",
                        "max_finger_force_rate_n_s"):
                lines.append(f"| {stage} {key} | {old['stages'][stage][key]:.4f} | {new['stages'][stage][key]:.4f} |")
    lines += ["", "## 实测关节轨迹（qpos 两毫秒差分）", "",
              "以下量由 29 个实际关节 qpos 差分计算，非控制命令。jerk 未平滑，接触瞬态会放大极值。", "",
              "| 全程 p99 | 基线 | 精修 |", "| --- | ---: | ---: |"]
    for key in ("p99_arm_speed_rad_s", "p99_arm_accel_rad_s2", "p99_arm_jerk_rad_s3",
                "p99_hand_speed_rad_s", "p99_hand_accel_rad_s2", "p99_hand_jerk_rad_s3"):
        lines.append(f"| {key} | {old['actual_joint_kinematics'][key]:.4f} | {new['actual_joint_kinematics'][key]:.4f} |")
    lines += ["", "## 接触与安全", "",
              f"第一次接触至三指接触的水平指尖合力冲量：基线 {old['first_contact_to_three_fingers']['horizontal_pad_impulse_ns']} Ns，精修 {new['first_contact_to_three_fingers']['horizontal_pad_impulse_ns']} Ns。",
              f"该区间精修版最大水平合力 {new['first_contact_to_three_fingers']['max_horizontal_pad_force_n']:.3f} N、最大指尖合力矩 {new['first_contact_to_three_fingers']['max_pad_torque_nm']:.4f} Nm；由于成功方案保留原闭合逻辑，初始不平衡与抓取前偏移未下降。2 mm 尝试目标未达成。",
              "最终配置的 pinky_preopposition_fraction=1、refined_balance_gain=0、腕部对位偏置为零；新增拇指对向事件只用于诊断，没有改变抓取初期控制。先前尝试改变这些参数的失败或退化试跑均保留。",
              f"精修版 PLACE 台面反力峰值发生于 {new['place_impact']['time_s']:.3f} s，球底距台面 {new['place_impact']['ball_clearance_mm']:.3f} mm，竖直速度 {new['place_impact']['ball_vertical_velocity_m_s']:.4f} m/s。",
              f"权衡：PLACE 相对腕部运动代理量从 {old['stages']['PLACE']['max_relative_motion_mm']:.3f} mm 增至 {new['stages']['PLACE']['max_relative_motion_mm']:.3f} mm；RELEASE 由 {old['stages']['RELEASE']['max_relative_motion_mm']:.3f} mm 降至 {new['stages']['RELEASE']['max_relative_motion_mm']:.3f} mm。",
              "force_rate_alert_n_s 是基线接触力变化率约 99.9 百分位的可配置诊断标记，不是水果损伤阈值。力保护仍由继承的可配置软/中止阈值执行。",
              "刚体接触穿透量和工程力阈值均不能证明真实水果无损。", ""]
    pilots = sorted(folder.glob("pilot_*/basic_metrics.json"))
    if pilots:
        lines += ["## 保留的试跑与权衡", ""]
        for path in pilots:
            p = json.loads(path.read_text())
            lines.append(f"- {path.parent.name}: complete={p['complete']}, prelift XY={p['max_pre_lift_xy_shift_mm']:.3f} mm, reason={p['error'] or 'none'}")
        lines.append("")
    lines += ["## 复现", "", "```bash",
              "LD_LIBRARY_PATH=/home/lyc/anaconda3/envs/fruit_mujoco/lib/osmesa MUJOCO_GL=osmesa /home/lyc/anaconda3/envs/fruit_mujoco/bin/python scripts/sharpa/fruit_grasp/grasp_humanlike_refined.py",
              "```", ""]
    (folder/"refinement_report.md").write_text("\n".join(lines), encoding="utf-8")

    rows = []
    for name, result in (("baseline", old), ("refined", new)):
        for stage, data in result["stages"].items():
            rows.append(dict(run=name, stage=stage, **data))
    names = list(dict.fromkeys(key for row in rows for key in row))
    with (folder/"stage_metrics.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=names)
        writer.writeheader()
        writer.writerows(rows)

    trajectory = read_rows(folder/"grasp_trajectory.csv")
    forces = read_rows(folder/"grasp_contact_force.csv")
    qnames = [key for key in trajectory[0] if key.startswith("qpos_") and key.endswith("_rad")]
    qpos = columns(trajectory, qnames)
    dt = float(np.median(np.diff(columns(trajectory, ["time_s"])[:, 0])))
    velocity, acceleration, jerk = aligned_joint_derivatives(qpos, dt)
    normals = columns(forces, [f"normal_{digit}_n" for digit in DIGITS])
    rates = np.vstack((np.zeros((1, 5)), np.diff(normals, axis=0)/dt))
    diagnostics = []
    for i, row in enumerate(trajectory):
        record = dict(time_s=row["time_s"], stage=row["phase"],
                      ball_xy_shift_mm=forces[i]["ball_xy_shift_mm"],
                      relative_slip_mm=forces[i]["relative_slip_mm"],
                      table_normal_n=row["ball_table_normal_n"],
                      pad_net_force_x_n=forces[i]["pad_net_force_x_n"],
                      pad_net_force_y_n=forces[i]["pad_net_force_y_n"],
                      pad_net_torque_nm=forces[i]["pad_net_torque_nm"])
        for label, segment in (("arm", slice(0, 7)), ("hand", slice(7, 29))):
            for key, values in (("max_actual_speed_rad_s", velocity),
                                ("max_actual_accel_rad_s2", acceleration),
                                ("max_actual_jerk_rad_s3", jerk)):
                actual = np.abs(values[i, segment])
                record[f"{label}_{key}"] = (float(np.max(actual))
                                             if np.isfinite(actual).all() else "")
        for finger, digit in enumerate(DIGITS):
            record[f"force_rate_{digit}_n_s"] = float(rates[i, finger])
            record[f"peak_so_far_{digit}_n"] = float(np.max(normals[:i+1, finger]))
        diagnostics.append(record)
    with (folder/"refined_diagnostics.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(diagnostics[0]))
        writer.writeheader()
        writer.writerows(diagnostics)

    fig, axes = plt.subplots(3, 1, figsize=(12, 9), sharex=False)
    for name, path in (("baseline", baseline), ("refined", folder)):
        trows = read_rows(path/"grasp_trajectory.csv")
        time = columns(trows, ["time_s"])[:, 0]
        xy = columns(trows, ["ball_m_x", "ball_m_y"])
        axes[0].plot(time, 1000*np.linalg.norm(xy-xy[0], axis=1), label=name)
        table = columns(trows, ["ball_table_normal_n"])[:, 0]
        axes[1].plot(time, table, label=name)
        rel = columns(trows, [f"ball_rel_wrist_m_{axis}" for axis in "xyz"])
        mask = np.array([r["phase"] in ("PLACE", "RELEASE") for r in trows])
        axes[2].plot(time[mask], 1000*np.linalg.norm(rel[mask]-rel[mask][0], axis=1), label=name)
    axes[0].set_ylabel("XY from initial (mm); transport is intentional")
    axes[1].set_ylabel("Fruit-table normal (N)")
    axes[2].set_ylabel("PLACE/RELEASE relative motion (mm)")
    axes[2].set_xlabel("Simulation time (s)")
    for axis in axes:
        axis.grid(alpha=.25)
        axis.legend()
    fig.tight_layout()
    fig.savefig(folder/"refined_displacement_placement.png", dpi=150)
    plt.close(fig)

    fig, axes = plt.subplots(5, 1, figsize=(12, 10), sharex=True)
    for name, path, style in (("baseline", baseline, ":"), ("refined", folder, "-")):
        frows = read_rows(path/"grasp_contact_force.csv")
        time = columns(frows, ["time_s"])[:, 0]
        for i, digit in enumerate(DIGITS):
            f = columns(frows, [f"touch_{digit}_n"])[:, 0]
            axes[i].plot(time, f, style, linewidth=1, label=name)
            if name == "refined":
                peak = int(np.argmax(f))
                axes[i].plot(time[peak], f[peak], marker="o", color="red", markersize=3)
        axes[0].legend()
    for i, digit in enumerate(DIGITS):
        axes[i].axhline(cfg["soft_force_n"], color="red", linestyle="--", alpha=.5)
        axes[i].set_ylabel(f"{digit} N")
        axes[i].grid(alpha=.2)
    axes[-1].set_xlabel("Simulation time (s)")
    fig.tight_layout()
    fig.savefig(folder/"refined_five_finger_forces.png", dpi=150)
    plt.close(fig)
    return package
