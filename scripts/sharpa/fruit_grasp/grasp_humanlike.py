"""Independent V2 controller experiment for coordinated five-finger grasping."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np

from grasp_roll_v2 import (Grasp as V2Grasp, DIGITS, HERE, OUT, TRIGGER,
                           SUPPORT_TARGETS as V2_SUPPORT_TARGETS,
                           SceneBuilder, columns, read_rows, write_rows, mujoco, ease)
from humanlike_math import contact_wrench, motion_limited, push_reduction, slip_flags

ROOT = OUT / "humanlike_optimization"
BASELINE = OUT
CONFIG = HERE / "humanlike_config.json"


class HumanlikeGrasp(V2Grasp):
    def __init__(self, builder, plan, folder, config):
        self.initialize_motion(config)
        super().__init__(builder, plan, folder)

    def initialize_motion(self, config):
        self.cfg = config
        self.contact_force_world = np.zeros((5, 3))
        self.contact_torque_world = np.zeros((5, 3))
        self.warning_latch = set()
        self.command_velocity = np.zeros(29)
        self.command_speed = np.r_[np.full(7, config["arm_speed_rad_s"]),
                                   np.full(22, config["finger_speed_rad_s"])]
        self.command_accel = np.r_[np.full(7, config["arm_accel_rad_s2"]),
                                   np.full(22, config["finger_accel_rad_s2"])]

    def sample(self, phase):
        super().sample(phase)
        m, d = self.model, self.data
        center = d.xpos[self.fruit]
        wrench_center = self.contact_wrench_center()
        paired_contacts = []
        individual = [[] for _ in DIGITS]
        buffer = np.zeros(6)
        for index, contact in enumerate(d.contact):
            a, b = map(int, contact.geom)
            if self.ball not in (a, b):
                continue
            pad = self.pad_index.get(b if a == self.ball else a)
            if pad is None:
                continue
            mujoco.mj_contactForce(m, d, index, buffer)
            world = contact.frame.reshape(3, 3).T @ buffer[:3]
            applied = -world if a == self.ball else world
            point = contact.pos.copy()
            paired_contacts.append((point, applied))
            individual[pad].append((point, applied))
        net, moment = contact_wrench(wrench_center, paired_contacts)
        for i, contacts in enumerate(individual):
            self.contact_force_world[i], self.contact_torque_world[i] = contact_wrench(wrench_center, contacts)
        row, force_row = self.trace[-1], self.forces[-1]
        xy = center[:2]-self.start_ball[:2]
        qadr = m.jnt_qposadr[m.body_jntadr[self.fruit]]
        quat0 = self.frames[0][qadr+3:qadr+7]
        quat = d.xquat[self.fruit]
        attitude = 2*np.arccos(np.clip(abs(np.dot(quat0, quat)), 0., 1.))
        row.update(ball_xy_shift_mm=float(1000*np.linalg.norm(xy)),
                   ball_rotation_deg=float(np.rad2deg(attitude)),
                   pad_net_force_n=float(np.linalg.norm(net)),
                   pad_net_torque_nm=float(np.linalg.norm(moment)))
        slip = (np.linalg.norm(self.relative()-self.lift_relative)
                if hasattr(self, "lift_relative") and phase in ("LIFT", "HOLD", "TRANSPORT", "PLACE") else 0.)
        row["relative_slip_mm"] = float(1000*slip)
        force_row.update(ball_xy_shift_mm=row["ball_xy_shift_mm"],
                         relative_slip_mm=row["relative_slip_mm"],
                         ball_rotation_deg=row["ball_rotation_deg"],
                         pad_net_force_n=row["pad_net_force_n"],
                         pad_net_torque_nm=row["pad_net_torque_nm"])
        for axis, value in zip("xyz", net):
            force_row[f"pad_net_force_{axis}_n"] = float(value)
        for axis, value in zip("xyz", moment):
            force_row[f"pad_net_torque_{axis}_nm"] = float(value)
        for i, digit in enumerate(DIGITS):
            for axis, value in zip("xyz", self.contact_force_world[i]):
                force_row[f"pad_force_{digit}_{axis}_n"] = float(value)
            force_row[f"pad_tangent_{digit}_n"] = row[f"ball_tangent_norm_sum_{digit}_n"]
        warnings = []
        for i, digit in enumerate(DIGITS):
            if self.normal[i] > self.cfg["soft_force_n"]:
                warnings.append(f"{digit} force")
        if phase in ("PROBE", "CONTACT_CONFIRMED", "WRAP", "GRASP_STABLE") and np.linalg.norm(xy) > self.cfg["xy_alert_m"]:
            warnings.append("ball XY offset")
        if row["hand_self_normal_n"] > self.cfg["self_contact_abort_n"]:
            warnings.append("hand self contact")
        if row["ball_nonpad_normal_n"] > self.cfg["nonpad_abort_n"]:
            warnings.append("nonpad fruit contact")
        if row["hand_table_normal_n"] > self.cfg["hand_table_abort_n"]:
            warnings.append("hand table contact")
        slip_alert, _ = slip_flags(slip, self.cfg["slip_alert_m"], self.cfg["slip_abort_m"])
        if slip_alert:
            warnings.append("relative slip")
        row["warning"] = " | ".join(warnings)
        force_row["warning"] = row["warning"]
        for warning in warnings:
            if warning not in self.warning_latch:
                self.note("warning", warning)
                self.warning_latch.add(warning)
        self.warning_latch.intersection_update(warnings)
        if np.any(self.normal > self.cfg["abort_force_n"]):
            raise RuntimeError(f"Configured finger force abort: {self.normal.round(3)} N")
        if row["hand_self_normal_n"] > self.cfg["self_contact_abort_n"]:
            raise RuntimeError("Configured self-contact force abort")
        if row["ball_nonpad_normal_n"] > self.cfg["nonpad_abort_n"]:
            raise RuntimeError("Configured fruit nonpad force abort")
        if row["hand_table_normal_n"] > self.cfg["hand_table_abort_n"]:
            raise RuntimeError("Configured hand-table force abort")

    def tick(self, hand, offset=None, *, hold_hand=False):
        arm = self.data.ctrl[:7] if offset is None else self.ik.solve(offset, self.data.ctrl[:7])
        if hold_hand:
            # Preserve the applied position targets, including any sub-step
            # tracking of a soft bound. The hard model limits still apply.
            self.command_velocity[7:] = 0.
        else:
            hand = np.maximum(hand, self.command_lo)
        request = np.r_[arm, hand]
        limited, self.command_velocity = motion_limited(
            self.data.ctrl, request, self.command_velocity, self.dt,
            self.command_speed, self.command_accel)
        self.step(self.state, limited)

    def path(self, start, end, duration, hand, condition=None):
        if self.state == "PLACE":
            duration *= self.cfg["place_duration_scale"]
        return super().path(start, end, duration, hand, condition)

    def contact_wrench_center(self):
        return self.data.xpos[self.fruit]

    def feedback_xy_shift(self):
        return self.data.xpos[self.fruit, :2]-self.start_ball[:2]

    def placement_force_floor(self):
        return V2_SUPPORT_TARGETS

    def wrap_hand(self, max_closing_rate=.17, max_progress=.24):
        c = self.cfg
        age = self.data.time-self.wrap_start
        shift = self.feedback_xy_shift()
        net_torque = self.contact_torque_world.sum(axis=0)
        active = int(np.count_nonzero(self.normal > .02))
        # Opposition first, then the central fingers. The probe finger is already near contact.
        onset = (.06, .12, .22, .30, 0.)
        for i, gid in enumerate(self.pad_ids):
            if age < onset[i]:
                continue
            f = self.filtered[i]
            if f < .04:
                gap = self.feedback_pad_gap(gid)
                rate = .17 if gap > .007 else (.055 if gap > .001 else .025)
                if self.normal[i] > .04:
                    rate = min(rate, .018)
            else:
                contact_age = max(0., self.data.time-self.first[i])
                fraction = ease(contact_age/.85)
                desired = (max(c["nominal_normal_n"][i], self.placement_force_floor()[i])
                           if self.state == "PLACE" else c["nominal_normal_n"][i])
                target = TRIGGER+fraction*(desired-TRIGGER)
                if active < 3:
                    target = min(target, .46)
                rate = float(np.clip(.14*(target-f), -.11, .055))
            rate -= push_reduction(shift, self.contact_force_world[i],
                                   c["xy_deadband_m"], c["max_balance_open_rate_rad_s"])
            torque_size = np.linalg.norm(net_torque)
            if torque_size > c["torque_deadband_nm"]:
                contribution = np.dot(self.contact_torque_world[i], net_torque)/torque_size
                rate -= np.clip(2.*max(0., contribution), 0., .025)
            if self.normal[i] > c["soft_force_n"]:
                rate = min(rate, -.16)
            self.progress[i] = np.clip(self.progress[i]+np.clip(rate, -.18, max_closing_rate)*self.dt,
                                       -.30, max_progress)
        return self.hand_pose(self.progress) + ease(age/.75)*self.spread

    def alive_in_grasp(self):
        # A single MuJoCo step can have fewer detected pads while the sphere is
        # still carried. Require sustained loss, but retain the V2 slip guard.
        _, slip_abort = slip_flags(np.linalg.norm(self.relative()-self.lift_relative),
                                   self.cfg["slip_alert_m"], self.cfg["slip_abort_m"])
        if slip_abort:
            raise RuntimeError(f"Ball slipped relative to wrist in {self.state}")
        recent = self.trace[-round(.030/self.dt):]
        if (len(recent) == round(.030/self.dt)
                and all(r["ball_clearance_mm"] > 5 and r["tip_count"] < 3 for r in recent)):
            raise RuntimeError(f"Sustained loss of pad support in {self.state}")


def metrics(folder):
    trajectory = read_rows(folder/"grasp_trajectory.csv")
    force = read_rows(folder/"grasp_contact_force.csv")
    events = read_rows(folder/"grasp_events.csv")
    t = columns(trajectory, ["time_s"])[:, 0]
    dt = float(np.median(np.diff(t)))
    normals = columns(force, [f"normal_{digit}_n" for digit in DIGITS])
    ctrl_names = [key for key in trajectory[0] if key.startswith("ctrl_")]
    commands = columns(trajectory, ctrl_names)
    velocity = np.diff(commands, axis=0)/dt
    acceleration = np.diff(velocity, axis=0)/dt
    xy = columns(trajectory, ["ball_m_x", "ball_m_y"])
    prelift = np.array([row["phase"] in ("PROBE", "CONTACT_CONFIRMED", "WRAP", "GRASP_STABLE")
                        for row in trajectory])
    rel = columns(trajectory, [f"ball_rel_wrist_m_{axis}" for axis in "xyz"])
    carry = np.array([row["phase"] in ("LIFT", "HOLD", "TRANSPORT") for row in trajectory])
    relative_slip = (1000*np.linalg.norm(rel[carry]-rel[carry][0], axis=1)
                     if np.any(carry) else np.array([]))
    stable = np.array([row["phase"] in ("GRASP_STABLE", "LIFT", "HOLD", "TRANSPORT")
                       for row in trajectory])
    wrap = np.array([row["phase"] == "WRAP" for row in trajectory])
    place = np.array([row["phase"] == "PLACE" for row in trajectory])
    tip_count = columns(trajectory, ["tip_count"])[:, 0]
    opposing = columns(trajectory, ["opposing_pad_cosine"])[:, 0]
    self_contact = columns(trajectory, ["hand_self_normal_n"])[:, 0]
    nonpad_contact = columns(trajectory, ["ball_nonpad_normal_n"])[:, 0]
    hand_table_contact = columns(trajectory, ["hand_table_normal_n"])[:, 0]
    quat = columns(trajectory, [f"ball_quat_{axis}" for axis in "wxyz"])
    rotation = 2*np.rad2deg(np.arccos(np.clip(np.abs(quat @ quat[0]), 0., 1.)))
    return dict(complete=events[-1]["event"] == "complete", final_state=trajectory[-1]["phase"],
                duration_s=float(t[-1]), samples=len(t),
                max_pre_lift_xy_shift_mm=float(1000*np.max(np.linalg.norm(xy[prelift]-xy[0], axis=1))) if np.any(prelift) else None,
                max_ball_rotation_deg=float(np.max(rotation)),
                max_carry_relative_slip_mm=float(np.max(relative_slip)) if len(relative_slip) else None,
                max_ball_clearance_mm=max(float(row["ball_clearance_mm"]) for row in trajectory),
                peak_finger_normal_n=dict(zip(DIGITS, map(float, np.max(normals, axis=0)))),
                peak_finger_force_rate_n_s=dict(zip(DIGITS, map(float, np.max(np.abs(np.diff(normals, axis=0))/dt, axis=0)))),
                max_force_rate_n_s=float(np.max(np.abs(np.diff(normals, axis=0))/dt)),
                max_wrap_finger_force_n=float(np.max(normals[wrap])) if np.any(wrap) else None,
                max_place_finger_force_n=float(np.max(normals[place])) if np.any(place) else None,
                mean_stable_total_normal_n=float(np.mean(np.sum(normals[stable], axis=1))) if np.any(stable) else None,
                stable_five_finger_fraction=float(np.mean(tip_count[stable] == 5)) if np.any(stable) else None,
                min_stable_opposing_pad_cosine=float(np.min(opposing[stable])) if np.any(stable) else None,
                max_arm_command_speed_rad_s=float(np.max(np.abs(velocity[:, :7]))),
                max_hand_command_speed_rad_s=float(np.max(np.abs(velocity[:, 7:]))),
                p99_arm_command_accel_rad_s2=float(np.percentile(np.abs(acceleration[:, :7]), 99)),
                p99_hand_command_accel_rad_s2=float(np.percentile(np.abs(acceleration[:, 7:]), 99)),
                max_command_step_rad=float(np.max(np.abs(np.diff(commands, axis=0)))),
                max_self_contact_n=max(float(row["hand_self_normal_n"]) for row in trajectory),
                max_nonpad_fruit_contact_n=max(float(row["ball_nonpad_normal_n"]) for row in trajectory),
                max_hand_table_contact_n=max(float(row["hand_table_normal_n"]) for row in trajectory),
                max_ball_table_normal_n=max(float(row["ball_table_normal_n"]) for row in trajectory),
                self_contact_steps=int(np.count_nonzero(self_contact > .001)),
                nonpad_fruit_contact_steps=int(np.count_nonzero(nonpad_contact > .001)),
                hand_table_contact_steps=int(np.count_nonzero(hand_table_contact > .001)),
                max_penetration_mm=max(float(row["max_penetration_mm"]) for row in trajectory),
                warning_events=sum(row["event"] == "warning" for row in events),
                error=events[-1]["reason"] if events[-1]["event"] == "failure" else "")


def plots(folder, baseline, optimized, cfg):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    base = read_rows(baseline/"grasp_contact_force.csv")
    opt = read_rows(optimized/"grasp_contact_force.csv")
    fig, axes = plt.subplots(5, 1, figsize=(13, 10), sharex=True)
    for i, digit in enumerate(DIGITS):
        for rows, style, label in ((base, ":", "V2 paired normal"), (opt, "-", "optimized touch raw")):
            axes[i].plot(columns(rows, ["time_s"])[:, 0],
                         columns(rows, [f"normal_{digit}_n" if rows is base else f"touch_{digit}_n"])[:, 0],
                         style, linewidth=1, label=label)
        axes[i].plot(columns(opt, ["time_s"])[:, 0], columns(opt, [f"filtered_{digit}_n"])[:, 0],
                     "--", linewidth=1, label="optimized filtered pair")
        axes[i].axhline(cfg["soft_force_n"], color="red", alpha=.65, linewidth=1,
                        label="configured soft limit")
        axes[i].set_ylabel(f"{digit}\nN")
        axes[i].grid(alpha=.2)
    axes[0].legend(ncol=4, fontsize=8)
    axes[-1].set_xlabel("Simulation time (s)")
    fig.tight_layout()
    fig.savefig(optimized/"five_finger_forces.png", dpi=150)
    plt.close(fig)
    fig, axes = plt.subplots(2, 1, figsize=(12, 7), sharex=True)
    for rows, label in ((read_rows(baseline/"grasp_trajectory.csv"), "V2"),
                        (read_rows(optimized/"grasp_trajectory.csv"), "optimized")):
        t = columns(rows, ["time_s"])[:, 0]
        xy = columns(rows, ["ball_m_x", "ball_m_y"])
        axes[0].plot(t, 1000*np.linalg.norm(xy-xy[0], axis=1), label=label)
        rel = columns(rows, [f"ball_rel_wrist_m_{axis}" for axis in "xyz"])
        carry = np.array([r["phase"] in ("LIFT", "TRANSPORT") for r in rows])
        if np.any(carry):
            axes[1].plot(t[carry], 1000*np.linalg.norm(rel[carry]-rel[carry][0], axis=1), label=label)
    axes[0].set_ylabel("Ball center XY shift (mm)")
    axes[1].set_ylabel("Carry slip relative to wrist (mm)")
    axes[1].set_xlabel("Simulation time (s)")
    for axis in axes:
        axis.grid(alpha=.25)
        axis.legend()
    fig.tight_layout()
    fig.savefig(optimized/"fruit_displacement.png", dpi=150)
    plt.close(fig)


def report(folder, baseline, optimized, cfg):
    result = {"baseline": baseline, "optimized": optimized, "configuration": cfg}
    (folder/"comparison.json").write_text(json.dumps(result, indent=2, ensure_ascii=False)+"\n")
    names = ("max_pre_lift_xy_shift_mm", "max_ball_rotation_deg", "max_carry_relative_slip_mm",
             "max_ball_clearance_mm", "max_force_rate_n_s", "max_wrap_finger_force_n",
             "max_place_finger_force_n", "mean_stable_total_normal_n",
             "stable_five_finger_fraction", "min_stable_opposing_pad_cosine",
             "max_arm_command_speed_rad_s",
             "max_hand_command_speed_rad_s", "p99_arm_command_accel_rad_s2",
             "p99_hand_command_accel_rad_s2", "max_command_step_rad",
             "max_self_contact_n", "max_nonpad_fruit_contact_n", "max_hand_table_contact_n",
             "max_ball_table_normal_n",
             "self_contact_steps", "nonpad_fruit_contact_steps", "hand_table_contact_steps",
             "max_penetration_mm")
    lines = ["# V2 与拟人化控制实验对比", "", "均为相同 Panda + Sharpa Wave、150 g、半径 35 mm 自由刚体球、正常重力与相同 MJCF 接触参数。", "",
             f"V2 完成：{baseline['complete']}；优化版完成：{optimized['complete']}。", "",
             "| 指标 | V2 | 优化版 |", "| --- | ---: | ---: |"]
    for name in names:
        b, o = baseline[name], optimized[name]
        lines.append(f"| {name} | {b if b is None else f'{b:.5f}'} | {o if o is None else f'{o:.5f}'} |")
    lines += ["", "## 五指峰值法向力与最大逐步变化率", "", "| 手指 | V2 峰值 (N) | 优化版峰值 (N) | V2 最大变化率 (N/s) | 优化版最大变化率 (N/s) |", "| --- | ---: | ---: | ---: | ---: |"]
    for digit in DIGITS:
        lines.append(f"| {digit} | {baseline['peak_finger_normal_n'][digit]:.4f} | {optimized['peak_finger_normal_n'][digit]:.4f} | {baseline['peak_finger_force_rate_n_s'][digit]:.1f} | {optimized['peak_finger_force_rate_n_s'][digit]:.1f} |")
    lines += ["", "## 解释与限制", "",
              "touch 是站点法向接触力标量；filtered 是球体-指尖配对法向力的 30 ms 低通值；世界坐标系合力/力矩从逐接触点 mj_contactForce 与接触位置计算。",
              "球体为刚体。max_penetration_mm 是接触求解器穿透代理量，夹持力超出配置值是工程保护事件，均不是果肉形变或无损抓取证明。",
              "球体为完全球形，四元数转角只反映模拟的刚体旋转，不能作为果实可视朝向。",
              f"soft_force_n={cfg['soft_force_n']:.2f} N、abort_force_n={cfg['abort_force_n']:.2f} N 是本次可配置研究保护界限；前者依据 V2 观测峰值 {max(baseline['peak_finger_normal_n'].values()):.3f} N 留约 {(cfg['soft_force_n']/max(baseline['peak_finger_normal_n'].values())-1)*100:.0f}% 瞬态余量，后者低于继承的 V2 3.1 N 紧急退让门限。0.35 N 来自已有轻触标定，模型摩擦系数为 1，150 g 重量约 1.472 N；理想摩擦锥下法向力总量至少约 1.472 N，本次目标另留动态防滑余量。没有真实果实损伤标定，不能据此声称安全无损。",
              "", "## 复现", "", "```bash",
              "LD_LIBRARY_PATH=/home/lyc/anaconda3/envs/fruit_mujoco/lib/osmesa MUJOCO_GL=osmesa /home/lyc/anaconda3/envs/fruit_mujoco/bin/python scripts/sharpa/fruit_grasp/grasp_humanlike.py",
              "```", ""]
    if not optimized["complete"]:
        lines += [f"优化版失败原因：{optimized['error']}", ""]
    (folder/"comparison.md").write_text("\n".join(lines), encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT)
    parser.add_argument("--baseline", type=Path, default=BASELINE)
    parser.add_argument("--config", type=Path, default=CONFIG)
    parser.add_argument("--simulate-only", action="store_true")
    parser.add_argument("--render-only", action="store_true")
    args = parser.parse_args()
    cfg = json.loads(args.config.read_text())
    if not (0 < cfg["soft_force_n"] < cfg["abort_force_n"] < 3.1):
        raise ValueError("Configured force thresholds must be positive, ordered, and below V2 emergency guard")
    if not (0 < cfg["slip_alert_m"] < cfg["slip_abort_m"]):
        raise ValueError("Slip alert must precede slip abort")
    args.output.mkdir(parents=True, exist_ok=True)
    baseline = metrics(args.baseline)
    (args.output/"baseline_metrics.json").write_text(json.dumps(baseline, indent=2)+"\n")
    if not args.render_only:
        builder = SceneBuilder()
        plan = {key: np.asarray(value) for key, value in
                json.loads((HERE/"grasp_plan.json").read_text()).items()}
        grasp = HumanlikeGrasp(builder, plan, args.output, cfg)
        try:
            grasp.execute()
        except RuntimeError as exc:
            grasp.note("failure", str(exc))
        for name, rows in (("grasp_events", grasp.events), ("grasp_trajectory", grasp.trace),
                           ("grasp_contact_force", grasp.forces), ("grasp_contact_pairs", grasp.contacts)):
            write_rows(args.output/(name+".csv"), rows)
    optimized = metrics(args.output)
    report(args.output, baseline, optimized, cfg)
    plots(args.output, args.baseline, args.output, cfg)
    if not args.simulate_only:
        from humanlike_video import render_video
        render_video(args.output, cfg)
    print(json.dumps({"baseline": baseline, "optimized": optimized}, indent=2))
    return int(not optimized["complete"])


if __name__ == "__main__":
    raise SystemExit(main())
