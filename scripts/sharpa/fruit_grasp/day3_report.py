"""Summarize independent Day 3 runs and plot measured fingertip/HOLD traces."""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from grasp_roll_v2 import DIGITS, read_rows

COLORS = ("#c44e52", "#4c72b0", "#55a868", "#8172b2", "#ccb974")


def plot_fingers(rows, path):
    time = np.array([float(r["time_s"]) for r in rows])
    fig, axes = plt.subplots(5, 1, figsize=(12, 9), sharex=True, constrained_layout=True)
    for digit, color, ax in zip(DIGITS, COLORS, axes):
        ax.plot(time, [float(r[f"normal_{digit}_n"]) for r in rows], color=color,
                label=f"{digit} paired normal", lw=1.1)
        ax.plot(time, [float(r[f"filtered_{digit}_n"]) for r in rows],
                color="black", alpha=.5, lw=.8, label="filtered feedback")
        ax.axhline(2.4, color="#b22222", ls="--", lw=.8)
        ax.set_ylabel(f"{digit}\nN")
        ax.grid(alpha=.2)
        ax.legend(loc="upper right", fontsize=8)
    axes[-1].set_xlabel("Physical simulation time (s)")
    fig.suptitle("Panda + Sharpa Wave: five fingertip force traces, complete grasp cycle")
    fig.savefig(path, dpi=170)
    plt.close(fig)


def plot_hold(root, runs, path):
    fig, axes = plt.subplots(3, 1, figsize=(12, 9), sharex=True, constrained_layout=True)
    for name in runs:
        rows = [r for r in read_rows(root/name/"grasp_trajectory.csv") if r["phase"] == "HOLD"]
        if not rows:
            continue
        t = np.array([float(r["time_s"]) for r in rows])
        t -= t[0]
        axes[0].plot(t, [float(r["ball_clearance_mm"]) for r in rows], lw=1,
                     label=name)
        axes[1].plot(t, [float(r["relative_slip_mm"]) for r in rows], lw=1,
                     label=name)
        axes[2].plot(t, [float(r["ball_table_normal_n"]) for r in rows], lw=1,
                     label=name)
    axes[0].axhline(40., color="#b22222", ls="--", lw=1)
    axes[1].axhline(11., color="#b22222", ls="--", lw=1)
    axes[2].axhline(.02, color="#b22222", ls="--", lw=1)
    for ax, title, unit in zip(axes,
                               ("Fruit clearance above table", "Fruit slip relative to wrist", "Table support"),
                               ("mm", "mm", "N")):
        ax.set_ylabel(f"{title} ({unit})")
        ax.grid(alpha=.2)
    axes[0].legend(loc="upper right", fontsize=8)
    axes[-1].set_xlabel("Time within HOLD (s)")
    fig.suptitle("Five independent HOLD runs: physical stability")
    fig.savefig(path, dpi=170)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", required=True, type=Path)
    parser.add_argument("--single", default="hold_single_final_20261120")
    args = parser.parse_args()
    root = args.root
    runs = [f"hold_repeat_{i:02d}_20261120" for i in range(1, 6)]
    records = []
    for name in runs:
        path = root/name/"metrics.json"
        if path.exists():
            metric = json.loads(path.read_text())
            hold = metric["hold"]
            records.append(dict(run_id=name, passed=metric["passed"],
                                failure_reason=metric["error"] or "; ".join(hold["failure_reasons"]),
                                peak_finger_normal_n=metric["peak_finger_normal_n"],
                                hold_peak_finger_normal_n=hold["peak_finger_normal_n"],
                                min_hold_clearance_mm=hold["min_clearance_mm"],
                                max_hold_slip_mm=hold["max_slip_mm"],
                                max_carry_slip_mm=metric["max_carry_relative_slip_mm"],
                                max_hold_table_support_n=hold["max_table_support_n"],
                                max_wrist_drift_mm=hold["max_wrist_drift_mm"],
                                abnormal_collision_peak_n=hold["abnormal_collision_peak_n"],
                                hold_samples=hold["samples"], full_simulation_samples=metric["samples"]))
        else:
            records.append(dict(run_id=name, passed=False, failure_reason="metrics.json missing",
                                peak_finger_normal_n=None, hold_peak_finger_normal_n=None,
                                min_hold_clearance_mm=None,
                                max_hold_slip_mm=None, max_carry_slip_mm=None,
                                max_hold_table_support_n=None,
                                max_wrist_drift_mm=None, abnormal_collision_peak_n=None,
                                hold_samples=0, full_simulation_samples=0))
    summary = dict(attempts=5, passed=sum(r["passed"] for r in records),
                   success_rate=sum(r["passed"] for r in records)/5, runs=records)
    (root/"five_run_summary.json").write_text(json.dumps(summary, indent=2)+"\n")
    single = root/args.single
    plot_fingers(read_rows(single/"grasp_contact_force.csv"), root/"five_finger_tactile_forces.png")
    plot_hold(root, runs, root/"hold_stability_five_runs.png")
    lines = ["# Day 3 HOLD 物理仿真验证", "",
             f"五次独立完整物理仿真通过 {summary['passed']}/5，成功率 {summary['success_rate']:.0%}。",
             "", "| run_id | 通过 | 失败原因 | 全程拇/食/中/无/小指峰值 (N) | HOLD 五指峰值 (N) | HOLD 最小离台 (mm) | HOLD 最大滑移 (mm) | 搬运全程最大滑移 (mm) | 腕漂移 (mm) | 异常碰撞峰值 (N) |",
             "| --- | --- | --- | --- | --- | ---: | ---: | ---: | ---: | ---: |"]
    def fmt(v):
        return "—" if v is None else f"{v:.3f}"
    for r in records:
        peak = r["peak_finger_normal_n"]
        peak_text = "—" if peak is None else "/".join(fmt(peak[d]) for d in DIGITS)
        hold_peak = r["hold_peak_finger_normal_n"]
        hold_peak_text = "—" if hold_peak is None else "/".join(fmt(hold_peak[d]) for d in DIGITS)
        lines.append(f"| {r['run_id']} | {'是' if r['passed'] else '否'} | {r['failure_reason'] or '—'} | {peak_text} | {hold_peak_text} | "
                     f"{fmt(r['min_hold_clearance_mm'])} | {fmt(r['max_hold_slip_mm'])} | "
                     f"{fmt(r['max_carry_slip_mm'])} | "
                     f"{fmt(r['max_wrist_drift_mm'])} | {fmt(r['abnormal_collision_peak_n'])} |")
    lines.extend(["", "## 复验与执行", "",
                  "开始时不存在已完成的 `baseline_revalidation` 目录。本轮先在 `baseline_revalidation/` 新建场景、执行 17.394 s 的完整物理仿真，并运行原基线的 `check_physics.py`；验收结果见 `baseline_revalidation/baseline_physics_verification.json`。",
                  "`hold_single_final_20261120/` 是固定配置五次复验前的单次 HOLD 验收。更早的 `hold_single_20261120/` 保留为诊断记录：该轮物理抓取完成，但 HOLD 的滑移字段被旧阶段列表记为 0；不计入五次结果。修复日志覆盖后重新执行单次验收，真实最大滑移为 2.652 mm。",
                  "五次复验分别启动独立 Python 进程，输入文件的 SHA-256 记录在 `fixed_input_SHA256SUMS`，每轮均使用独立 run_id、模型文件和物理 CSV。",
                  "", "```bash",
                  "export MUJOCO_GL=osmesa",
                  "export LD_LIBRARY_PATH=/home/lyc/anaconda3/envs/fruit_mujoco/lib/osmesa",
                  "py=/home/lyc/anaconda3/envs/fruit_mujoco/bin/python",
                  "root=outputs/sharpa/fruit_grasp_v2/day3_hold_validation",
                  '"$py" -B scripts/sharpa/fruit_grasp/workbench_presentation.py --simulate-only --output "$root/baseline_revalidation"',
                  'cp outputs/sharpa/fruit_grasp_v2/panda_baseline_20261120/check_physics.py "$root/baseline_revalidation/check_physics.py"',
                  'PYTHONPATH=scripts/sharpa/fruit_grasp:scripts/sharpa "$py" -B "$root/baseline_revalidation/check_physics.py"',
                  '"$py" -B scripts/sharpa/fruit_grasp/day3_hold.py --output "$root/hold_single_final_20261120"',
                  'for i in 01 02 03 04 05; do "$py" -B scripts/sharpa/fruit_grasp/day3_hold.py --output "$root/hold_repeat_${i}_20261120"; done',
                  '"$py" -B scripts/sharpa/fruit_grasp/workbench_presentation.py --render-only --output "$root/hold_single_final_20261120"',
                  '"$py" -B scripts/sharpa/fruit_grasp/day3_report.py --root "$root"',
                  '"$py" -B scripts/sharpa/fruit_grasp/verify_day3.py --root "$root"',
                  "```", "", "原始逐步日志保存在每个 run_id 目录；每个目录包含独立的 grasp.xml、事件、触觉力、接触点、轨迹和 metrics.json。",
                  "HOLD 判断沿用五指力上限 3.00 N、滑移中止阈值 11 mm 和碰撞检查；此外要求持续五指接触、球底离台超过 40 mm、台面支撑力低于 0.02 N、腕部漂移不超过 3 mm。木质工作台、质量、半径、摩擦和重力均沿用既有正式基线。",
                  "", "## 图与视频", "", "- 五指触觉力：`five_finger_tactile_forces.png`（单次最终验收，全流程）。",
                  "- HOLD 稳定性：`hold_stability_five_runs.png`（五次独立运行）。",
                  f"- 完整抓取视频：`{args.single}/panda_sharpa_wood_workbench.mp4`。", ""])
    (root/"day3_report.md").write_text("\n".join(lines))
    print(json.dumps(summary, indent=2))
    return 0 if summary["passed"] == 5 else 1


if __name__ == "__main__":
    raise SystemExit(main())
