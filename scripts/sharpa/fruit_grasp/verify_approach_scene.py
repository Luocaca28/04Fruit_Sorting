"""Check the workbench geometry, action order, physical trajectory and replay."""

import argparse
import json
from pathlib import Path
import subprocess

import numpy as np

from grasp_approach_scene import BASELINE, OPEN_STAGES, ROOT
from grasp_roll_v2 import ACTIVE_N, DIGITS, columns, mujoco, read_rows
from verify_humanlike import verify


def timing(folder, reference_state):
    trajectory = read_rows(folder/"grasp_trajectory.csv")
    events = read_rows(folder/"grasp_events.csv")
    enter = {row["state"]: float(row["time_s"]) for row in events if row["event"] == "enter"}
    time = columns(trajectory, ["time_s"])[:, 0]
    joints = [key for key in trajectory[0] if key.startswith("qpos_")][7:29]
    angles = columns(trajectory, joints)
    shape_index = np.flatnonzero(np.max(np.abs(angles-angles[0]), axis=1) >= .1)[0]
    reference = np.searchsorted(time, enter[reference_state])
    wrist = columns(trajectory, [f"wrist_m_{a}" for a in "xyz"])
    return enter, {
        "bend_threshold_rad": .1, "first_bend_s": float(time[shape_index]),
        "reference_arrival_s": enter[reference_state],
        "wrist_z_above_reference_at_first_bend_mm": float(1000*(wrist[shape_index, 2]-wrist[reference, 2])),
    }


def validate(folder, baseline, ffprobe):
    # The original verifier also checks touch-vs-pair equality and all frame values.
    video = verify(folder, baseline, ffprobe)
    model = mujoco.MjModel.from_xml_path(str(folder/"grasp.xml"))
    table = model.geom("grasp_table").id
    ball = model.geom("fruit_collision").id
    assert model.geom_type[table] == mujoco.mjtGeom.mjGEOM_BOX
    assert model.geom_contype[table] and model.geom_conaffinity[table]
    assert model.geom_rgba[table, 3] > 0
    assert model.joint("fruit_free").type[0] == mujoco.mjtJoint.mjJNT_FREE
    table_top = float(model.geom_pos[table, 2]+model.geom_size[table, 2])
    radius = float(model.geom_size[ball, 0])
    previous = mujoco.MjModel.from_xml_path(str(baseline/"grasp.xml"))
    for field in ("pair_dim", "pair_friction", "pair_solref", "pair_solimp", "actuator_ctrlrange",
                  "actuator_forcerange", "jnt_range"):
        np.testing.assert_array_equal(getattr(model, field), getattr(previous, field))
    events = read_rows(folder/"grasp_events.csv")
    trajectory = read_rows(folder/"grasp_trajectory.csv")
    data = read_rows(folder/"grasp_contact_force.csv")
    frames = read_rows(folder/"grasp_video_frames.csv")
    time = columns(trajectory, ["time_s"])[:, 0]
    joint = columns(trajectory, [f"qpos_{model.joint(i).name}_rad" for i in range(29)])
    arm_margin = float(np.min(np.minimum(joint[:, :7]-model.jnt_range[:7, 0],
                                         model.jnt_range[:7, 1]-joint[:, :7])))
    assert arm_margin > 0., "Panda joint limit exceeded"
    enter, new_timing = timing(folder, "ALIGN_ABOVE")
    _, old_timing = timing(baseline, "PROBE")
    assert tuple(enter) == (*OPEN_STAGES, "PRESHAPE_AND_CLOSE", "PROBE",
                            "CONTACT_CONFIRMED", "WRAP", "GRASP_STABLE", "LIFT",
                            "TRANSPORT", "PLACE", "RELEASE", "RETREAT")
    size = next(row for row in events if row["event"] == "size_read")
    assert size["state"] == "SIZE_ESTIMATE"
    assert enter["ALIGN_ABOVE"] < float(size["time_s"]) < enter["PRESHAPE_AND_CLOSE"]
    assert new_timing["first_bend_s"] > enter["PRESHAPE_AND_CLOSE"]
    open_mask = np.array([row["phase"] in OPEN_STAGES for row in trajectory])
    shape_mask = np.array([row["phase"] == "PRESHAPE_AND_CLOSE" for row in trajectory])
    normal = columns(data, [f"normal_{digit}_n" for digit in DIGITS])
    command = columns(trajectory, [f"ctrl_{model.actuator(i).name}_rad" for i in range(7, 29)])
    # The inherited physics step offsets joint-limit commands by 2 microradians.
    lo = np.maximum(model.jnt_range[7:29, 0], model.actuator_ctrlrange[7:29, 0])
    hi = np.minimum(model.jnt_range[7:29, 1], model.actuator_ctrlrange[7:29, 1])
    open_target = np.clip(np.zeros(22), lo+2e-6, hi-2e-6)
    assert np.max(np.abs(command[open_mask & (time > 0)]-open_target)) < 1e-12
    hand_error = float(np.max(np.abs(joint[open_mask, 7:])))
    assert hand_error < .025
    assert np.max(normal[open_mask | shape_mask]) < 1e-9
    palm_gap = columns(trajectory, ["palm_gap_mm"])[:, 0]
    assert np.min(palm_gap) > 0.
    collision = columns(trajectory, ["hand_self_normal_n", "hand_table_normal_n", "ball_nonpad_normal_n"])
    assert np.max(collision) < 1e-8
    force = columns(trajectory, ["ball_table_normal_n"])[:, 0]
    clearance = columns(trajectory, ["ball_clearance_mm"])[:, 0]
    xyz = columns(trajectory, [f"ball_m_{a}" for a in "xyz"])
    carry = np.array([row["phase"] == "TRANSPORT" for row in trajectory])
    assert abs(clearance[0]) < .05 and abs(clearance[-1]) < .2 and force[-1] > 1.25
    assert np.max(force[carry]) < .02
    assert np.max(clearance) > 42
    last_carry = np.flatnonzero(carry)[-1]
    assert xyz[last_carry, 0]-xyz[0, 0] > .08
    stable = np.array([row["phase"] == "GRASP_STABLE" for row in trajectory])
    assert np.min(normal[stable]) > ACTIVE_N
    for frame in frames:
        i = int(round(float(frame["sample_time_s"])/model.opt.timestep))
        assert abs(time[i]-float(frame["sample_time_s"])) < 1e-10
        assert frame["state"] == data[i]["state"]
        for field in ("diameter_mm", "palm_gap_mm"):
            assert abs(float(frame[field])-float(data[i][field])) < 1e-10
    alignment = np.array([row["phase"] == "ALIGN_ABOVE" for row in trajectory])
    wrist = columns(trajectory, [f"wrist_m_{a}" for a in "xyz"])
    geom = json.loads((folder/"scene_geometry.json").read_text())
    hover_tracking = float(np.linalg.norm(wrist[alignment][-1]-geom["hover_wrist_m"]))
    # The existing position actuators have gravity-dependent static tracking error.
    last_align = wrist[alignment][-50:]
    hover_drift = float(np.max(np.linalg.norm(last_align-last_align[-1], axis=1)))
    assert hover_tracking < .010 and hover_drift < .0005, "Wrist did not settle at computed hover"
    assert abs(geom["diameter_m"]-2*radius) < 1e-12
    summary = {
        "status": "passed", "video": video, "stage_times_s": enter,
        "old_timing": old_timing, "new_timing": new_timing,
        "table_m": (2*model.geom_size[table]).tolist(), "table_top_m": table_top,
        "minimum_panda_joint_margin_rad": arm_margin,
        "max_open_hand_actual_deviation_rad": hand_error,
        "hover_wrist_tracking_error_mm": 1000*hover_tracking,
        "hover_wrist_drift_last_100ms_mm": 1000*hover_drift,
        "actual_hover_wrist_z_m": float(last_align[-1, 2]),
        "min_palm_gap_at_alignment_mm": float(np.min(palm_gap[alignment])),
        "min_palm_gap_full_cycle_mm": float(np.min(palm_gap)),
        "open_approach_max_ball_xy_displacement_mm":
            float(1000*np.max(np.linalg.norm(xyz[open_mask, :2]-xyz[0, :2], axis=1))),
        "peak_lift_clearance_mm": float(np.max(clearance)),
        "transport_x_from_start_mm": float(1000*(xyz[last_carry, 0]-xyz[0, 0])),
        "max_hand_self_table_nonpad_n": np.max(collision, axis=0).tolist(),
        "final_table_support_n": float(force[-1]),
    }
    (folder/"approach_verification.json").write_text(json.dumps(summary, indent=2)+"\n")
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT)
    parser.add_argument("--ffmpeg", default="ffmpeg", help="FFmpeg executable (defaults to PATH)")
    parser.add_argument("--ffprobe", default="ffprobe", help="FFprobe executable (defaults to PATH)")
    args = parser.parse_args()
    result = validate(args.output, BASELINE, args.ffprobe)
    write_report(args.output, result)
    comparison_video(args.output, result, args.ffmpeg)
    print(json.dumps(result, indent=2))


def comparison_video(folder, result, ffmpeg="ffmpeg"):
    name = "grasp_humanlike_five_finger.mp4"
    old = result["old_timing"]["first_bend_s"]
    old_arrival = result["old_timing"]["reference_arrival_s"]
    new = result["new_timing"]["first_bend_s"]
    align = result["stage_times_s"]["ALIGN_ABOVE"]
    size = result["stage_times_s"]["SIZE_ESTIMATE"]
    font = "fontfile=/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"
    filters = (
        "[0:v]crop=840:720:0:0,scale=640:548,setsar=1,pad=640:600:0:52:0x0d1924,"
        f"drawtext={font}:text='Previous humanlike approach':x=19:y=7:fontsize=23:fontcolor=white,"
        f"drawtext={font}:text='Finger bend {old:.2f} s   Reach grasp pose {old_arrival:.2f} s':"
        "x=19:y=33:fontsize=13:fontcolor=white[old];"
        "[1:v]crop=776:720:0:0,scale=590:548,setsar=1,pad=640:600:25:52:0x0d1924,"
        f"drawtext={font}:text='Open approach and larger workbench':x=19:y=7:fontsize=23:fontcolor=white,"
        f"drawtext={font}:text='Hover {align:.2f} s   Size {size:.2f} s   Finger bend {new:.2f} s':"
        "x=19:y=33:fontsize=13:fontcolor=white[new];"
        "[old][new]hstack=inputs=2"
    )
    subprocess.run([ffmpeg, "-v", "error", "-y", "-i", str(BASELINE/name),
                    "-i", str(folder/name), "-t", "9.6", "-filter_complex", filters,
                    "-an", "-c:v", "libx264", "-threads", "3", "-pix_fmt", "yuv420p",
                    "-movflags", "+faststart", str(folder/"approach_before_after.mp4")], check=True)


def write_report(folder, result):
    scene = json.loads((folder/"scene_geometry.json").read_text())
    metrics = json.loads((folder/"metrics.json").read_text())
    old = result["old_timing"]
    new = result["new_timing"]
    video = result["video"]
    text = f"""# 张手接近与工作台实验

## 工作台和悬停

旧台面为 310 × 248 mm、离地 399 mm。新台面为 800 × 600 mm、离地 720 mm，厚 42 mm。可见台面和接触面使用同一 MuJoCo box。Panda 安装在高 320 mm 的独立底座上，因此桌面相对安装面高 400 mm。以原抓取时腕部和球心的相对位姿为参考，重新求解全部腕部路径点。实测 Panda 最小关节限位余量为 {result['minimum_panda_joint_margin_rad']:.3f} rad。

悬停计算使用实际指尖胶囊、掌部和手指碰撞网格，在受关节限位约束的张手到预成形路径上扫掠。以 2 mm 搜索步长选择满足余量的最低候选。本次悬停参考腕高 {scene['hover_wrist_m'][2]*1000:.1f} mm，距球顶 {scene['hover_above_fruit_top_m']*1000:.1f} mm，较最终抓取参考位高 {scene['hover_raise_from_grasp_m']*1000:.1f} mm。悬停动作扫掠中手到球和台面的最小计划间隙分别为 {scene['sweep_min_hand_fruit_gap_m']*1000:.1f} mm 和 {scene['sweep_min_hand_table_gap_m']*1000:.1f} mm。

抓取中心按原标定腕部与球体的空间关系对齐。掌心沿用原侧向对掌姿态。悬停实测腕高 {result['actual_hover_wrist_z_m']*1000:.1f} mm，距规划腕位 {result['hover_wrist_tracking_error_mm']:.1f} mm，最后 100 ms 漂移 {result['hover_wrist_drift_last_100ms_mm']:.3f} mm。对齐阶段掌部距球最小 {result['min_palm_gap_at_alignment_mm']:.1f} mm，全程最小 {result['min_palm_gap_full_cycle_mm']:.1f} mm。

## 动作对照

以任一实测手部关节相对初始角偏移 0.1 rad 作为明显弯指的量化判据。旧版在 PRE_TOUCH 的 {old['first_bend_s']:.3f} s 开始明显弯指，比到达其抓取位早 {old['reference_arrival_s']-old['first_bend_s']:.3f} s，当时腕高比抓取位高 {old['wrist_z_above_reference_at_first_bend_mm']:.1f} mm。新版在 {new['reference_arrival_s']:.3f} s 到达悬停，{scene['size_time_s']:.3f} s 获取尺寸，{new['first_bend_s']:.3f} s 首次超过同一弯指判据。

前三个阶段手部控制目标保持张手，实测最大偏离 {result['max_open_hand_actual_deviation_rad']:.4f} rad。球心 XY 位移 {result['open_approach_max_ball_xy_displacement_mm']:.3f} mm。尺寸来源为 MuJoCo 球体几何，直径 {scene['diameter_m']*1000:.1f} mm。逐指按实际半径匹配已标定球面目标间隙，目标接触区记录在 scene_geometry.json。

| 阶段 | 开始时间（s） |
| --- | ---: |
"""
    text += "".join(f"| {stage} | {t:.3f} |\n" for stage, t in result["stage_times_s"].items())
    text += f"""
## 运行验收

完整循环 {metrics['duration_s']:.3f} s。闭合至抬升前球心最大 XY 偏移 {metrics['max_pre_lift_xy_shift_mm']:.2f} mm。最大离台 {result['peak_lift_clearance_mm']:.2f} mm，搬运结束时 X 位移 {result['transport_x_from_start_mm']:.2f} mm。最终桌面承重 {result['final_table_support_n']:.3f} N。无手部自碰撞、手与台面接触或球与非指尖接触。全程单指峰值 {max(metrics['peak_finger_normal_n'].values()):.3f} N。

视频 1280 × 720、30 FPS、{video['video_frames']} 帧。逐帧核对五指原始 touch、配对法向力和滤波值。与物理采样的最大时间差 {video['max_video_sample_delay_ms']:.3f} ms。

## 复现

```bash
python scripts/sharpa/fruit_grasp/grasp_approach_scene.py --output outputs/sharpa/fruit_grasp_v2/approach_scene_reproduction
python scripts/sharpa/fruit_grasp/verify_approach_scene.py --output outputs/sharpa/fruit_grasp_v2/approach_scene_reproduction
```
"""
    (folder/"approach_report.md").write_text(text, encoding="utf-8")


if __name__ == "__main__":
    main()
