"""Check the scene geometry, full grasp and frame-level presentation data."""

import argparse
import json
from pathlib import Path
import subprocess

import numpy as np

from grasp_approach_scene import ROOT as BASELINE
from grasp_roll_v2 import ACTIVE_N, DIGITS, FPS, columns, mujoco, read_rows
from workbench_presentation import ROOT, TABLE_SIZE, THICKNESS
from workbench_presentation_video import HEIGHT, MAIN_W, PIP, VIDEO, WIDTH


def verify(folder, ffprobe="ffprobe"):
    model = mujoco.MjModel.from_xml_path(str(folder/"grasp.xml"))
    old = mujoco.MjModel.from_xml_path(str(BASELINE/"grasp.xml"))
    table = model.geom("grasp_table")
    fruit = model.geom("fruit_collision")
    assert table.type[0] == mujoco.mjtGeom.mjGEOM_BOX
    np.testing.assert_allclose(2*table.size, [*TABLE_SIZE, THICKNESS], atol=1e-12)
    height = float(table.pos[2]+table.size[2])
    assert abs(height-.72) < 1e-12
    parts = [model.geom(i) for i in range(model.ngeom)
             if model.geom(i).name.startswith(("grasp_table", "table_leg_", "bench_"))]
    assert len(parts) == 9
    for part in parts:
        assert part.contype[0] and part.conaffinity[0]
        mat = part.matid[0]
        assert mat >= 0 and np.any(model.mat_texid[mat] >= 0)
    assert model.nu == 29 and model.nsensor == 5 and model.neq == 0
    assert model.joint("fruit_free").type[0] == mujoco.mjtJoint.mjJNT_FREE
    assert abs(model.body("test_fruit").mass[0]-.15) < 1e-12
    for field in ("size", "friction", "solref", "solimp"):
        np.testing.assert_array_equal(getattr(fruit, field),
                                      getattr(old.geom("fruit_collision"), field))
    for field in ("pair_dim", "pair_friction", "pair_solref", "pair_solimp",
                  "actuator_gainprm", "actuator_biasprm", "actuator_ctrlrange",
                  "actuator_forcerange", "jnt_range"):
        np.testing.assert_array_equal(getattr(model, field), getattr(old, field))
    np.testing.assert_array_equal(model.opt.gravity, old.opt.gravity)

    events = read_rows(folder/"grasp_events.csv")
    assert events[-1]["event"] == "complete"
    expected = [(row["state"], float(row["time_s"])) for row in read_rows(BASELINE/"grasp_events.csv")
                if row["event"] == "enter"]
    observed = [(row["state"], float(row["time_s"])) for row in events if row["event"] == "enter"]
    assert observed == expected
    force = read_rows(folder/"grasp_contact_force.csv")
    trajectory = read_rows(folder/"grasp_trajectory.csv")
    frames = read_rows(folder/"video_frames.csv")
    times = columns(force, ["time_s"])[:, 0]
    np.testing.assert_array_equal(times, columns(trajectory, ["time_s"])[:, 0])
    gaps = [float(row["signed_gap_m"]) for row in read_rows(folder/"grasp_contact_pairs.csv")]
    assert min(gaps) > -.0015
    collision_keys = ("hand_self_normal_n", "hand_table_normal_n", "ball_nonpad_normal_n")
    np.testing.assert_allclose(columns(trajectory, collision_keys), 0, atol=1e-10)
    release = np.array([r["phase"] == "RELEASE" for r in trajectory])
    support = columns(force, ["table_normal_n"])[:, 0]
    assert np.min(support[release]) > 1.25 and 1.4 < support[-1] < 1.6
    clearance = columns(trajectory, ["ball_clearance_mm"])[:, 0]
    assert clearance.max() > 42. and abs(clearance[-1]) < .2

    timestamps = columns(frames, ["video_pts_s", "sample_time_s",
                                     "overview_sample_time_s", "pip_sample_time_s"])
    pts, sample, overview, pip = timestamps.T
    np.testing.assert_array_equal(sample, overview)
    np.testing.assert_array_equal(sample, pip)
    np.testing.assert_allclose(np.diff(pts), 1/FPS, atol=1e-10)
    lag = pts-sample
    assert -1e-10 <= lag.min() and lag.max() <= model.opt.timestep+1e-10
    lookup = {time: i for i, time in enumerate(times)}
    keys = [f"{signal}_{digit}_n" for digit in DIGITS for signal in ("touch", "normal", "filtered")]
    source = [force[lookup[time]] for time in sample]
    np.testing.assert_allclose(columns(frames, keys), columns(source, keys), rtol=0, atol=1e-12)
    for frame, row in zip(frames, source, strict=True):
        assert frame["state"] == row["state"]
        assert frame["active_fingers"] == row["active_fingers"]
        for digit in frame["visible_contact_markers"].split():
            assert float(row[f"normal_{digit}_n"]) > ACTIVE_N
    first = next(row for row in force if int(row["active_count"]) > 0)
    first_frame = next(frame for frame in frames if "pinky" in frame["visible_contact_markers"].split())
    assert abs(float(first_frame["video_pts_s"])-float(first["time_s"])) < .08
    assert any("thumb" in frame["visible_contact_markers"].split() for frame in frames)
    _, _, pip_w, pip_h = PIP
    x, y, size = columns(frames, ["close_fruit_x_px", "close_fruit_y_px", "close_fruit_diameter_px"]).T
    assert np.min(x-size/2) > 0 and np.max(x+size/2) < pip_w
    assert np.min(y-size/2) > 43 and np.max(y+size/2) < pip_h-45
    assert np.min(size) > 90.
    probe = subprocess.run([ffprobe, "-v", "error",
                            "-select_streams", "v:0", "-show_entries",
                            "stream=width,height,r_frame_rate,nb_frames", "-of", "json",
                            str(folder/VIDEO)], check=True, capture_output=True, text=True)
    stream = json.loads(probe.stdout)["streams"][0]
    assert (stream["width"], stream["height"], stream["r_frame_rate"], int(stream["nb_frames"])) == (
        WIDTH, HEIGHT, f"{FPS}/1", len(frames))
    report = dict(status="passed", table_top_m=height, tabletop_dimensions_m=(2*table.size).tolist(),
                  timber_colliders=len(parts), frame_count=len(frames), video_duration_s=len(frames)/FPS,
                  pip_pixels=[pip_w, pip_h], pip_frame_area_percent=100*pip_w*pip_h/(WIDTH*HEIGHT),
                  pip_left_area_percent=100*pip_w*pip_h/(MAIN_W*HEIGHT),
                  fruit_projection_px_at_first_contact=float(first_frame["close_fruit_diameter_px"]),
                  fruit_projection_px_min=float(size.min()), fruit_projection_px_max=float(size.max()),
                  first_pad_contact_s=float(first["time_s"]), first_digit=first["active_fingers"],
                  first_contact_marker_pts_s=float(first_frame["video_pts_s"]),
                  maximum_csv_time_lag_ms=float(1000*lag.max()),
                  maximum_lift_clearance_mm=float(clearance.max()),
                  minimum_release_support_n=float(support[release].min()),
                  final_table_support_n=float(support[-1]),
                  maximum_hand_self_table_nonpad_n=[0., 0., 0.])
    (folder/"presentation_verification.json").write_text(json.dumps(report, indent=2)+"\n")
    (folder/"presentation_report.md").write_text(f"""# Panda + Sharpa Wave 木质工作台演示

台面 1.24 × 0.88 m，离地 0.72 m，厚 60 mm。沿用 0.32 m 高的机器人底座。桌面、四条桌腿、四块围板共九个可见碰撞体。棕色实木风格由三张程序生成的 PNG 木纹实现，包含六块拼板、节疤、顺纹和低光泽材质。

左侧 1420 × 1080 像素为整机全景。右下角嵌入 {pip_w} × {pip_h} 像素特写，占整帧 {report['pip_frame_area_percent']:.1f}%，占左侧 {report['pip_left_area_percent']:.1f}%。全景的下部桌腿有一部分被画中画覆盖。右侧 500 像素宽的面板保留五指原始读数、滤波配对力及阈值。

首接触阶段从小指侧观察，抬升期间平滑转向拇指侧。两机位近似从球体侧面观察，接触边界比手背视角更清楚。圆环标记按逐接触点日志绘制，并用深度排除被挡住的点。首个超过 0.02 N 的配对接触发生在 {report['first_pad_contact_s']:.3f} s，手指为 {report['first_digit']}，画面在 {report['first_contact_marker_pts_s']:.3f} s 标出。此时水果在特写中投影约 {report['fruit_projection_px_at_first_contact']:.0f} 像素直径。

完整控制流程再次运行成功，阶段时序与上一轮相同。抬高 {report['maximum_lift_clearance_mm']:.2f} mm，最终台面承重 {report['final_table_support_n']:.4f} N。无手碰桌面、自接触或球与非指尖接触。正式 MP4 为 1920 × 1080、30 fps、{len(frames)} 帧，两机位使用相同物理采样，与视频帧时刻最大差 {report['maximum_csv_time_lag_ms']:.2f} ms。

## 复现

```bash
python scripts/sharpa/fruit_grasp/workbench_presentation.py --output outputs/sharpa/fruit_grasp_v2/presentation_scene_reproduction
python scripts/sharpa/fruit_grasp/verify_workbench_presentation.py --output outputs/sharpa/fruit_grasp_v2/presentation_scene_reproduction
```
""", encoding="utf-8")
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT)
    parser.add_argument("--ffprobe", default="ffprobe", help="FFprobe executable (defaults to PATH)")
    args = parser.parse_args()
    print(json.dumps(verify(args.output, args.ffprobe), indent=2))
