# Panda + Sharpa Wave 正式实验基线（2026-11-20）

本轮在清理后的工作区，用现有实木工作台入口运行一次完整的 MuJoCo 物理仿真。场景沿用自由刚体球（150 g、半径 35 mm）、原摩擦和重力，台面为 1.24 × 0.88 m，面高 0.72 m。新产物位于 `outputs/sharpa/fruit_grasp_v2/panda_baseline_20261120/`。

## 版本与依赖

| 项目 | 值 |
| --- | --- |
| 分支与 Git HEAD | `main` · `c0ad47260ef3c29b2705e19efa5cfa537acf0d83` |
| Menagerie | 父仓库 gitlink 与子模块实际 HEAD 均为 `370c43965323c0944b433b202aac5058b5f907a9`，子模块工作区清洁 |
| 运行环境 | `fruit_mujoco` · Python 3.11.18、MuJoCo 3.3.7、NumPy 2.4.6、Pillow 13.0.0 |
| 离屏渲染 | OSMesa，FFmpeg 与 FFprobe 来自 `dff` 环境。视频字体使用系统 DejaVu Sans |
| 正式模型 | `outputs/sharpa/panda_sharpa.xml`，引用 Menagerie 的 113 个模型资源。场景加载后有 7 个机械臂执行器、22 个手部执行器与 5 路 `touch` |
| 启动前文件校验 | `SHA256SUMS`，137 个文件，含正式入口、运行配置、组合 XML 及其资源、现有核验器的两个历史输入 |
| 完整工作区记录 | `baseline_manifest.json`、`git_status_at_start.txt`、`git_status_at_end.txt`、`submodule_status.txt` |

启动前已跟踪文件与暂存区无修改，有 22 个未跟踪文件。清单覆盖本机正式入口所用的源码。迁移基线时需同时携带 SHA-256 清单列出的本地未跟踪源码和被忽略的组合 XML，仅检出 Git HEAD 不足以复现。

| 未跟踪文件分组 | 数量 | 文件与用途 |
| --- | ---: | --- |
| 工作台运行时 | 8 | `workbench_presentation.py`、`workbench_presentation_video.py`、`grasp_approach_scene.py`、`grasp_humanlike.py`、`humanlike_math.py`、`humanlike_video.py`、`humanlike_config.json`、`approach_scene_config.json` |
| 工作台核验 | 1 | `verify_workbench_presentation.py`，逐帧核对触觉值、场景和动作；只读历史接近场景作为核验参考 |
| 拟人化与接近场景的单测和独立入口 | 4 | `test_humanlike_math.py`、`approach_scene_video.py`、`verify_approach_scene.py`、`verify_humanlike.py`。本轮运行数学单测，补充物理核验复用现有弯指计时函数 |
| 独立精修版本 | 8 | `grasp_humanlike_refined.py`、`refined_analysis.py`、`refined_config.json`、`refined_control.py`、`refined_video.py`、`test_refined_analysis.py`、`test_refined_control.py`、`verify_refined.py`。保留供该版本独立复现 |
| 项目记录 | 1 | `docs/arm_exploration_cleanup_report.md` |

运行链为 `WorkbenchScene → ApproachScene → HumanlikeGrasp → V2 Grasp`。入口先读取 `humanlike_config.json`，合并 `approach_scene_config.json`，最后应用工作台尺寸、中心和厚度，路径关键点来自已跟踪的 `grasp_plan.json`。复用 V1/V2、触觉场景构建器和公共渲染代码。木纹纹理由工作台入口在运行时生成。

`git check-ignore -v` 已确认输出目录、通用 MP4/CSV、Python 字节码和 pytest 缓存均被排除。保留现有 `.gitignore`。本轮无暂存、提交、推送或对子模块的修改。

## 本次物理运行结果

仿真入口新建场景并执行一次物理步进，共 8,698 个采样点，步长 2 ms，结束事件为 `complete`。

| 阶段 | 开始时刻（s） | 实测结果 |
| --- | ---: | --- |
| `OPEN_APPROACH` | 0.000 | 三个张手阶段保持张手指令，22 个手关节最大实际偏离 0.0104 rad，球心 XY 偏移 0.000 mm |
| `ALIGN_ABOVE` | 2.600 | 实测腕高 0.8400 m，腕位跟踪误差 7.05 mm，悬停阶段最小掌球间隙 33.09 mm |
| `SIZE_ESTIMATE` | 2.940 | 从 MuJoCo 的 `fruit_collision.geom_size` 读取直径 70.0 mm，数据来自仿真几何 |
| `PRESHAPE_AND_CLOSE` | 3.260 | 3.816 s 才首次出现单关节相对初始角 ≥0.1 rad 的弯指，预成形阶段指尖配对力为 0 N |
| `PROBE` → `CONTACT_CONFIRMED` | 4.920 → 6.006 | 小指于 5.998 s 首次达到配对法向力检测条件（超过 0.02 N） |
| `WRAP` → `GRASP_STABLE` | 6.146 → 9.162 | 抬升前球心最大 XY 偏移约 3.36 mm。稳定抓持、抬升及搬运的每个样本均有五指接触 |
| `LIFT` → `TRANSPORT` | 9.332 → 10.932 | 球底离台面最大 48.31 mm，搬运期间最小 45.53 mm，台面对球的法向力为 0 N |
| `TRANSPORT` | 10.932 | 本阶段沿 X 搬运 88.67 mm，抬升与搬运时球心相对腕部的最大位移为 2.61 mm |
| `PLACE` → `RELEASE` | 12.472 → 14.744 | 放置台面法向力峰值 4.078 N，发生在 14.364 s。释放阶段支撑力最低 1.4708 N |
| `RETREAT` → `complete` | 15.894 → 17.394 | 手已脱离，球停止运动，最终台面支撑力 1.4715 N |

五指最大配对法向力依次为 2.026、1.442、0.822、0.550、0.862 N（拇指至小指），均低于基线软阈值 2.40 N 和中止阈值 3.00 N。全程无手部自接触、手碰桌面或球体非指尖接触，无控制器告警。阈值与台面峰值均是刚体仿真工程指标。球心抬升前约 3.36 mm 的位移和 4.078 N 放置峰值是本基线保留的表现。

`grasp_contact_force.csv` 分别记录原始 `touch_*`、配对法向力 `normal_*`、用于反馈的滤波值 `filtered_*`，并保存逐指接触力向量和合力矩。原始 touch 与配对法向力在这一场景的日志中数值一致，各字段物理来源仍独立。逐接触点位置、法向、切向力与几何间距在 `grasp_contact_pairs.csv` 中，关节与球体轨迹在 `grasp_trajectory.csv` 中。

新生成的四份物理 CSV、`metrics.json` 和 `scene_geometry.json` 与上次实木工作台运行逐字节一致。正式输入 137 项与旧工作台产物 23 项均通过前后 SHA-256 核对。已有 3 项组合模型与控制检查、4 项拟人化数学检查均通过，日志在 `control_tests.log`。

## 复现

在项目根目录运行。第一条运行命令执行完整物理仿真，第二条从同一次运行生成的轨迹与触觉数据渲染 MP4。核验器写入本次复现的新目录。

```bash
cd /home/lyc/stuw/ChaoyueLuo/04Fruit_Sorting
py=/home/lyc/anaconda3/envs/fruit_mujoco/bin/python
export MUJOCO_GL=osmesa
export LD_LIBRARY_PATH=/home/lyc/anaconda3/envs/fruit_mujoco/lib/osmesa

baseline=outputs/sharpa/fruit_grasp_v2/panda_baseline_20261120
parent=outputs/sharpa/fruit_grasp_v2
run_dir=$(mktemp -d "$parent/panda_baseline_repro_XXXXXX")
sha256sum -c "$baseline/SHA256SUMS"
"$py" -B scripts/sharpa/fruit_grasp/workbench_presentation.py --simulate-only --output "$run_dir"
"$py" -B scripts/sharpa/fruit_grasp/workbench_presentation.py --render-only --output "$run_dir"
"$py" -B scripts/sharpa/fruit_grasp/verify_workbench_presentation.py --output "$run_dir"
```

`baseline_physics_verification.json` 为本轮补充的逐阶段检查。复查时将同目录的 `check_physics.py` 复制到新仿真目录，再从项目根目录运行 `PYTHONPATH=scripts/sharpa/fruit_grasp:scripts/sharpa "$py" -B "$run_dir/check_physics.py"`。

## 视频与交付物

视频为 1920 × 1080、30 fps、522 帧、17.400 s。原工作台核验器逐帧比对通过。全景与手部画中画共用物理采样，五指原始 touch、配对法向力和滤波值与同采样的 CSV 一致。视频时刻与所用物理采样的最大差为 1.333 ms。小指在 5.998 s 首次超过接触判据，6.000 s 视频帧显示接触标记。MP4 已完整解码检查。

- [演示 MP4](../outputs/sharpa/fruit_grasp_v2/panda_baseline_20261120/panda_sharpa_wood_workbench.mp4)
- [五指力 CSV](../outputs/sharpa/fruit_grasp_v2/panda_baseline_20261120/grasp_contact_force.csv) · [逐接触点 CSV](../outputs/sharpa/fruit_grasp_v2/panda_baseline_20261120/grasp_contact_pairs.csv) · [运动轨迹 CSV](../outputs/sharpa/fruit_grasp_v2/panda_baseline_20261120/grasp_trajectory.csv)
- [物理逐阶段核验](../outputs/sharpa/fruit_grasp_v2/panda_baseline_20261120/baseline_physics_verification.json) · [视频核验](../outputs/sharpa/fruit_grasp_v2/panda_baseline_20261120/presentation_verification.json)
- [源文件 SHA-256](../outputs/sharpa/fruit_grasp_v2/panda_baseline_20261120/SHA256SUMS) · [结果 SHA-256](../outputs/sharpa/fruit_grasp_v2/panda_baseline_20261120/result_SHA256SUMS)

本报告是唯一新增的未跟踪文档，工作区仍保留原有 22 个未跟踪文件。此次结果验证覆盖这一次指定场景的完整运行。
