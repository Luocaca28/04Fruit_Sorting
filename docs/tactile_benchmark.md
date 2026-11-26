# Panda–Sharpa 触觉抓取对照实验

## 传感、控制和安全

本实验沿用 MuJoCo 3.3.7、Panda 七轴和 Sharpa Wave 左手 22 个位置伺服。协议在 `configs/fruits/tactile_benchmark.json`。同一只 Sharpa 手的其余四指为 left 组，拇指为 right 组。每个指尖 MuJoCo `touch` site 输出符合 site/同体几何覆盖条件的法向力标量和，单位 N。触觉测量可以包含该 site 感受到的其他物体接触。日志中的 `ball_normal_*` 是用 `mj_contactForce` 筛选水果–指尖碰撞体后的法向分量。关节角目标和执行器力属于独立通道，角目标单位 rad。位置伺服输出经传动换算为关节力矩，不能当作水果法向力。 [MuJoCo 3.3.7 XML 参考](https://mujoco.readthedocs.io/en/3.3.7/XMLreference.html#sensor-touch)

每个物理步记录原始 site 读数，并按仿真时钟更新一阶低通。时间常数为 25 ms，滤波权重为 `1 - exp(-dt / tau)`。两侧分别以 0.24 N/35 ms 确认接触，以 0.11 N/75 ms 确认释放。双侧转为失去任意一侧时仅记一次边沿。相对载荷差为 `abs(left - right) / (left + right)`。左右组触觉不平衡或载荷不足持续超时触发滑移风险保护。该风险信号来自法向触觉，实际相对位移使用仿真真值独立评价。

Ours 在建立对向接触前以逐指限速闭合并限制早接触指头的载荷。随后按各指的滤波误差乘以比例系数得到闭合进度速度，在死区内保持。命令向量为预标定姿态、逐指协同向量与展指项之和，使用现有位置和速度/加速度限幅。正闭合进度的方向由规划模型上的逐指距离差检验，结果收录于 `scene_geometry.json`。P 控制没有独立积分环节。软上限触发开指方向，原始力超过水果的硬单指上限或 7 N 合力上限触发硬保护。苹果与橙子硬单指上限为 3 N，番茄 2.9 N。控制器输入为 site 触觉与既有机器人状态。水果的实时位置只参与评估和物理日志。台面支撑联锁读 MuJoCo 中的虚拟支撑反力，实体移植需要对应的测量或估计。

Baseline 将历史成功捏持轨迹的预设闭合关键帧按时间插值，再使用单套固定的 22 关节目标完成抬升、保持和搬运。它与 Ours 使用相同初始位姿、模型、腕部路径、硬安全保护和评价口径。两组闭合时长、手目标和因反馈而产生的暂停可能不同。随机扰动由同种子生成场景 XY 位移。固定姿态取历史 PLACE 前段、台面尚未接触时的已有命令。历史轨迹取自 `outputs/sharpa/fruit_grasp_v2/day4_day5_combined/grasp_trials/{apple_06,orange_03,tomato_03}`，与本次正式种子分离。完整的物理条件、协议和命令保存于 `experiment_config.json`。

## 状态与统计

`APPROACH` 包括张手、对准和预成形。到达腕部预抓取容差后进入 `CONTACT`。Ours 双侧确认后进入 `FORCE_ADJUST`，满足载荷和连续稳定窗口后进入 `LIFT`。Baseline 以固定闭合程序结束作为抬升入口。共同路径含 `HOLD`、`TRANSPORT`、`PLACE`、`RELEASE` 和 `RETREAT`。腕部到位、台面支撑、触觉卸载及独立最终评估分别作为转移和验收条件。

Ours 在接触超时、力不足或可卸载过力时可张手并重新尝试。在搬运中可暂停腕部路径，用有界 P 反馈尝试恢复触觉支撑。每试次最多一次恢复尝试。恢复失败时停止推进仿真轨迹并记录末端命令，硬过力且测量有效时在当前腕位尝试卸载。该动作是仿真停止策略。状态、触发原因、恢复结果和终态写入 `grasp_events.csv` 与 `simulation.log`。

- 抓取成功要求在 HOLD 中连续 2 s 离台至少 40 mm，期间水果–台面反力小于 0.02 N。
- 搬运成功要求已通过抓取，并在 TRANSPORT 时沿运输方向移动至少 80 mm，仍满足离台与无台面支撑条件。
- 掉落指水果曾离台至少 5 mm 后，在抬升、保持、搬运或恢复阶段连续 50 ms 低于 5 mm。在下放阶段，已抬起的水果在 40 mm 以下达到 0.12 m/s 时也判为掉落。
- 完整成功还要求正式释放和撤离完成、无掉落、末态台面支持和触觉卸载、落点在目标 22 mm 内且速度低于 4 mm/s。进入物理循环的抓取失败和掉落计入有效试次的分母，初始化失败另外统计。
- 单指与合力峰值取全部物理日志。平均夹持力与标准差为 LIFT、HOLD、TRANSPORT 内原始 site 合力的均值与总体标准差。阈上时间为超单指或总力硬阈样本的并集乘以步长。相对位移以起吊时的腕坐标系水果相对位置为参考。接触丢失计双侧丢失边沿，恢复计尝试次数，抓取耗时从开始闭合到开始抬升，提前停止的试次记录到终止时刻。
- 水果是自由刚体。峰值力和超限时间是潜在损伤风险的代理量。

## 复现

从当前仓库根目录运行，传入一个尚未存在的结果目录。保留工作区现有的多水果基建与资产，依赖范围见当日进度。打开 OSMesa 所需动态库后，可用系统 FFmpeg 或现有环境的二进制路径。组合模型缺失时，先初始化 Menagerie 后运行 `python -B scripts/sharpa/build_panda_sharpa.py`。

本次提交复用开工前已存在的多水果基建。独立检出时，在新目录内用主结果目录的 `reproduction/` 恢复该次基建版本。压缩包含 15 份已有的工作台、资产与规划依赖，补丁含 `grasp_roll_v2.py` 和 `run_grasp.py` 的已有修改。用 `tar -xzf "$snapshot/worktree-dependencies.tar.gz"`、`git apply "$snapshot/worktree-tracked.patch"` 和 `sha256sum -c "$snapshot/worktree-sha256.txt"` 恢复及核验，其中 `snapshot` 是该目录的绝对路径。

```bash
export PYTHONPATH=src MUJOCO_GL=osmesa MPLBACKEND=Agg LP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1
export LD_LIBRARY_PATH=/home/lyc/anaconda3/envs/fruit_mujoco/lib/osmesa
sim=/home/lyc/anaconda3/envs/fruit_mujoco/bin/python
ffmpeg=/home/lyc/anaconda3/envs/dff/bin/ffmpeg
bench=scripts/sharpa/fruit_grasp/tactile_benchmark.py
report=scripts/sharpa/fruit_grasp/report_tactile_benchmark.py
out=outputs/sharpa/tactile_benchmark_repro

"$sim" -B "$bench" --output "$out" --fruit apple --mode paired --seed 112610 --trials 10 --jobs 8
"$sim" -B "$report" "$out" --videos --ffmpeg "$ffmpeg"
"$sim" -B "$bench" --output "${out}_baseline" --mode baseline --trials 1
"$sim" -B "$bench" --output "${out}_adaptive" --mode adaptive --trials 1
"$sim" -B -m unittest discover -s tests -p 'test_tactile_grasp_benchmark.py'
```

`summary.csv` 保存每次物理试验，`comparison/aggregate.csv` 为组统计。两种策略的试次子目录保存物理轨迹、全部接触对、触觉、状态和日志。绘图输出在 `plots/`，视频和逐帧来源表在 `videos/`。可用 `--fruit orange` 或 `--fruit tomato` 更换水果。

## 视觉模块接口

`FruitProvider.observe()` 返回 `FruitObservation`。默认的 `GroundTruthFruitProvider` 只在复位后读一次水果中心，并据标定姿态产生规划输入。接入视觉时，实现相同的提供者，或把一帧结果以 JSON 输入 `--target-json`。外部输入必须通过水果类别、置信度、工作空间、尺寸及标定腕位范围检查。腕位通过 IK 和现有的规划场景校验。

| 字段 | 约定 |
| --- | --- |
| `fruit_id`, `fruit_type` | 前者是检测/跟踪实例 ID，后者为目录中的类别键，例如 `apple`。 |
| `position`, `size` | 物体中心和三个全轴径，单位 m。轴径定义在物体模型的主轴上。 |
| `grasp_position`, `grasp_quaternion` | 目标 `wave_wrist_site` 原点和方向。位置单位 m，四元数为单位 `[w,x,y,z]`，表示腕局部坐标到消息坐标的主动旋转。 |
| `confidence` | 感知模块给出的 [0,1] 置信分数。集成默认接受 ≥0.55，默认仿真真值提供者填 1.0。队友可以对视觉置信分数做校准。 |
| `frame_id`, `timestamp` | 坐标系标识和采集时刻（秒）。仿真采用复位后的 `MjData.time`。视觉生产者和其 TF 源应共享时钟，外部消息随原采集时间存档。当前批试验每次只消费一帧。 |

世界系 `world` 为右手系，Z 向上。本场景 (+X) 是运输方向。Panda 基座系以 MJCF `link0` 为原点和基，世界变换取组装场景的基座位姿。工作台相机使用 OpenCV 光学坐标，X 右、Y 下、Z 沿视线前方。MuJoCo 相机本地方向转换为光学方向时乘 `diag(1,-1,-1)`。标定可从已有 RGB-D `calibration.json` 的 `optical_to_world` 读取。列向量约定为 `p_world = R_world_frame @ p_frame + t_world_frame`，四元数复合为 `q_world_wrist = q_world_frame ⊗ q_frame_wrist`。不同坐标系的输入可附带含 `frame_id`、`translation` 和 `rotation_wxyz` 的 `--frame-transform` JSON。

最小调用以任一试次记录的世界系消息为例，可将同结构的消息换成队友的视觉输出。模拟种子只定义仿真环境中的水果位置。

```bash
"$sim" -B - "$out/adaptive/seed_112610/target_input.json" /tmp/fruit_pose.json <<'PYCODE'
import json
from pathlib import Path
import sys

observation = json.loads(Path(sys.argv[1]).read_text())
observation.pop("source")
Path(sys.argv[2]).write_text(json.dumps(observation))
PYCODE
"$sim" -B "$bench" --output "${out}_external" --mode adaptive --trials 1 --seed 112610 \
  --target-json /tmp/fruit_pose.json
```
