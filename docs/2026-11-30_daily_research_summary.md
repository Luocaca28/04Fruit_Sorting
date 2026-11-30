# 2026-11-30 水果分拣算法研发总报告

多指协同分配、六维旋量优化和双时间尺度触觉反射三个版本已冻结。正式多策略批次合计 478 次、132 个配对组。另有 6 次独立芒果撤退验证和 55 次额外消融。以下成功均指完整放置或入筐，比较限定在同一批次的匹配工况。

## 代码和版本继承

| 版本 | 算法提交 | 入口与关键实现 |
| --- | --- | --- |
| Ours‑V1 | `0469c30802e73da91dd0e0e881a971e8de1b56a7` | [多指基准](../scripts/sharpa/fruit_grasp/multifinger_benchmark.py) 加 [V1 配置](../configs/experiments/adaptive_multifinger.json)，[五指触觉](../src/fruit_sorting/sensing/contact_estimator.py)，[协同控制](../src/fruit_sorting/control/adaptive_grasp_controller.py)，[力分配](../src/fruit_sorting/control/force_allocator.py) |
| Ours‑V2 | `730a3dbd8aa995dc52dfad6e54729bcdcb674943` | 同一基准入口加 [V2 配置](../configs/experiments/wrench_v2.json)，[抓取矩阵](../src/fruit_sorting/control/grasp_geometry.py)，[旋量 LP](../src/fruit_sorting/control/wrench_allocator.py)，[承重目标与卸载参考](../src/fruit_sorting/control/wrench_grasp_controller.py)，[放置位置反馈](../scripts/sharpa/fruit_grasp/wrench_grasp_scene.py) |
| Ours‑V3 | `42afc54a73f97d5f59e651febd559ee68505cd50` | [双速率基准](../scripts/sharpa/fruit_grasp/trwo_benchmark.py) 加 [V3 配置](../configs/experiments/trwo_v3.json)，[触觉反射](../src/fruit_sorting/control/tactile_reflex.py)，[位置环与消融开关](../scripts/sharpa/fruit_grasp/trwo_scene.py)，[扫描芒果物理撤退](../scripts/sharpa/mango/trwo_mango_regrasp.py) |

表中是策略实现提交。各批运行参数、种子、场景与输入哈希见逐批次索引。Repaired 是修复几何接近、缓慢加载和试抬承重准入后的独立逐指闭环。原始基准中的旧版 V1/V2 命名与本报告的 Ours‑V1/V2 有不同历史含义。

共同的五指接触估计识别指腹与果体归属，聚合逐点法向力、切向力、姿态和相对运动。位置执行器接受受限的闭合协同目标。果体质量、外力注入和真实摩擦属于仿真或离线诊断，控制采用视觉与虚拟触觉估计。刚度拟合目前用于记录，V1 正式批次有 39/208 次产生至少一个置信度达标窗口。

- **V1** 在同一安全与支撑准入之上最小化逐指凸代价 $\sum_i(h_i F_i^2/2-b_iF_i)$。可信度、滑移、参考力和上一拍目标进入代价，估计桌面静载提供上举约束 $a^\mathsf{T}F\geq1.28\widehat W$。逐指限幅后若上举不足，以公共乘子二分求解。触觉聚合 100 Hz，协同更新约 50 Hz。
- **V2** 把标量上举代理扩展为六维旋量，逐点抓取矩阵 $G_j=[B_j;\,(p_j-c)\times B_j]$ 由局部法向、切向和力臂构成。八射线内接摩擦锥与非负射线载荷构成 LP，辅助变量约束最大单指法向力。期望合力与合力矩、总力、峰值、平滑性及支持裕度进入模型。力和力矩用估计静载与 0.04 m 参考力臂归一化。放置时用台面实测力降低手端支撑参考，并在位置环退让过载。芒果另有 RGB-D 候选和局部间隙证书。
- **V3** 沿用 V2 的 20 Hz LP。独立的 4 ms 触觉路径用法向力下降、摩擦利用率相对静态基线的变化和局部切向速度触发，使用滞回与衰减。对向手指共享短时储备，用六轮投影梯度在力上限、接触掩码与闭合余量内抑制 $\lVert A d\rVert^2$，其中 $A$ 映射法向增量到六维旋量。储备叠加到位置环输入。固定小储备使用 0.14 N 基础幅值，继续执行风险缩放、对向分摊和限幅。完整 V3 的基础幅值随风险改变，单指上限为 0.42 N。芒果撤退以 V2 为底座，独立验证先确认承重再松指、退回待机并取得新的 RGB-D 后尝试第二次接近。

## 正式实验、消融和复跑去重

| 批次 | 次数／配对组 | 同批次成功次数 | 统计口径 |
| --- | ---: | --- | --- |
| V1 四策略正式 | 208／52 | Baseline 48/52，Original 32/52，Repaired 51/52，V1 51/52 | 主组 96、标准扩展 112，种子区间不重叠 |
| V2 三策略正式 | 150／50 | Repaired 33/50，V1 31/50，V2 35/50 | 标准 24、挑战 108、三扫描泛化 18 |
| V3 四策略圆果正式 | 120／30 | Repaired 30/30，V1 27/30，V2 27/30，V3 30/30 | 170310–170312，苹果与番茄，各五种工况 |
| V3 芒果撤退专项正式 | 6／单策略 | scan002 0/2，scan003 0/2，scan004 2/2 | 170310–170311 |
| V2 阶段额外消融 | 13 | 去峰值 4/4，去旋量 4/4，去几何 2/5 | 四果标准 8、三扫描几何 3、标称 scan004 几何 2 |
| V3 阶段额外消融 | 42 | 去快路径 3/6、固定小储备 6/6、去对向分配 6/6。V2 标准三个变体各 6/6，强脉冲去峰值 6/6 | 快路径 18、独立放置 18、强脉冲峰值 6 |

多策略正式 478 次加芒果专项 6 次，共 484 条正式记录。再加 55 条不同策略条件的消融记录，共 539 条。消融引用的完整策略试次只在正式组计一次。各正式组全部核对了初始 XY、物理场景和目标输入。种子跨工况复用，表中的配对数是工况组数。V2 和 V3 的水果及扰动构成不同。

V1 历史番茄三个策略共 30 次对照复跑，历史 scan004 D 复跑 1 次，重新生成参考工作台额外复核 1 次。V1 冒烟和 V2 开发试跑见历史目录及开发包。V3 圆果开发 16 次沿用 V2 历史种子，安全复跑 30 次与正式 V3 一一对应，后者的物理轨迹、状态事件和接触点文件逐字节一致。芒果开发两批分别 6 次和 4 次。V1 峰值和 V2 强扰动诊断重算现有数据。暂停的储备草案批次只有 24 个部分生成的试次目录和零条完整结果。[暂停批次](../outputs/sharpa/trwo_v3_reserve_suspended_2026-11-30/experiment_config.json)

## 主要结果与边界

| 同条件比较 | 观察 |
| --- | --- |
| V1 与 Repaired | 标准均为 39/40，0.25 N 负 Y 均为 12/12。51 个共同成功配对中，V1 峰值平均高 0.0318 N，主要落在 PLACE 承重交接。协同分配已真实闭环，稳定性或峰值优势尚待验证。 |
| V2 较 V1 | 29 个共同成功配对的全程单指峰值全部下降，平均 0.139 N，降幅 0.050–0.287 N。去旋量四果标准均成功，模型力残差升至约 1.17–2.00 N。模型跟踪贡献明确，实际稳定性贡献仍待挑战条件隔离。 |
| V2 标准去峰值与去卸载 | 苹果全程峰值均值为完整 1.848 N、去峰值 2.000 N、去卸载 1.869 N、两者均去 1.996 N。番茄为 1.599、1.702、1.654、1.711 N。各组成功 3/3，峰值均在放置。峰值罚项的单独影响更大，组合增量表明两个模块有交互。 |
| V3 苹果 0.50 N 负 Y | Repaired 3/3、V1 3/3、V2 0/3、V3 3/3。禁用快路径回到 0/3。腕相对位移峰值均值为 V3 0.496 mm 与 V2 失败轨迹 49.592 mm。V3 全程峰值均值 1.951 N，Repaired 为 1.913 N。 |
| V3 番茄 0.50 N 负 Y | Repaired 3/3、V1 0/3、V2 3/3、V3 3/3。V3 峰值从 V2 的 1.687 N 升至 1.918 N，位移从 0.299 mm 升至 0.419 mm。 |
| V3 标准及中等扰动 | 标准、0.25/0.35 N 负 Y、0.45 N 正 X 均为每策略 24/24。V2/V3 峰值逐个配对相同，V3 无补偿启动。 |
| 固定小储备与自适应 | 苹果和番茄各 3 个强脉冲配对均完成。固定版峰值均值苹果 1.899 N、番茄 1.862 N，完整 V3 为 1.951、1.918 N。自适应优势尚未建立。 |
| 不规则果体 | V2 标称及 +4° 偏航的 scan004 均为 2/2。scan002/003 的各策略均 0/2。新流程在正式 scan002 的 170311 完成受支撑撤退、同一目标重观测和二次接近，随后触发稳定就位保护。scan003 两次均在回座承重确认超时后停止。 |
| 低摩擦与实时性 | V2 的 0.70 倍摩擦批次苹果、番茄、芒果共 0/18。番茄在近静止 HOLD 已失载。V3 的 250 Hz 为仿真采样频率，快速计算 P95 1.69 ms，含逆解、仿真步及观测的完整周期 P95 6.67 ms，慢 LP P95 4.98 ms。 |

五个未解决问题是 scan002/003 的接触几何和二次抓取成功率，低摩擦下的预载与承重转移，自适应储备相对固定小储备的泛化优势，同步 LP 的控制尾延迟，以及实体触觉、材料与损伤测量。现有力与超阈积分是仿真代理。实际损伤需要独立材料标定与实物结果。

## 数据、图表和回放

| 范围 | 数据索引 | 代表图表与视频 |
| --- | --- | --- |
| V1 | [正式 CSV](../outputs/sharpa/core_algorithm_2026-11-30_formal/summary.csv) · [标准扩展](../outputs/sharpa/core_algorithm_2026-11-30_standard_extension/summary.csv) · [合并统计](../outputs/sharpa/core_algorithm_2026-11-30_formal/report/aggregate.csv) | [全程峰值](../outputs/sharpa/core_algorithm_2026-11-30_formal/report/02_peak_force.png) · [番茄](../outputs/sharpa/core_algorithm_2026-11-30_formal/videos/tomato_ours_v1_seed_112610.mp4) · [芒果](../outputs/sharpa/core_algorithm_2026-11-30_formal/videos/mango_ours_v1_seed_112610.mp4) |
| V2 | [正式与消融原始包](../outputs/sharpa/wrench_v2_results/wrench_v2_trials.tar.zst) · [开发包](../outputs/sharpa/wrench_v2_results/wrench_v2_development.tar.zst) · [报告](../outputs/sharpa/wrench_v2_results/report/report.md) | [阶段峰值](../outputs/sharpa/wrench_v2_results/report/paired_stage_peaks.svg) · [扫描泛化](../outputs/sharpa/wrench_v2_results/report/mango_generalization.svg) · [番茄强脉冲](../outputs/sharpa/wrench_v2_results/replays/tomato_pulse_050_seed_170210_paired.mp4) |
| V3 | [正式、消融、开发与计时原始包](../outputs/sharpa/trwo_v3_results/trwo_v3_trials.tar.zst) · [安全复核包](../outputs/sharpa/trwo_v3_results/trwo_v3_safety_verification.tar.zst) · [报告](../outputs/sharpa/trwo_v3_results/report/report.md) | [苹果五指力](../outputs/sharpa/trwo_v3_results/report/pulse_five_fingers_apple_pulse_050_170310.svg) · [放置消融](../outputs/sharpa/trwo_v3_results/report/placement_ablation.svg) · [苹果并排回放](../outputs/sharpa/trwo_v3_results/report/pulse_replay_apple_pulse_050_170310.mp4) |
| 芒果撤退 | [正式索引](../outputs/sharpa/trwo_v3_mango/index/formal_summary.csv) · [轨迹与点云](../outputs/sharpa/trwo_v3_mango/trwo_v3_mango_trials.tar.zst) | [scan002 撤退与再接近开发回放](../outputs/sharpa/trwo_v3_mango/replays/scan002_seed_170210_supported_retreat.mp4) |

[专项证据矩阵](core_algorithm_evidence_matrix.md) · [明日代码入口](2026-12-01_research_plan.md)

## 复现命令

在当前包含全部实现的分支，或相应版本提交的独立检出中运行对应命令。先按 [环境和固定子模块](REPRODUCIBILITY.md) 准备，将 [复现资产包](../outputs/sharpa/algorithm_freeze_2026-11-30/reproduction_assets.tar.zst) 复制到新工作区。包中包括三个扫描的元数据、视觉及碰撞网格和纹理、原 Panda–Sharpa XML、正式芒果工作台及纹理。已有工作区可以直接沿用原资产。运行命令时选用全新结果目录。

~~~bash
conda activate fruit_mujoco
export PYTHONPATH="src:$PYTHONPATH"
export MUJOCO_GL=osmesa LP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MPLBACKEND=Agg
export LD_LIBRARY_PATH="$CONDA_PREFIX/lib/osmesa:$LD_LIBRARY_PATH"
# 当前机器使用本地芒果扩展。其他机器可安装项目的 mango 扩展。
export PYTHONPATH="$PYTHONPATH:/home/lyc/.cache/fruit_sorting/mango_real_scans"
# 新工作区执行。路径用本地资产包的位置。
tar --zstd -xf /path/to/reproduction_assets.tar.zst
out=outputs/sharpa/repro_2026-11-30
runner=scripts/sharpa/fruit_grasp/multifinger_benchmark.py

python "$runner" --suite configs/experiments/adaptive_multifinger.json \
  --output "$out/v1_formal" --conditions standard carry_pulse --seed 112610 --trials 3 --jobs 8
python "$runner" --suite configs/experiments/adaptive_multifinger.json \
  --output "$out/v1_extension" --conditions standard --seed 112613 --trials 7 --jobs 8
python scripts/sharpa/fruit_grasp/report_multifinger_benchmark.py "$out/v1_formal" \
  --additional-run "$out/v1_extension" --output "$out/v1_report" --videos

v2cfg=configs/experiments/wrench_v2.json
python "$runner" --suite "$v2cfg" --output "$out/v2_standard" \
  --conditions standard --seed 170210 --trials 2 --jobs 8
python "$runner" --suite "$v2cfg" --output "$out/v2_challenge" \
  --conditions pulse_025 pulse_035 pulse_050 pulse_45x friction_085 friction_070 \
  --fruits apple tomato mango --seed 170210 --trials 2 --jobs 8
python "$runner" --suite "$v2cfg" --output "$out/v2_geometry" \
  --conditions mango_002 mango_003 mango_004_pose --fruits mango --seed 170210 --trials 2
python "$runner" --suite "$v2cfg" --output "$out/v2_ablation_force" \
  --conditions standard --strategies v2_no_wrench v2_no_peak --seed 170210 --trials 1
python "$runner" --suite "$v2cfg" --output "$out/v2_ablation_geometry" \
  --conditions mango_002 mango_003 mango_004_pose --fruits mango \
  --strategies v2_no_geometry --seed 170210 --trials 1
python "$runner" --suite "$v2cfg" --output "$out/v2_ablation_nominal_geometry" \
  --conditions standard --fruits mango --strategies v2_no_geometry --seed 170210 --trials 2
python scripts/sharpa/fruit_grasp/report_wrench_v2.py "$out/v2_standard" \
  --additional-run "$out/v2_challenge" --additional-run "$out/v2_geometry" \
  --additional-run "$out/v2_ablation_force" --additional-run "$out/v2_ablation_geometry" \
  --additional-run "$out/v2_ablation_nominal_geometry" --output "$out/v2_report" --videos

v3=scripts/sharpa/fruit_grasp/trwo_benchmark.py
python "$v3" development --output "$out/v3_development" --jobs 8
python "$v3" core --output "$out/v3_core" --jobs 8
python "$v3" v3_ablation --output "$out/v3_ablation" --jobs 8
python "$v3" v2_ablation --output "$out/v3_v2_ablation" --jobs 8
python "$runner" --suite "$v2cfg" --output "$out/v3_v2_strong_peak" --conditions pulse_050 \
  --fruits apple tomato --strategies v2_no_peak --seed 170310 --trials 3 --jobs 6
python scripts/sharpa/fruit_grasp/report_trwo_v3.py "$out/v3_core" \
  --additional-run "$out/v3_ablation" --additional-run "$out/v3_v2_ablation" \
  --additional-run "$out/v3_v2_strong_peak" --output "$out/v3_report" \
  --pulse-condition pulse_050 --pulse-seed 170310 --videos
python scripts/sharpa/fruit_grasp/profile_trwo_v3.py --output "$out/v3_control_profile"

for scan in mango_002 mango_003 mango_004_pose; do
  for seed in 170310 170311; do
    python scripts/sharpa/mango/trwo_mango_regrasp.py \
      --condition "$scan" --seed "$seed" --output "$out/v3_mango/$scan/seed_$seed"
  done
done
~~~

视频命令使用带 libx264 的 FFmpeg 和同目录的 ffprobe。可加 `--ffmpeg /path/to/ffmpeg`。峰值诊断、V2 强扰动离线诊断和历史芒果复跑按对应记录读取档案。收尾只做 Python 回归、资产加载和入口检查，完整命令供独立复现实验时使用。[V1 记录](2026-11-30_core_algorithm_progress.md) · [V2 记录](2026-11-30_wrench_grasp_v2.md) · [V3 记录](2026-11-30_dual_timescale_grasp_v3.md)
