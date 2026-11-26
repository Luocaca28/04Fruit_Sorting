# Panda–Sharpa 触觉抓取 V2.0

V2 基于 `eced875815db5def20ef6ca130cac16dc4cf7369`。它通过独立 Scene 子类扩展 V1 的预成形、闭合和抬升准入，沿用仿真、硬保护、搬运、释放及验收。番茄根因和逐种子证据见[番茄 V1 抓取失败诊断](tomato_grasp_failure_diagnosis.md)。

## 算法

| 模块 | 实现和输入 |
| --- | --- |
| 自适应预成形 | 从现有感知目标读取三轴半径，按 `(1 − z / max(x,y)) / 0.065` 限幅到 [0,1]，放大食、中、无名指的预留间隙。沿现有协同方向反求所需开度，开度增量限制为 0.030。以相同的分指插值调用规划模型的碰撞管线，并保留原来的台面、果体和腕部安全检查。 |
| 接触峰值抑制 | 将无载/单侧闭合速度从 0.22/0.14 降至 0.11/0.08，首次加载后的正向闭合速度限制为 0.035。双侧建立后，用 0.32 s 平滑曲线从轻载升至 V1 目标。已有 EMA 的力增速超过 25 N/s 时暂停正向闭合，开指仍可用。保持原始采样、EMA 时间常数、软过力退让及硬阈。搬运回到原逐指力环。 |
| 离台支撑确认 | 正式抬升前，用 0.36 s 试抬 9 mm。连续 80 ms 验证现有法向就绪条件、虚拟桌面反力低于先验重量的 12%、指尖虚拟接触力竖直和达到先验重量的 78%、拇指与四指合力水平分量足够且方向相对。轨迹生成使用已标定腕部和本次目标。 |
| 有限恢复 | 支撑未确认时保持有界手指角目标，下降并重新确认桌面承重后才允许张手重抓。试抬硬故障时，台面支持无法确认则停止仿真并保持最后有界目标。重试预算沿用 V1 的每试次一次。硬阈和真实碰撞检测始终启用。 |

几何规划适用 `FruitObservation/GraspTarget` 的固定观测，V2 类继承提供者入口。控制阶段所用上举力与横向对向力来自指尖虚拟接触力向量，桌面联锁来自现有虚拟支撑反力。实时果体位置和姿态只进入独立评价及日志。默认仿真提供者在复位时使用一次位置真值生成观测。实体移植时需要多轴触觉、外力估计或等价的载荷观测。

## 实验协议

- Baseline 使用 V1 原有定时闭合和固定关节目标。Ours V1 走原有逐指 P 环和原抬升。Ours V2 开启三项增量；`preshape_only`、`contact_only`、`support_only` 各从原始 V1 开启一项。
- 正式组使用原 10 个种子 112610–112619，每个水果运行三组。额外验证使用未参与调参的 112700–112704，每种水果每组五次。另做三项消融，各每种水果十次。消融表中 V1、V2 行引用这次同条件的正式批次。
- 对照重新执行物理仿真。每对复核模型 XML、目标输入和物理参数。V2 的预成形可改变手的靠近姿态，试抬是新策略规定的额外轨迹段。台面、摩擦、扰动、标称抬升/搬运目标与成功判定共用。
- 接触峰值定义为 `CONTACT/FORCE_ADJUST` 内各指原始 site 最大值。另保留全程峰值。搬运合力和标准差沿用原 LIFT/HOLD/TRANSPORT 窗口，并补充 HOLD/TRANSPORT 公共阶段统计。一次手部自接触按连续正载荷区间计，跨过 1.50 N 的硬阈区间另计。
- `max_relative_displacement_mm` 延续原评价，参考为正式起吊前一帧，另由原始日志计算 `prelift_relative_displacement_mm`，从首次起吊动作前一帧起纳入试抬。试抬段用相同的仿真离台、支撑与持续时间阈值额外审计，字段为 `probe_drop`。现有成功计算和原始记录保留。
- 水果仍是刚体，仿真力峰值是潜在损伤风险代理量。

## 复现

在当前工作区的仓库根目录运行。若为独立检出，先按 [V1 复现说明](tactile_benchmark.md#复现) 恢复已有工作台基建，初始化 Menagerie 子模块并生成 Panda–Sharpa 组合 XML。依赖哈希位于结果目录的 `environment/`。配置冻结在每个批次的 `experiment_config.json`。

```bash
export PYTHONPATH=src MUJOCO_GL=osmesa LP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MPLBACKEND=Agg
export LD_LIBRARY_PATH=/home/lyc/anaconda3/envs/fruit_mujoco/lib/osmesa
sim=/home/lyc/anaconda3/envs/fruit_mujoco/bin/python
runner=scripts/sharpa/fruit_grasp/tactile_benchmark_v2.py
prior=outputs/sharpa/tactile_benchmark_2026-11-26_final
out=outputs/sharpa/tactile_v2_repro

"$sim" -B scripts/sharpa/fruit_grasp/diagnose_tactile_v1.py "$prior" "${out}_diagnosis"
"$sim" -B "$runner" --output "$out/formal_tomato" --fruits tomato --jobs 12
"$sim" -B "$runner" --output "$out/formal_apple_orange" --fruits apple orange --jobs 16
"$sim" -B "$runner" --output "$out/holdout" --seed 112700 --trials 5 --jobs 12
"$sim" -B "$runner" --output "$out/ablation" --strategies preshape_only contact_only --jobs 12
"$sim" -B "$runner" --output "$out/ablation_support_final" --strategies support_only --jobs 12
"$sim" -B scripts/sharpa/fruit_grasp/report_tactile_v2.py "$out" --reference "$prior"
"$sim" -B -m unittest discover -s tests -p 'test_tactile_v2.py'
```

结果根目录为 `outputs/sharpa/tactile_benchmark_v2/`。旧批次、故障注入和校准保留在各自目录。初始消融目录中较早的 `support_only` 数据保留，正式消融读 `ablation_support_final/` 的安全退出版本。

## 实测结果

### 正式三组

| 水果 | 策略 | 抓取/完整循环 | 接触峰值均值 N | 全程单指峰值均值 N | HOLD/TRANSPORT 合力均值/波动 N | 自接触次数 |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| 苹果 | Baseline | 10/10、10/10 | 1.690 | 2.194 | 4.108/0.265 | 0 |
| 苹果 | V1 | 10/10、10/10 | 2.822 | 2.822 | 3.740/0.014 | 0 |
| 苹果 | V2 | 10/10、10/10 | 1.373 | 1.914 | 3.767/0.012 | 0 |
| 橙子 | Baseline | 10/10、10/10 | 1.736 | 2.012 | 4.275/0.291 | 0 |
| 橙子 | V1 | 10/10、10/10 | 2.532 | 2.532 | 3.733/0.017 | 0 |
| 橙子 | V2 | 10/10、10/10 | 1.203 | 1.866 | 3.765/0.011 | 0 |
| 番茄 | Baseline | 10/10、10/10 | 1.653 | 1.852 | 4.141/0.314 | 0 |
| 番茄 | V1 | 0/10、0/10 | 2.564 | 2.564 | 无有效公共阶段 | 10 |
| 番茄 | V2 | 10/10、10/10 | 1.087 | 1.714 | 3.759/0.014 | 0 |

独立 5 种子批次的 Baseline 和 V2 在三个水果上均为 5/5，V1 苹果、橙子为 5/5，番茄为 0/5。正式与独立种子中，完整 V2 通过全部 45 次，无手部自接触、硬过力和恢复事件。苹果正式组全程峰值均值较 V1 降 32.2%，接触建立峰值均值降 51.4%。V2 正式组苹果抓取用时 1.952 s，与 1.285 s 的 V1 和 4.788 s 的 Baseline 对应比较。V2 抓取用时包含支撑试抬。

### 消融

下表的峰值均值来自未经改动的原始 site，完整循环成功数的分母均为 10。公共阶段波动和失败原因见 `report/aggregate.csv`。

| 策略 | 苹果成功数 / 接触峰值 N | 橙子成功数 / 接触峰值 N | 番茄成功数 / 接触峰值 N |
| --- | ---: | ---: | ---: |
| V1 | 10 / 2.822 | 10 / 2.532 | 0 / 2.564 |
| V1 + 预成形 | 10 / 2.859 | 10 / 2.532 | 10 / 2.630 |
| V1 + 接触抑制 | 10 / 1.312 | 10 / 1.203 | 10 / 1.101 |
| V1 + 支撑确认 | 3 / 2.822 | 0 / 2.532 | 0 / 2.564 |
| 完整 V2 | 10 / 1.373 | 10 / 1.203 | 10 / 1.087 |

番茄上，预成形和接触建立各自足以救回已测种子。预成形单独启用时保留了较高接触峰值。接触抑制在三种水果上都降低峰值。橙子为球，形状模块的附加预留为零。单独启用试抬暴露 V1 握持的脆弱性，有时在试抬或退回中进入碰撞和保护。完整 V2 的支持准入依赖前段先建立稳定夹持。当前消融支持这些条件下的行为判断，单独试抬的泛化及实体安全性仍需其他条件验证。

### 数据与测试

- `report/formal_trials.csv` 含 90 次，`report/holdout_trials.csv` 含 45 次。另有 90 次单模块试验，`report/ablation_trials.csv` 加入 60 次正式 V1、V2 作为对照，共 150 行。详细原始数据保存在各策略和种子目录。
- `report/contact_peak_trace.png` 为配对种子 112610 的原始采样曲线。另有成功率对照、独立种子及消融图。番茄两段代表性回放均通过 FFmpeg 完整解码，源帧索引末状态分别为 FAILED、SUCCESS。
- 试抬拒绝故障注入使用较高对向力门限。苹果在支撑无法确认后完成退回与一次重试，并以 `support_not_verified` 终止。关节指令在退回时保持有界。较早的完整 V2 正式试次在最终退出保护加入前运行，最终版本对三种水果的代表种子 112610 逐项复现实验指标。支撑模块消融使用最终退出保护重新运行。
- 全套 `python -B -m pytest -q tests scripts/sharpa/fruit_grasp` 为 67 项通过。V2 独立 unittest 3 项，Panda–Sharpa 集成 3 项，均通过。测试输出和环境清单见 `environment/`。
- 工作区的芒果 `adaptive_control.py` 原先未跟踪，补回 `choose_probe` 后，遗留的三个测试通过。补丁独立保存在 `docs/reproduction/mango_choose_probe.patch`。对原始未修补的文件，使用 `git apply --unidiff-zero docs/reproduction/mango_choose_probe.patch` 复现。

配对核验覆盖三个结果表，初始化拒绝均为零。60 次正式 Baseline/V1 重跑的事件 CSV 和指标 JSON 与历史结果字节一致。MJCF 内相对资产路径随结果目录深度变化，按实际资产 SHA-256 替换路径后，XML 也一致。三个表的试抬额外掉落审计均为零。苹果原搬运窗合力均值/波动由 Baseline 的 4.288/0.372 N、V1 的 3.734/0.089 N 到 V2 的 3.776/0.021 N。考虑 V2 在试抬后才进入正式 LIFT，HOLD/TRANSPORT 的公共窗口也单独列出与复核。

番茄失败和成功视频由已有 `report_tactile_benchmark.render_video` 从原始轨迹生成。将 `PYTHONPATH` 设为 `src:scripts/sharpa/fruit_grasp` 后，可通过 Python 调用该函数，传入试次目录、MP4 路径、FFmpeg 路径、策略和种子。对应的 `.frames.csv` 记录视频帧到物理样本的映射。
