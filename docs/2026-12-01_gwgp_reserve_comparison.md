# 固定小储备与自适应反射独立对照

## 上一批中断

11 月 30 日 21:49:11（北京时间），工具会话发起 `--jobs 24` 的前台批处理。21:49:31，会话事件记录为 `turn_aborted`、`reason=interrupted`。外层驱动日志没有写入，进程随后已退出。第一批 24 个目录均属于标准工况，三个策略各 8 个，均已写出模型、目标、场景几何及阶段日志。20 个阶段日志进入 LIFT，余下四个止于 SUPPORT_CHECK。没有单次指标、完整物理轨迹或汇总 CSV，未观察到异常栈或写盘错误。可确认的中断发生在会话层，记录未包含终止信号。 [中断核验](../outputs/sharpa/gwgp_reserve_comparison/interruption_audit.json) · [原配置和原始归档](../outputs/sharpa/trwo_v3_reserve_suspended_2026-11-30/experiment_config.json) · [归档校验值](../outputs/sharpa/trwo_v3_reserve_suspended_2026-11-30/partial-traces.sha256)

本次使用独立会话进程执行。调度前保存完整试次清单，每个结束的试次保存原始轨迹和单次指标，父进程刷新并同步写入完成索引。全部记录齐备后原子替换汇总 CSV，并检查四策略的初始位置、MJCF 与目标输入哈希。冒烟批使用独立种子 171200，共四个苹果 −Y 脉冲试次，4/4 具备有效结果且配对审计通过。 [运行入口](../scripts/sharpa/fruit_grasp/reserve_benchmark.py)

## 冻结的对照策略

正式批在苹果和番茄上按相同初始场景、动力学模型和目标比较 Repaired、V2、V3 固定小储备和 V3 自适应反射。固定策略通过 `v3_no_reserve` 进入与自适应共用的 `RoundReflex`。唯一配置差异是 `adaptive_reserve` 开关。两种 V3 使用相同的触觉观测、风险、触发和退出状态机、置信度缩放、对向协调、变化率、衰减及安全约束。固定版把幅值项置为 0.14 N，仍乘上同一风险缩放和置信度，再做协调投影。自适应版幅值项为 `0.42 * clip(0.40 + 0.85 * max(risk_i, 0.28), 0, 1)` N。单元测试对两种策略输入相同的触觉序列，逐帧检查风险、状态、触发计数和触发时刻一致，并检查补偿输出确实不同。闭环中两种策略的补偿可以改变后续触觉序列。 [控制器实现](../src/fruit_sorting/control/tactile_reflex.py) · [策略接线](../scripts/sharpa/fruit_grasp/trwo_scene.py) · [对照测试](../scripts/sharpa/fruit_grasp/test_reserve_benchmark.py)

每种果实使用五个独立种子 171210–171214。五组预定工况如下。运送阶段第 0.55 s 开始施加外力，实际起止时间按试次记录。

| 工况 | 力向量 (N) | 持续时间 (ms) |
| --- | --- | ---: |
| 标准 | 零 | 0 |
| 0.50 N −Y | (0, −0.50, 0) | 180 |
| 0.70 N −Y | (0, −0.70, 0) | 180 |
| 0.50 N 斜向 | (+0.30, −0.40, 0) | 180 |
| 长脉冲 | (0, −0.50, 0) | 300 |

[正式配置](../configs/experiments/gwgp_reserve_comparison.json)

## 指标

完整成功率包含所有配对试次。讨论峰值力与稳定性取舍时，以两种 V3 共同完成的配对作为条件化比较，同时保留失败试次、未送达脉冲和被提前中止的扰动。峰值力是指定时间窗口内所有物理步的单指法向最大值。反射附加目标力积分使用每个快采样周期内五指非负补偿力之和。实测向上支撑增量积分将五指实测竖直支撑力减去扰动前 100 ms 中位数，截取非负部分，按实际送达时段积分。两种积分分别描述命令和物理结果。腕相对平移和转动以扰动前观测为参考。恢复低力参考的判据为各指补偿低于 0.005 N 并持续 80 ms。 [分析入口](../scripts/sharpa/fruit_grasp/report_reserve.py)

## 正式结果

200/200 次仿真形成有效记录，50 组审计全部匹配。完整任务成功数如下。 [正式逐次索引](../outputs/sharpa/gwgp_reserve_comparison/batch_indexes/reserve_formal/summary.csv) · [输入配对核验](../outputs/sharpa/gwgp_reserve_comparison/batch_indexes/reserve_formal/pair_audit.csv)

| 工况 | 果实 | Repaired | V2 | 固定 V3 | 自适应 V3 |
| --- | --- | ---: | ---: | ---: | ---: |
| 标准 | 苹果 | 5/5 | 5/5 | 5/5 | 5/5 |
| 标准 | 番茄 | 5/5 | 5/5 | 5/5 | 5/5 |
| 0.50 N −Y，180 ms | 苹果 | 5/5 | 0/5 | 5/5 | 5/5 |
| 0.50 N −Y，180 ms | 番茄 | 5/5 | 5/5 | 5/5 | 5/5 |
| 0.70 N −Y，180 ms | 苹果 | 0/5 | 0/5 | 0/5 | 0/5 |
| 0.70 N −Y，180 ms | 番茄 | 0/5 | 0/5 | 0/5 | 0/5 |
| 0.50 N 斜向，180 ms | 苹果 | 5/5 | 5/5 | 5/5 | 5/5 |
| 0.50 N 斜向，180 ms | 番茄 | 5/5 | 5/5 | 5/5 | 5/5 |
| 0.50 N −Y，300 ms | 苹果 | 5/5 | 0/5 | 5/5 | 5/5 |
| 0.50 N −Y，300 ms | 番茄 | 5/5 | 5/5 | 5/5 | 5/5 |
| 合计 | 两种果实 | 40/50 | 30/50 | 40/50 | 40/50 |

两种 V3 的 50 个配对成功结局全部一致。在 40 个共同成功配对中，固定版全程峰值力在 25 组更低，在 15 组并列。0.50 N −Y、180 ms 的苹果和番茄全程峰值中位数分别为固定 1.898/1.861 N、自适应 1.951/1.917 N。30 个扰动下共同成功配对中，苹果斜向的 5 组未激活，差异主要来自其余 25 组。峰值图中的空心点标记未完成试次。 [完成率与峰值图](../outputs/sharpa/gwgp_reserve_comparison/report/reserve_outcomes.svg) · [逐次配对差](../outputs/sharpa/gwgp_reserve_comparison/report/paired_deltas.csv)

在所有 25 个触发且共同成功的配对中，固定版的搬运平均总法向力、腕相对位移和转动、附加目标力积分及恢复低力参考的时间均更低。两种 V3 的激活延迟均为 12 ms。以 0.50 N −Y、180 ms 为例，自适应减固定的苹果/番茄配对中位数为位移 +0.053/+0.045 mm、转动 +0.056°/+0.060°、附加目标力积分 +0.024/+0.030 N·s、恢复时间 +4/+20 ms。两组实测向上支撑增量积分相同。该差异描述本批单次脉冲工况的响应。 [联合完成配对差图](../outputs/sharpa/gwgp_reserve_comparison/report/adaptive_minus_fixed.svg) · [配对指标表](../outputs/sharpa/gwgp_reserve_comparison/report/paired_summary.csv)

对这组圆果和搬运条件，固定小储备可作为默认反射幅值。自适应策略没有提高任务成功率，且 0.70 N 一档两种 V3 均在失载后进入恢复，仅送达 90 ms。两种 V3 均在脉冲后 12 ms 激活。以种子 171210 为例，完整版的有效指垫在 16 ms 变为三个，24 ms 变为两个，当时仍有约 0.30 N 的单指补偿。两种 V3 最终均触发恢复阶段的穿透保护。 [强脉冲接触与支撑](../outputs/sharpa/gwgp_reserve_comparison/report/strong_pulse_support_loss.svg) · [失败逐次表](../outputs/sharpa/gwgp_reserve_comparison/report/failures.csv)

仿真时钟上的快速采样和全局求解间隔分别为 4 ms 和 50 ms。固定/自适应快路径墙钟中位数为 1.219/1.221 ms，P95 为 1.648/1.721 ms。采样周期内的完整手部指令计算 P95 为 2.173/2.163 ms，全局 LP 求解 P95 为 4.659/4.742 ms，V2 的 LP 求解 P95 为 4.645 ms。耗时取自 20 个并行工作进程的正式批次。 [计时分布](../outputs/sharpa/gwgp_reserve_comparison/report/timing_pooled.csv)

## 复现

从项目根目录运行，路径为新目录。生产批使用相同的 `fruit_mujoco` 环境和前一日验证过的 Panda–Sharpa 资产。

~~~bash
conda activate fruit_mujoco
export PYTHONPATH="src:${SCIPY_DIR:-/tmp/fruit-grasp-scipy}"
export LD_LIBRARY_PATH="$CONDA_PREFIX/lib/osmesa"
export MUJOCO_GL=osmesa LP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MPLBACKEND=Agg
python scripts/sharpa/fruit_grasp/reserve_benchmark.py smoke --jobs 4 --output outputs/sharpa/reserve_smoke
python scripts/sharpa/fruit_grasp/reserve_benchmark.py formal --jobs 20 --output outputs/sharpa/reserve_formal
python scripts/sharpa/fruit_grasp/report_reserve.py outputs/sharpa/reserve_formal \
  --output outputs/sharpa/gwgp_reserve_comparison/report
~~~

复查记录时，把 [正式轨迹包](../outputs/sharpa/gwgp_reserve_comparison/reserve-formal-traces.tar.zst) 和 [冒烟轨迹包](../outputs/sharpa/gwgp_reserve_comparison/reserve-smoke-traces.tar.zst) 分别解包到仓库的 `outputs/sharpa/`。该路径保留 MJCF 对项目根目录模型资产的相对引用。 [正式 SHA-256](../outputs/sharpa/gwgp_reserve_comparison/reserve-formal-traces.sha256) · [冒烟 SHA-256](../outputs/sharpa/gwgp_reserve_comparison/reserve-smoke-traces.sha256) · [测试日志](../outputs/sharpa/gwgp_reserve_comparison/verification.log)
