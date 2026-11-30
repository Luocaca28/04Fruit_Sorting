# V1 峰值力诊断

V1 的全程单指峰值在 51 个双方均成功的同 seed 配对中全部升高，平均增加 0.0318 N，范围为 0.0056–0.0896 N。V1 与 Repaired 的 102 个成功试次均在 `PLACE` 阶段由拇指达到全程峰值，此时台面已经承重。扫描芒果两种方法的拇指力参考均为 1.65 N，V1 峰值仍增大。圆果两种方法的实测峰值均超过各自的参考，V1 的参考平均略高。

## 数据与对齐

| 批次 | 场景 | Seed | 索引试次 | 参与诊断 |
| --- | --- | --- | ---: | ---: |
| Formal | Standard、Carry pulse | 112610–112612 | 96 | 48 |
| Standard extension | Standard | 112613–112619 | 112 | 56 |

用 `(condition, fruit, seed)` 连接 Repaired 与 `ours_v1`，逐对核对初始 XY、仿真场景、目标输入及 `pair_audit.csv`。从 2 ms 物理轨迹的 `ball_normal_{digit}_n` 重算五指全程最大值，并与索引中的 `peak_normal_n` 逐试次核对。圆果的同一步目标和滤波力分别来自 `v2_target_{digit}_n` 与 `benchmark_filtered_{digit}_n`。芒果的滤波力来自同一步的 `finger_forces.csv`，参考取当前连续阶段中最近一个 100 Hz 的 `five_finger_state.csv` 重构值，并记录样本时差。该芒果字段是继承的 `wrap_hand` 力参考，仿真器实际接收的是关节位置目标。 [Formal 索引](../outputs/sharpa/core_algorithm_2026-11-30_formal/summary.csv) · [Extension 索引](../outputs/sharpa/core_algorithm_2026-11-30_standard_extension/summary.csv) · [分析脚本](../scripts/sharpa/fruit_grasp/diagnose_multifinger_v1_peaks.py)

阶段统计保留所有原始标签，并用下列对应关系比较圆果和芒果。缺少某一阶段的试次对在该阶段留空。失败试次保留在全量 CSV 中，成功样本的阶段图与差值统计采用双方均成功的配对。

| 诊断阶段 | 原轨迹标签 |
| --- | --- |
| Approach | `APPROACH`, `OPEN_APPROACH`, `ALIGN_ABOVE`, `SIZE_ESTIMATE`, `VISION_MEASUREMENT`, `PRE_TOUCH`, `PRESHAPE`, `PRESHAPE_AND_CLOSE` |
| Contact | `CONTACT`, `FORCE_ADJUST`, `PROBE`, `CONTACT_CONFIRMED`, `WRAP`, `GRASP_STABLE` |
| Support check | `SUPPORT_CHECK`, `SUPPORT_LOWER` |
| Lift / Hold / Transport / Place | `LIFT`, `HOLD`, `TRANSPORT`, `PLACE` 分别独立统计 |
| Release / retreat | `RELEASE`, `RETREAT`, `RETURN_HOME` |
| Recovery / Terminal | `RECOVERY` 独立统计，`SUCCESS` 和 `FAILED` 归入 Terminal |

唯一失败配对是 standard 芒果 seed 112617。两种方法都在 `PRESHAPE_AND_CLOSE` 以相同的掌面接近错误退出（palm gap 0.0000 m），原始五指果实法向力峰值均为 0 N，分配求解次数均为 0。该事件发生在分配器接管前，单独计入几何或规划阶段失败。 [全部试次对](../outputs/sharpa/wrench_v2_v1_diagnosis/paired_trial_peaks.csv)

## 力峰机制

圆果的力峰出现在第一次测得台面反力 ≥0.10 N 后 6–12 ms，峰值帧的台面反力为 3.264–4.418 N。芒果晚 36–88 ms，峰值帧的台面反力为 1.072–1.251 N。所有峰值帧的非指垫手–果实力、手部自接触力和手–台面力均为 0，芒果的果实–落区力也为 0。配对使用同一场景和初始目标，静态模型及碰撞掩码相同。运行时的果实姿态、接触斑和负载路径仍可变化，现有轨迹无法独立量化这些动态变化对峰值的因果贡献。 [逐试次峰值](../outputs/sharpa/wrench_v2_v1_diagnosis/trial_peaks.csv) · [逐指逐阶段峰值](../outputs/sharpa/wrench_v2_v1_diagnosis/phase_digit_peaks.csv)

| 水果 | 条件 | 成功配对 | Repaired 峰值均值 (N) | V1 峰值均值 (N) | 峰值增量均值 (N) | 峰值处目标差均值 (N) | 峰值处残差差均值 (N) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 苹果 | Standard | 10 | 1.9135 | 1.9474 | +0.0339 | +0.0026 | +0.0313 |
| 苹果 | Carry pulse | 3 | 1.9108 | 1.9275 | +0.0168 | +0.0003 | +0.0164 |
| 橙子 | Standard | 10 | 1.8665 | 1.9005 | +0.0340 | +0.0070 | +0.0270 |
| 橙子 | Carry pulse | 3 | 1.8759 | 1.8982 | +0.0223 | +0.0018 | +0.0205 |
| 番茄 | Standard | 10 | 1.7141 | 1.7529 | +0.0388 | +0.0299 | +0.0089 |
| 番茄 | Carry pulse | 3 | 1.7122 | 1.7668 | +0.0546 | +0.0279 | +0.0267 |
| 芒果 | Standard | 9 | 1.8048 | 1.8265 | +0.0218 | 0.0000 | +0.0218 |
| 芒果 | Carry pulse | 3 | 1.8019 | 1.8276 | +0.0257 | 0.0000 | +0.0257 |

`Contact` 和 `Support check` 的配对阶段峰值完全相同。`Lift`、`Hold` 和 `Transport` 的 V1 阶段峰值有部分增量，V1 在这三个阶段最大的单指峰值分别为 1.6001、1.5823、1.6970 N，与各试次的全程峰值仍出现在 `PLACE` 一致。Carry pulse 在 `TRANSPORT` 注入，12 个扰动配对的全程峰值均随后出现在 `PLACE`。释放与撤离的阶段峰值差值范围为 −0.1708 至 +0.1542 N，V1 该阶段的最大绝对峰值为 1.5888 N。 [阶段配对数据](../outputs/sharpa/wrench_v2_v1_diagnosis/paired_stage_peaks.csv)

圆果在 `PLACE` 下降和台面承重确认期间继续调用 `grasp_command()`。Repaired 用名义目标进行位置反馈，V1 使用分配目标，并在原始力超过软件界限后开指。位置伺服只能影响随后物理步的关节和接触响应。圆果 Repaired 峰值处目标为 1.500 N，V1 为 1.499–1.532 N，V1 峰值处 `实测 − 目标` 为 0.207–0.474 N。上表将各自峰值分解为同时刻的记录目标和残差，显示苹果与橙子的平均增量以残差差为主，standard 番茄以目标差为主。两个峰值各取自自己的物理步，这一恒等式无法将设定值、滤波、位置滞后和落台载荷分解为独立因果效应。 [圆果放置逻辑](../scripts/sharpa/fruit_grasp/tactile_benchmark.py#L238) · [V1 圆果适配](../scripts/sharpa/fruit_grasp/multifinger_scene.py#L146)

芒果的 `PLACE` 在检测到台面反力超过 0.20 N 时停止慢速下降并保存整组关节位置目标。后续 `adjust_support_height()` 继续移动腕部，将果实重量转给台面，夹爪复用保存的关节位置目标。24 个成功芒果试次的峰值均出现在该持位区间，距记录的持位事件 36–88 ms。力参考列延续上一次 `wrap_hand` 的重构值，两种方法均为 1.65 N。持位期间的 `实测 − 参考` 在 Repaired 为 0.144–0.168 N，在 V1 为 0.168–0.184 N。接触与姿态历史以及持位后的腕部负载转移仍可能影响峰值。 [扫描芒果放置逻辑](../scripts/sharpa/mango/single_scan_grasp.py#L324) · [芒果力参考重构](../scripts/sharpa/mango/multifinger_mango.py#L20)

V2 可用同 seed 对照检验该解释。固定模型、初始位姿和分配策略，仅改变 `PLACE` 中的手部反馈或手–台面负载交接，并记录每步实测力、有效参考、实际关节目标、台面反力以及保护动作。对同时启用新版分配与内环的方法，采用相同的全程峰值，再分阶段检查力峰是否推迟到释放或恢复。现有 V1 数据给出了优先干预窗口。

## 刚度样本为何稀少

按 100 Hz 状态记录重放在线刚度拟合。在线入口只在 `PROBE`、`WRAP`、`CONTACT`、`FORCE_ADJUST` 使用有效帧中的单接触点和接触置信度 ≥0.50。0.18 N 是另行统计的活跃指垫阈值；在这批记录中，符合在线入口条件的样本全部也达到 0.18 N。后续门槛采用原实现，包括 0–8 mm/s 的沿法向闭合速度、相对窗口锚点 ≤1.2 mm 的接触点位移及 ≥0.97 的法向点积、0.24 s 窗口内至少 6 个样本、至少 35 μm 的积分闭合行程、至少 25 mN 的法向力变化、正斜率以及 R² ≥0.70。 [在线采样入口](../src/fruit_sorting/control/adaptive_grasp_controller.py#L27) · [刚度拟合](../src/fruit_sorting/sensing/contact_properties.py#L34)

两种方法各 52 次试验的计数完全一致。每种方法有 49,310 个有效探测指垫样本，15,516 个符合单点入口及活跃阈值，11,151 个符合闭合速度门槛。每个追加样本都可更新滑动窗口，其中 7,993 个窗口达到 6 个样本，覆盖 260 个「试次×指垫」中的 247 个，最长 25 个样本。整个重放没有由接触点位置或法向变化触发的重置。仅 9 个窗口达到 35 μm 行程，8 个也达到 25 mN 力变化，最终 0 个通过斜率与拟合质量门槛。重放与日志置信度逐样本完全一致，均为 0。在这批轨迹中，局部法向激励行程不足是主要流失关口。 [逐指刚度门槛计数](../outputs/sharpa/wrench_v2_v1_diagnosis/stiffness_attrition.csv)

## 复算

```bash
python scripts/sharpa/fruit_grasp/diagnose_multifinger_v1_peaks.py --jobs 12
```

结果位于 `outputs/sharpa/wrench_v2_v1_diagnosis/`。`trial_peaks.csv` 包含各试次峰值和参考来源，`phase_digit_peaks.csv` 包含每个原始阶段的五指峰值，`paired_trial_peaks.csv` 与 `paired_stage_peaks.csv` 提供逐 seed 差值，`peak_windows.csv` 保留各试次峰值前后最多 150 ms 的物理样本。`stiffness_attrition.csv` 逐试次、逐指给出刚度拟合重放的各级通过计数。图中每个阶段点代表一个双方均成功的配对，峰值轨迹选择每种果实全程增量最大的配对并按各自峰值对齐。 [阶段图 PNG](../outputs/sharpa/wrench_v2_v1_diagnosis/phase_peak_deltas.png) · [阶段图 SVG](../outputs/sharpa/wrench_v2_v1_diagnosis/phase_peak_deltas.svg) · [峰值轨迹 PNG](../outputs/sharpa/wrench_v2_v1_diagnosis/place_peak_traces.png) · [峰值轨迹 SVG](../outputs/sharpa/wrench_v2_v1_diagnosis/place_peak_traces.svg)
