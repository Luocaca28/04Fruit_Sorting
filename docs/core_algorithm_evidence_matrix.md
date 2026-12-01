# 核心算法证据矩阵

证据强度按主张评估。直接证据来自同工况配对或独立消融，局部证据限定在被测模型和工况，间接证据主要来自代理量或多个模块共同改变。失败导致的低接触力保留在全部试次统计中，峰值性能采用共同成功子集解读。

| 主张 | 对应模块 | 数据和对照 | 消融或反例 | 证据强度与局限 |
| --- | --- | --- | --- | --- |
| 多指协同力分配优于修复后的独立逐指控制 | [V1 分配器](../src/fruit_sorting/control/force_allocator.py) 与 [协同控制](../src/fruit_sorting/control/adaptive_grasp_controller.py) | 52 个配对。Repaired 与 V1 均为标准 39/40、0.25 N 负 Y 12/12。V1 在 51 次中实际接管。 [正式合并表](../outputs/sharpa/core_algorithm_2026-11-30_formal/report/aggregate.csv) | 唯一共同失败早于接管。共同成功的峰值逐对都上升，平均 +0.0318 N。多个果类搬运合力仅小幅下降，番茄没有同方向变化。 | 对真实接管和力重分配有直接证据。当前协议下对成功率提升或峰值下降没有支持。原始逐指组较弱，Repaired 是隔离协同分配的主对照。 |
| 六维旋量优化改善抓取稳定性 | [抓取矩阵](../src/fruit_sorting/control/grasp_geometry.py) 与 [旋量 LP](../src/fruit_sorting/control/wrench_allocator.py) | 同批 V2 和 V1 的 29 个共同成功配对中，V2 峰值平均下降 0.139 N。去旋量后模型平均力残差升至约 1.17–2.00 N。 [代价与残差](../outputs/sharpa/wrench_v2_results/report/wrench_allocations.csv) | 去旋量的四水果标准各一例均完成。0.50 N 负 Y 苹果 V2 0/2、V1 2/2。正式 2,168 次 relaxed 中 2,142 次来自芒果，1,784 次出现在最终成功试次。 | 对仿真模型的旋量跟踪有直接证据。实际稳定性主张仅有间接证据，需要在接触和难度匹配条件下隔离旋量项。LP 松弛还受中心、摩擦和接触模型误差影响。 |
| 峰值罚项和放置承重卸载降低峰值 | [峰值辅助约束](../src/fruit_sorting/control/wrench_allocator.py) 与 [台面支持位置反馈](../scripts/sharpa/fruit_grasp/wrench_grasp_scene.py) | 独立种子标准工况的完整 V2、去峰值、去卸载、均去除。相对完整 V2，苹果峰值均值分别增加约 0.151、0.021、0.147 N，番茄约 0.103、0.054、0.112 N。每格 3 次。 [放置消融图](../outputs/sharpa/trwo_v3_results/report/placement_ablation.svg) | 峰值都出现在 PLACE。两者均去除的增量小于两个单独增量的和。强脉冲苹果去峰值后 3/3，搬运合力 3.809 N，高于 V3 的 3.619 N。 | 两个消融效应在小样本标准工况中有直接证据，单独去峰值影响较大。组合增量存在交互，历史 0.139 N 总降幅无法按两个模块的单独增量分摊。 |
| 快速触觉反射改善强扰动恢复 | [触觉反射](../src/fruit_sorting/control/tactile_reflex.py) 和 [V3 位置接入](../scripts/sharpa/fruit_grasp/trwo_scene.py) | 0.50 N 负 Y 三个独立苹果配对，完整 V3 3/3、V2 和去快路径均 0/3。V3 冲击约 +12 ms 触发，窗口后位移峰值均值约 0.496 mm。 [强脉冲逐次表](../outputs/sharpa/trwo_v3_results/report/pulse_metrics.csv) | Repaired 同组也是 3/3。番茄 V2/V3 均 3/3，V3 单指峰值和位移均增。其余 24 组完整 V3 安静通过并保持 V2 峰值。 | 对特定苹果工况有直接但小样本证据。跨果体、方向和强度的净收益仍需验证。苹果 3 个改善配对的双侧精确 McNemar 检验为 0.25。 |
| 自适应储备优于固定小储备 | [固定与变化幅值](../src/fruit_sorting/control/tactile_reflex.py)，[消融配置](../configs/experiments/trwo_v3.json) | 固定版和完整版在 0.50 N 负 Y 均 6/6。苹果全程峰值为固定 1.899、完整 1.951 N，番茄为固定 1.862、完整 1.918 N。 [快路径消融](../outputs/sharpa/trwo_v3_results/report/reflex_ablation.svg) | 固定版同样保留投影与限幅。去对向分配也为 6/6，番茄平均峰值升至 1.961 N。拟开展的更强扰动批次没有完成记录。 | 当前样本支持小储备可保住该档成功率。自适应优越性和对向分配的成功率增益尚无直接证据。 |
| 不规则水果几何泛化和物理重抓已可用 | [形状候选](../scripts/sharpa/mango/adaptive_planner.py)、[几何证书](../scripts/sharpa/mango/wrench_mango_geometry.py)、[撤退重抓](../scripts/sharpa/mango/trwo_mango_regrasp.py) | 保留几何的 V2 标称和 +4° scan004 各 2/2，标称去几何 1/2。V3 芒果专项 scan002/003/004 为 0/2、0/2、2/2。 [V2 扫描泛化](../outputs/sharpa/wrench_v2_results/report/mango_generalization.csv) · [V3 正式索引](../outputs/sharpa/trwo_v3_mango/index/formal_summary.csv) | scan002 确认一次连续物理撤退、重观测与二次接近，随后因稳定就位保护退出。scan003 超时停在回座，保持手指状态。 | 对 scan004 小姿态范围，以及 scan002 安全撤退流程有局部直接证据。对跨形状完整分拣和二次抓取成功尚无证据。 |
| 250 Hz 满足完整墙钟实时控制 | [V3 计时入口](../scripts/sharpa/fruit_grasp/profile_trwo_v3.py) | 单进程历史苹果回放，仿真采样间隔 4 ms，位置与物理步 2 ms，慢 LP 50 ms。快速路径中位数/P95 1.18/1.69 ms。 [V3 原始计时](../outputs/sharpa/trwo_v3_results/control_profile/ours_v3/control_profile.json) | 完整周期 P95 6.67 ms、P99 8.46 ms。V3 LP P95 4.98 ms，快路径与 LP 共线程。 | 仿真采样已测实。测得的完整周期尾部超过 4 ms 与 2 ms 预算。实体控制实时性尚未验证。 |
| 接触力代理能证明实际水果损伤降低 | [指标计算](../scripts/sharpa/fruit_grasp/multifinger_benchmark.py)、[触觉估计](../src/fruit_sorting/sensing/contact_estimator.py) | 原始 500 Hz 法向力峰值，1.5 N 超阈时长与积分，腕相对位移。报告保留全部试次与共同成功配对。 [配对指标定义](../outputs/sharpa/trwo_v3_results/report/report.md) | 压力分布、果皮应变、累积加载与成熟度尚缺实物校准和损伤标注。 | 对传感器和仿真力代理有可复算证据，对真实果体损伤无直接证据。 |

[研发总报告](2026-11-30_daily_research_summary.md) · [V1 峰值诊断](2026-11-30_v1_peak_force_diagnosis.md) · [V2 强扰动与低摩擦诊断](2026-11-30_v2_strong_pulse_diagnosis.md)

## 2026-12-01 几何规划与储备证据更新

| 主张 | 同条件证据 | 支持范围与局限 |
| --- | --- | --- |
| GWGP 改变候选排序及实际运动输入 | 首批 B 与 A 的首选不同 9/15，保留同一安全候选池后新旧评分仍有 7/15 不同。回归批次相同口径为 8/9、5/9。三组共用同一芒果 V3 执行适配，合计 72 次和 24 个匹配组。 [联合规划报告](2026-12-01_geometry_wrench_grasp_planning.md) | 对改变排序与实际选姿有直接证据。联合闭合、扩展候选和新评分均有作用，各自对阶段完成率的贡献尚未分离。 |
| 联合几何与力学规划提高不规则果体抓取 | 首批 scan002 探测确认 A/B 为 2/5、5/5，后续新种子为 1/3、3/3。首批 scan003 的进入抬升为 3/5、4/5，后续均 2/3。 [阶段图](../outputs/sharpa/gwgp_mango_results/report/stage_completion.png) | 对 scan002 探测改善有重复小样本证据。两批 scan002/003 全部未完成入筐。选中的 48 个 B/C 候选均无精确静态重力平衡解，最低峰值和精确负载下的扰动余量尚待实际触点与摩擦模型校准。 |
| 触觉验证能安全触发物理重抓 | 首批 C 的过早判定使 scan004 从 B 的 5/5 降至 0/5。加入低预测支撑条件后，三个新种子 A/B/C 均 2/3。另两次 scan002 开发试验完成连续物理撤退、重观测和二次接触。 [复核数据](../outputs/sharpa/gwgp_mango_results/batch_indexes/gwgp_mango_guard_validation/summary.csv) · [连续回放](../outputs/sharpa/gwgp_mango_results/report/gwgp_development_scan002_second_contact.mp4) | 对物理重抓流程有直接证据。两次 scan002 开发试验最终仍失败。预测早停的灵敏度、假阳性与观测不确定性要在更广的姿态范围单独评价。 |
| V2 芒果旋量松弛意味着真实不可行 | 193 个离线快照审计，重新以仿真质心表达后实测力矩明显减小。140 个抽样松弛帧在相同 1.95 N/指上限及相应放宽预测约束下有静态平衡解。 [求解与原点审计](2026-12-01_mango_geometry_failure_diagnosis.md) | 支持模型参考点、摩擦、软接触偶矩及分配约束共同影响。松弛状态仍需结合接触及运动证据解读。 |
| 自适应储备在独立测试中超过固定小储备 | 200 次、50 组配对，两种 V3 的成功结果逐组相同，均 40/50。0.50 N 负 Y 的 180 和 300 ms 固定版峰值较低，0.70 N 四策略均 0/10。 [独立储备对照](2026-12-01_gwgp_reserve_comparison.md) | 所测苹果、番茄和扰动范围支持固定储备作为优先策略，未观察到范围内的自适应优势。更强扰动导致早期丢失对向接触，扩大幅值不足以恢复构型。 |
