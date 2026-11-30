# 2026-12-01 研发入口

全部任务从 11 月 30 日算法冻结状态开始。按 P0、P1、P2 排序，前三项先建立可重复的几何或控制证据。旧正式批次保留为比较材料，新增实验使用独立输出目录。

## P0 复核 scan002 与 scan003 失败几何

- **已有证据**　scan002 的 V2 探测多次触发相邻指碰撞，芒果撤退正式试次又出现包络超时和二次接近的稳定就位保护。scan003 先后暴露掌部保护及五指接触仍不足以完成承重转移。读取逐次 `trajectory.csv`、`five_finger_state.csv`、`fruit_pad_points.csv`、`telemetry.csv`、`physical_regrasp.json` 和候选日志，并对齐最早安全事件与后续失败。 [V2 几何索引](../outputs/sharpa/wrench_v2_results/batch_indexes/wrench_v2_formal_geometry/summary.csv) · [V3 芒果轨迹](../outputs/sharpa/trwo_v3_mango/trwo_v3_mango_trials.tar.zst)
- **代码与配置**　复用 `_path_check`、`_contact_predictions`、`surface_profile` 和独立凸分离计算，把掌面、指间和果台接触分开。逐帧核对指腹接触点、法向及台面和手部负载。 [规划几何](../scripts/sharpa/mango/adaptive_planner.py) · [间隙证书](../scripts/sharpa/mango/wrench_mango_geometry.py) · [芒果案例](../configs/fruits/mango/adaptive_grasp.json) · [基准参数](../configs/experiments/wrench_v2.json)
- **验收**　每个失败种子输出首因与直接终止条件、危险的相邻指组合、最低获证间隙及承重差。区分几何查询异常、联合闭合碰撞与有效旋量不足。scan004 同条件用作路径和接触对照。

## P0 联合评价视觉候选与力学质量

- **已有证据**　三种扫描的预估可达指与对向指数相近，实际联合闭合和台面过渡不同。候选排名要能够解释这一差异。 [三扫描诊断](2026-11-30_trwo_v3_mango_regrasp.md)
- **代码与配置**　从 `plan_adaptive` 和 `_score` 的候选评分、`_path_check` 的轨迹与 `MangoWrenchGeometry` 的凸证书进入。复用抓取矩阵及旋量 LP，先做同一 RGB-D 帧下的候选排序对照。将联合闭合最小指间间隙、有效负载支撑与力集中纳入评价，继续使用已校准的硬安全门限。 [候选规划](../scripts/sharpa/mango/adaptive_planner.py) · [抓取矩阵](../src/fruit_sorting/control/grasp_geometry.py) · [基准配置](../configs/experiments/wrench_v2.json)
- **验收**　为同一扫描和种子给出排名变化、失败候选的淘汰原因和有效接触预估与实际加载的一致性。按独立姿态种子比较首次完成率。

## P0 固定小储备与自适应反射的独立对照

- **已有证据**　0.50 N 负 Y 上两种储备均为 6/6，固定版峰值较低。先锁定风险、位置环、投影、力限和其它公共参数，通过 `ours_v3`、`v3_no_reserve` 区分幅值策略。采用独立种子，预先固定更强扰动、斜向扰动和局部摩擦不对称条件。 [V3 消融逐次表](../outputs/sharpa/trwo_v3_results/batch_indexes/trwo_v3_ablation/summary.csv) · [冻结参数](../configs/experiments/trwo_v3.json)
- **代码与配置**　从 `TactileReflex.command` 与 `ReflexWrenchController` 的现有策略入口运行。既有暂停批次草案保存了 171010–171013、0.50–0.80 N 梯度、0.55 N 斜向和不对称接触建议，以及可审查的配置补丁。草案没有完整试次，重新确认协议后选新输出目录。 [反射算法](../src/fruit_sorting/control/tactile_reflex.py) · [圆果入口](../scripts/sharpa/fruit_grasp/trwo_benchmark.py) · [暂停草案](../outputs/sharpa/trwo_v3_reserve_suspended_2026-11-30/experiment_config.json)
- **验收**　逐条件报告完成率，峰值只在共同成功样本比较。同步报告失载延迟、峰值反射幅值、饱和率、腕相对转动与恢复删失，判断在哪个扰动或几何区间额外储备开始产生稳定性收益。

## P1 低摩擦的预载、构型和速度

- **已有证据**　0.70 倍摩擦 0/18。苹果试抬未通过承重确认，番茄在近静止 HOLD 即发生失载，芒果主要在预成形和转移承重退出。 [逐次失败](../outputs/sharpa/trwo_v3_diagnosis/friction_070_trials.csv) · [模型容量](../outputs/sharpa/trwo_v3_diagnosis/contact_support_capacity.csv)
- **代码与配置**　以 `friction_085` 和 `friction_070` 为起点，沿用 MJCF 摩擦挑战、`confirm_support` 与芒果承重过渡。分别隔离在原安全力上限内的预载、对向接触构型和运动速度。番茄保留静止测试以识别摩擦预载瓶颈。 [挑战实现](../scripts/sharpa/fruit_grasp/wrench_challenges.py) · [圆果试抬](../scripts/sharpa/fruit_grasp/tactile_v2_scene.py) · [芒果力反馈](../scripts/sharpa/mango/adaptive_control.py)
- **验收**　报告抬升前后手台承重、对向指保持、阶段成功和完整成功。诊断真值容量与实际闭环结果分别记录。

## P1 完整物理撤退、重新定位和二次抓取

- **已有证据**　正式 scan002 种子 170311 验证受支撑释放、约 54.7 mm 竖直撤退、重观测与一次二次接近。scan003 两次回座承重超时。 [正式索引](../outputs/sharpa/trwo_v3_mango/index/formal_summary.csv) · [连续回放](../outputs/sharpa/trwo_v3_mango/replays/scan002_seed_170210_supported_retreat.mp4)
- **代码与配置**　用 `PhysicalRegrasp.recover_table_support`、`retreat_supported` 和现有 RGB-D 关联。优先调研厚果未完成载荷转移时的近台回座路径，以及薄果释放后的稳定判定与重新定位。 [撤退实现](../scripts/sharpa/mango/trwo_mango_regrasp.py) · [RGB-D 跟踪](../src/fruit_sorting/perception/mango_multitarget.py) · [案例配置](../configs/fruits/mango/adaptive_grasp.json)
- **验收**　每次从同一物理时钟审计承重确认、开指、撤退、目标重关联和第二次接近。设定一次有限重试，分别统计撤退成功、第二次接近和完整分拣。接触和间隙保护继续生效。

## P2 异步旋量优化及延迟

- **已有证据**　V3 快路径 P95 1.69 ms，慢 LP P95 4.98 ms，完整周期 P95 6.67 ms、P99 8.46 ms。 [计时逐周期](../outputs/sharpa/trwo_v3_results/control_profile/ours_v3/control_profile.csv)
- **代码与配置**　从 `WrenchGraspController.command`、`ReflexWrenchController.command` 和计时入口隔离 LP。以后验证带时戳的输入快照与有界参考年龄、过期丢弃和失效回退，避免更新导致旧姿态旋量覆盖新接触。 [全局控制](../src/fruit_sorting/control/wrench_grasp_controller.py) · [快路径接入](../scripts/sharpa/fruit_grasp/trwo_scene.py) · [时钟与频率配置](../configs/experiments/trwo_v3.json) · [计时工具](../scripts/sharpa/fruit_grasp/profile_trwo_v3.py)
- **验收**　用一致轨迹报告带与不带求解周期的端到端分布和超预算次数，并分别测试参考过期、触点切换、回退与停机。仿真时钟和墙钟分别报告。
