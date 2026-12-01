# 2026-12-01 几何—力学联合抓取规划

Geometry-Wrench Guided Grasp Planning（GWGP）复用固定相机 RGB-D、SHARPA WAVE 关节约束和冻结 V3 触觉控制。比较 A 原候选搜索、B 联合规划、C 联合规划加触觉验证与有界重抓。三组共用初始场景、RGB-D 输入和芒果版 V3 位置执行适配器。

## 实现与接口

旧规划已经按 RGB-D 估计的椭球与预成形路径筛选候选，也包含静态上举和少量力矩探针。GWGP 在此基础上复用同一视觉组件和手臂逆解，按可见表面主轴对腕部偏移、偏航与倾斜进行通用的邻域展开。每个候选沿原开手、预成形、提运路径检查关节和几何，在 scratch 模型额外采样实际接近使用的小指单独探测与五指协同闭合。既有掌面、台面和关节门限继续生效。新规划在任意采样位形检测到超过 0.04 mm 的手部自穿透时淘汰该候选。

候选接口 `GraspCandidate.to_dict()` 输出稳定标识、世界系腕姿和接近方向、22 轴预成形位置、每指预计接触位置和朝果体的法向、置信度和剩余闭合量、掌面与台面间隙、关节可行性及观测不确定度。视觉得分采用可见点最近距离、法向一致度及局部 PCA 粗糙度和凹陷风险。遮挡区的接触是带低置信度的椭球假设。已有 RGB-D 模块负责成像、分割、尺寸和主轴。接入其他视觉算法时传入米制世界系点云、中心、尺寸、主轴和观测不确定度，继续由现有工作台生成手部姿态。 [候选与评分接口](../src/fruit_sorting/planning/gwgp.py) · [正式 scan003 JSON 样例](../outputs/sharpa/gwgp_mango_results/report/candidate_interface_example.json) · [芒果集成](../scripts/sharpa/mango/gwgp_mango.py)

每指预计接触建立 V2 抓取矩阵 $G$，将局部八条非负摩擦锥射线展开为矩阵 $B$。规划采用工程摩擦先验 0.68，依据该指视觉置信度收紧。每指上限取统一软限与 V3 分配上限的较小值，再按预测闭合余量和置信度折减。重量使用静止桌面触觉承重。力用重量 $W$ 归一化，力矩用 $W\ell$ 归一化，$\ell=0.04$ m。LP 的变量为射线权重 $\lambda$、载荷扰动幅值 $a$ 或峰值 $p$。

- **向上静态能力**。令 $g=0$，用归一化竖向方向 $d=e_z$ 求最大 $a$。满足 $GB\lambda=g+ad$、$\lambda\ge0$ 及各指法向上限。
- **方向裕度**。令 $g=e_z$，分别取正负 $x/y$ 的力和正负 $x/y/z$ 的力矩方向为 $d$，求最大 $a$，再还原为 N 或 N·m。
- **最低峰值**。在 $GB\lambda=e_z$ 下最小化 $p$，附加每指累计法向力不超过 $p$。求解无可行解时保留欠支撑证据。
- **排序**。仅对通过硬门限的候选，使用归一化上举能力、双向侧力及力矩储备、对向性、旋转指标、视觉置信度和峰值力风险评分，保留小权重原评分用于几何偏好。残余位置执行能力由闭合量保守代理。静态边界用于排序，实际支撑取决于触点形成、姿态和接触动态。

C 在 WRAP 或稳定驻留时对比预测与实际接触位置、法向和可有效支撑的指尖，记录实测旋量、滑动、摩擦余量与台面载荷。趋于无对向且持续下压桌面的早期观测可中断包络。实际 V3 仅在已有承重转移通过后接管，避免用空中抓取的法向补偿代替对向构型的建立。重抓只在验证外部支撑后开指，沿带间隙校验的真实路径撤退，重新拍摄点云并排除首个候选。在 80%–92% 台面载荷区间尝试限速回座，在二次预成形之前等待原支持判据持续成立。所有成功、撤退、二次接近和二次触碰分别记录。 [V3 芒果适配](../scripts/sharpa/mango/gwgp_mango_control.py) · [冻结的物理重抓](../scripts/sharpa/mango/trwo_mango_regrasp.py)

## 方案与数据口径

开发先用旧失败种子 170310–170311。正式使用 171100–171104 的位置及 ±3° 偏航扰动，每扫描每策略五次。正式三种扫描都已有开发历史，此处评价已知扫描上的独立姿态和初始位置。scan001 历史配置只允许工作空间规划，其搜索记录也已存在。模型尺寸随扫描资产固定。本次保持物理参数与安全门限，候选选姿和是否启用早期校验及一次重抓是策略差异。

真实记录保存在独立试次目录。`adaptive_candidates.json` 保留候选评分、原评分和硬拒绝原因。`gwgp_tactile_validation.csv` 保留接触误差及实测旋量。比较使用独立场景生成、初始 XY、偏航、场景模型和 RGB-D 输入哈希。`mango_control.json` 说明试次是否实际进入 V3 支撑控制。芒果完整成功使用既有料盘边界与稳定承重判据。

## 历史失败诊断

- **scan002**。正式旧种子多次在探测时出现无名指和小指近节连杆互碰。旧预成形路径与分指预计触点未覆盖探测和联合闭合，实际内穿约 0.064 mm 时触发 1.50 N 保护。另一种安全位姿能进入 WRAP，食指实际维持载荷不足且波动超出稳定窗。撤退后的旧二次接近只有约 0.027 mm XY 变化和 0.11° 转动，真正触发的是单帧桌面力比 ±0.07 N 门限多偏离 0.0035 N。
- **scan003**。早期一次掌面距离查询的数值零可以被独立凸分离证书解释，但整体掌面最小可证间隙仍低于 6 mm。通过接近的旧试次有五指且对向性较强，实测接触构型在保守安全力约束下的最大静态竖向容量约 3.37 N，小于约 4.15 N 的重量。部分回座时台面约承担 86%，旧回座在 80% 以上停止下降，确认却要求 92% 中位数，形成停滞区。新逻辑只在对向与间隙均满足时作小幅回座，正式仍观察到回座超时。
- **松弛与原点**。抽查 193 条 V2 芒果求解，含各 70 条 TRANSPORT 和 PLACE 松弛。把同一组实测触点力从腕锚定视觉中心移到仿真质心后，实测力矩中位数分别从 3.64、3.70 mN·m 降到 0.41、0.08 mN·m。同期 LP 记录约 20.47、28.12 mN·m。重建检查支持力矩方向和逐点聚合。真实摩擦、接触偶矩、保守的目标上下界和代价共同影响残差。单独移动模型原点有时反而增大固定零力矩目标的残差。松弛不能直接等同于实际失稳。

[几何和低摩擦详细诊断](2026-12-01_mango_geometry_failure_diagnosis.md) · [历史点云与几何诊断输出](../outputs/sharpa/gwgp_v1_diagnosis)

## 真实芒果配对

### 首批冻结，45 次、15 组三策略

表中依次统计进入探测、探测确认后进入包络、稳定抓取后进入抬升、完成承重转移进入 HOLD 和最终入筐。各格分母均为 5。阶段统计采用首次尝试，全程结果包含重抓。

| 扫描 | 策略 | 进入探测 | 探测确认 | 开始抬升 | 进入 HOLD | 最终完成 |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| scan002 | A | 5 | 2 | 1 | 1 | 0 |
| scan002 | B | 5 | 5 | 1 | 1 | 0 |
| scan002 | C | 5 | 5 | 0 | 0 | 0 |
| scan003 | A | 3 | 3 | 3 | 0 | 0 |
| scan003 | B | 4 | 4 | 4 | 0 | 0 |
| scan003 | C | 4 | 4 | 4 | 0 | 0 |
| scan004 | A | 5 | 5 | 5 | 5 | 5 |
| scan004 | B | 5 | 5 | 5 | 5 | 5 |
| scan004 | C | 5 | 5 | 0 | 0 | 0 |

B 比 A 改变了 9/15 次首选姿态。把两种评分限制在相同的 GWGP 安全候选池内，B 的首选仍有 7/15 次不同，说明新评价确实改变了排序。三扫描各 5/5 能产生安全候选，B 的安全候选总数分别为 5、21、22，A 为 11、5、12。scan002 的探测确认从 2/5 到 5/5，手部自接触峰值中位数由 1.501 N 降到 0.968 N，限制转向 5 指包络或放置。scan003 进入抬升从 3/5 到 4/5，所有进入抬升的 B 试次仍未充分卸除台面载荷。预测－实测接触距离和实际力矩残差逐试次保留，现有数据支持阶段改善，尚未提高完整入筐率。两个正式批次选中的 48 个 B/C 候选均未在保守摩擦和闭合上限下获得精确的静态重力平衡解，最低峰值和该平衡点的扰动余量在这些试次中不可用。现场排序仍使用向上容量、几何、对向性和置信度。scan004 仍存在多个真实成功，表明需继续校准预测容量，不能把模型欠支撑直接用于停机。

C 首批在 scan004 初期包络看到短时双指接触和台面增载，误以为失载持续，五次全部停在首次抓取成功之前。此批 4 次 scan002 和 3 次 scan004 完成物理撤退。scan004 的 3 次确实重新接近并再次接触，三次又触发同一早停，完整结果为 0。scan002 四次成功撤退从失败到重规划退出的事件间隔约 6.30 s。scan004 三次实际重抓的失败至退出间隔中位数约 13.13 s。这个批次保留全部失败轨迹。[首批逐次 CSV](../outputs/sharpa/gwgp_mango_results/batch_indexes/gwgp_mango_formal/summary.csv) · [首批阶段图](../outputs/sharpa/gwgp_mango_results/report/stage_completion.png) · [scan004 真实失败重抓回放](../outputs/sharpa/gwgp_mango_results/report/gwgp_supported_retry.mp4)

### 误触发复核，27 次、9 组新种子

将早期下压分支限制到预测支撑低于稳态重量 55% 的候选，保持触觉持续时间和恢复安全门限。55% 选在历史开发候选的欠支撑与可接近区间之间。复核使用 171130–171132，单列于上一批次。scan004 三组均 2/3，唯一共同失败在 SIZE_ESTIMATE，C 在完成的两组未误触发。scan002 的 B 探测确认 3/3，A 为 1/3。B 在一例完成承重转移，最后放置失败。C 两次受支撑撤退后没有找到可执行的不同候选。scan003 各组入筐 0/3，B 更改了所有三次首选，稳定抓取和承重转移完成数未增加。三扫描各组最后结果为 0/3、0/3、2/3。[复核逐次 CSV](../outputs/sharpa/gwgp_mango_results/batch_indexes/gwgp_mango_guard_validation/summary.csv)

### scan002 自主重抓开发

用旧失败种子再次检查不同候选覆盖和果台触觉支撑。局部候选补充阶段的两次轨迹完成真实二次接近，但新增的连续紧公差驻留无法通过。进一步使用 80 ms 承重包络与原始单点 ±0.07 N 门限，先确认手指无载再按原预成形逻辑继续。两次仿真均完成退回、重新成像、选不同候选、真实二次接近和二次接触，最后分别在指间自碰预警和持续欠支撑中安全终止，最终 0/2。局部候选和包络设置由专用开发配置启用，前述两批正式结果保持独立。部分回座阶段使用原位置保持模式，台面负载跌出部分承重区间后重新交给冻结的严格回座条件。该分支在这两批正式日志中未触发。下一步应优先解决小指和无名指的联合接触形成，而非强化欠支撑情况下的闭合力。[开发配置](../configs/experiments/gwgp_mango_retry_development.json) · [二次接触逐次 CSV](../outputs/sharpa/gwgp_mango_results/batch_indexes/gwgp_mango_dev_retry_envelope/summary.csv) · [连续二次接触回放](../outputs/sharpa/gwgp_mango_results/report/gwgp_development_scan002_second_contact.mp4)

[三模型点云](../outputs/sharpa/gwgp_mango_results/report/scan_point_cloud_geometry.png) · [候选腕姿](../outputs/sharpa/gwgp_mango_results/report/selected_candidate_poses.png) · [候选旋量评分](../outputs/sharpa/gwgp_mango_results/report/candidate_wrench_scores.png) · [预测和实测触点](../outputs/sharpa/gwgp_mango_results/report/predicted_actual_contacts.png)

## 低摩擦解释

历史 0.70 倍条件下的 18 次运行均失败。苹果试抬时实际预载对应的安全容量低于需求。番茄在接近静止的 HOLD 失载，表明降低搬运速度无法单独解除支撑问题。scan004 按实际场景 XML 的 0.70 滑动摩擦及真实质心重算，承重转换时的安全上限模型容量约 3.55–3.63 N，而以实测法向力作上限时约 1.98 N，低于约 2.14 N 支撑需求。滑移后触点构型进一步丢失。这部分属于离线分析，工程优先项是对向几何、预载和桌面承重转移。 [支撑容量重算](2026-12-01_mango_geometry_failure_diagnosis.md)

## 固定小储备与自适应反射

之前中断的 24 个目录均属第一波并行任务。工具启动后用户回合中断，事发时驱动器还未收到完整试次结果。档案校验通过，保留场景、目标与日志，继续排除在分母之外。新入口逐试次持久化结果，先通过四策略冒烟，再使用独立种子 171210–171214 完成 200 次正式试验，覆盖 50 个四策略配对。

| 搬运条件 | Repaired | V2 | V3 固定 | V3 自适应 |
| --- | ---: | ---: | ---: | ---: |
| 标准，苹果和番茄 | 10/10 | 10/10 | 10/10 | 10/10 |
| 0.50 N，负 Y，180 ms | 10/10 | 5/10 | 10/10 | 10/10 |
| 0.50 N，负 Y，300 ms | 10/10 | 5/10 | 10/10 | 10/10 |
| 0.50 N，斜向，180 ms | 10/10 | 10/10 | 10/10 | 10/10 |
| 0.70 N，负 Y，目标 180 ms | 0/10 | 0/10 | 0/10 | 0/10 |
| 合计 | 40/50 | 30/50 | 40/50 | 40/50 |

两种 V3 在全部 50 个配对中的完成结果一致。固定策略与自适应使用相同触发、风险、投影、限幅和位置环，变化量仅为启动后的储备幅值。在 0.50 N 负 Y、180 ms 的共同成功组中，苹果峰值均值为固定 1.899 N、自适应 1.951 N，番茄为 1.861、1.917 N。300 ms 结果方向一致。0.70 N 两种反射均在约 +12 ms 启动，约 +24 ms 可失去多数对向触点，进入恢复时脉冲实施受到状态机截短。较大自适应储备未避免构型塌缩。按本协议，固定小储备是更简单、峰值更低的候选。 [独立储备协议、计时、恢复和配对结果](2026-12-01_gwgp_reserve_comparison.md)

## 复现

在已准备的 `fruit_mujoco` 环境、冻结资产和项目根目录执行。V3 控制参数在 `trwo_v3.json`，扫描模型与固定台面由 V2 配置引用。每条命令应使用不存在的输出目录。批次原始文件包括模型、点云、仿真时间序列、决策和失败状态。

~~~bash
export PYTHONPATH=src:/home/lyc/.cache/fruit_sorting/mango_real_scans
export MUJOCO_GL=osmesa OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 LP_NUM_THREADS=1 MPLBACKEND=Agg
export LD_LIBRARY_PATH="$CONDA_PREFIX/lib/osmesa:$LD_LIBRARY_PATH"
python scripts/sharpa/mango/gwgp_benchmark.py formal --output outputs/sharpa/gwgp_repro_formal --jobs 8
python scripts/sharpa/mango/gwgp_benchmark.py guard_validation --output outputs/sharpa/gwgp_repro_guard --jobs 8
python scripts/sharpa/mango/gwgp_benchmark.py development --suite configs/experiments/gwgp_mango_retry_development.json \
  --output outputs/sharpa/gwgp_repro_retry --jobs 2
~~~

[芒果协议](../configs/experiments/gwgp_mango.json) · [图表工具](../scripts/sharpa/mango/report_gwgp.py) · [正式与开发原始包](../outputs/sharpa/gwgp_mango_results/gwgp_mango_initial_trials.tar.zst) · [复核与重抓原始包](../outputs/sharpa/gwgp_mango_results/gwgp_mango_guard_and_retry_trials.tar.zst)

代码回归共 119 项通过。集成审计单独核对全部 24 个芒果三策略配对、通过硬筛选后的真实选姿，以及两次 scan002 二次接触前后连续的 2 ms 物理时钟。 [测试记录](../outputs/sharpa/gwgp_mango_results/pytest.log) · [集成审计](../outputs/sharpa/gwgp_mango_results/integration_audit.log)
