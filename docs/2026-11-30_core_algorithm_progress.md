# 2026-11-30 柔性感知水果分拣算法研发

## 历史恢复和当前工作台

从 `main` 的 `f74b3aed9220ad04ec8c1ce4339ac0df1716f723` 创建 `feat/adaptive-multifinger-grasp`。初始对照实现位于 `eced875815db5def20ef6ca130cac16dc4cf7369`，接触速度和离台支撑修复位于 `2e7b1cc`。原有结果和失败日志仍在原路径，新结果写入 `outputs/sharpa/core_algorithm_2026-11-30_*`。恢复本次执行所需的本地文本代码和配置时，沿用了工作区已有版本。

| 水果 | 模型和观测 | 历史抓取与完整任务 | 权重与当前阻塞 |
| --- | --- | --- | --- |
| 苹果 | 37 × 37 × 36 mm 半轴，刚体，五指独立触觉 | 旧基准固定、V1、V2 均为 10/10。工作台验证目标区域放置 | 无训练权重，默认圆果观测在复位时由仿真提供 |
| 橙子 | 35 mm 半径，刚体，五指独立触觉 | 旧基准固定、V1、V2 均为 10/10。工作台验证目标区域放置 | 无训练权重，默认圆果观测在复位时由仿真提供 |
| 番茄 | 34 × 34 × 32 mm 半轴，刚体，五指独立触觉 | 历史固定和 V2 均为 10/10，V1 为 0/10。本次同条件各复跑 10 次，结果一致 | 无训练权重，旧支撑准入与恢复的失效可复现 |
| 芒果 | `scan004` 视觉三角网格、单凸包碰撞、五指独立触觉、RGB-D 实际渲染 | 历史 B/D 均完成 `scan004` 入筐。本次重跑历史 D 再次完成。其他扫描件的历史边界案例有明确失败 | 有扫描和视觉数据，未找到 RL checkpoint 或策略权重 |

Panda–Sharpa 组合模型有 7 个 arm 执行器、22 个手部位置执行器及 5 个指尖 `touch` site。手部位置目标由每根手指的闭合协同进度经 `q_hand = q_ref + s @ D + spread` 生成，再经已有的轴限幅和步进。优化产生单位为 N 的指尖目标，后续位置环将误差转成协同进度增量。原模型的指尖 site 提供标量，三轴力和扭矩使用 MuJoCo 虚拟触觉适配器。仿真内的接触所有权、逐点速度、果体坐标变换和桌面载荷需要实体系统的对应观测才能移植。[MuJoCo 接触数据结构](https://mujoco.readthedocs.io/en/latest/APIreference/APItypes.html) · [接触力和点雅可比 API](https://mujoco.readthedocs.io/en/stable/APIreference/APIfunctions.html)

### 芒果

`assets/fruits/mango/real_scans/mango_scan_004/metadata.json` 保存扫描来源、哈希、尺寸和估计惯量。仿真实例外包尺寸约 90.41 × 68.21 × 63.54 mm，质量 0.218404 kg，主惯量约 [1.43471, 1.36007, 0.95034] × 10⁻⁴ kg·m²。指尖对果滑动摩擦配置为 1.0，果体与台面显式接触对为 0.97。单凸包用作刚体碰撞，外形渲染与碰撞分别加载，不同于果体形变。上述值用于场景和审计。新分配器从触觉和台面承重观测获取闭环输入。

恢复工作覆盖可见点云测量、候选腕姿与手型规划、碰撞和可达性筛选、接触法向构成的线性摩擦锥支撑证书及五指反馈。历史 D 从 7 个候选中保留 3 个，选中 `calibrated_prior`。这条路线是几何优化、规则控制和配对评测。视觉数据目录保存合成数据与标签，checkpoint 目录为空。本次复跑既有方法和资产，未启动训练。

本次历史复现的 D 持续 HOLD 2.200 s，搬运最大腕相对偏移 3.867 mm，放置边界余量 15.711 mm。全程五指峰值依次为 1.812、0.832、0.887、0.726、0.899 N。历史 `scan002_thin_fixture` 的 D 在探测时出现非探测指提前接触，`scan003_boundary` 在预成形触发掌部间隙保护，`scan001_workspace` 只授权规划检查。复现中 `choose_probe` 已存在，原 `f74b3ae` 保存了补丁，本分支将恢复的实际源码纳入版本管理。

### 番茄

在历史种子 112610–112619 的复跑中，旧版 4 次在 RECOVERY 触发手部自接触硬保护，6 次等待重新建立支撑而超时。历史逐步日志显示，初次抬腕时桌面仍承重，食指及中指的受力随后退出，果体偏移到拇指与小指之间。恢复阶段继续闭合产生食中指相邻关节区域碰撞。自碰是部分试次的终止事件，失去对向夹持出现在它之前。旧控制器的正向协同参数能缩短指尖到果体的几何距离，已有诊断没有发现闭合方向倒置。

修复版沿用 V2 的形状相关预成形、接触速度限制、平滑加载和支撑试抬。正式抬升前先执行 9 mm 试抬，并验证桌面卸载、指尖上举及对向支撑；条件失败时回落到台面，再启用有限重抓。固定策略和修复版在复跑中均完整通过 10/10。复跑结果与历史诊断分别位于 `core_algorithm_2026-11-30_history/tomato` 和 [番茄 V1 抓取失败诊断](tomato_grasp_failure_diagnosis.md)。

## 算法和控制接入

```mermaid
flowchart LR
    V["视觉或复位观测<br/>类别、中心、尺寸、腕姿、置信度"] --> P["预成形、低速探测与支撑准入"]
    P --> H["Panda + Sharpa 位置伺服"]
    H --> A["五指接触状态<br/>归属、力、法向、相对运动"]
    A --> B["窗口最小二乘<br/>等效接触响应"]
    A --> C["摩擦利用率与运动滞回<br/>逐指滑移风险"]
    A --> D["协同法向力分配"]
    C --> D
    D --> I["限速、力误差与协同关节目标"]
    B --> I
    I --> H
    D --> S["持续不可行时暂停或退出<br/>沿用已有状态机保护"]
    H --> E["独立评价<br/>抬升、搬运、放置、风险代理"]
```

### A. 接触状态

`ContactEstimator` 以指尖 geom 和目标果体实际碰撞 geom 的配对识别触点，支持同一果体多个凸包。手指自接触、手台接触、果台接触、手部非指尖接触均单独统计。对指尖 $i$，聚合 $N_i=\sum_j N_{ij}$、$T_i=\sum_j \lVert T_{ij}\rVert$，质心和法向采用 $N_{ij}$ 加权。切向模量和可避免方向抵消，合力与合力矩独立按矢量相加。力从接触局部系旋转到世界系，方向统一为手施于果体。果体系坐标为 $R_f^\mathsf{T}(p-c_f)$，法向只旋转。双侧点速度由各自刚体的点雅可比乘 `qvel` 得到，相减消除公共平移及计算点上的果体转动速度。输入保留逐点位置、方向、力、速度和外力矩，五指行保留聚合状态、接触历时和各关节位置、速度、指令。

### B. 接触响应估计

探测、包络形成或接触加载阶段，从可信单触点读取 $v_n=(v_{pad}-v_{fruit})\cdot n$，低速正向时积分为相对压缩代理 `delta`。长度 0.24 s 的滑窗用斜率 $\widehat K=\operatorname{Cov}(\delta,N)/\operatorname{Var}(\delta)$ 拟合。在触点丢失、相对速度超窗、局部坐标漂移或法向旋转过大时清窗。只有达到最小位移跨度 35 µm、力变化 0.025 N、拟合 $R^2\geq0.70$ 及至少六点才给估计。置信度与激励幅度和拟合质量有关。该量描述刚体网格和接触求解器的等效软接触响应，在当前协议中用于记录和分析。日志空字段表示不可辨识。

### C. 滑移风险

先用 `mu = 0.75` 的公共工程先验计算 $\rho_i=T_i/(\mu N_i+10^{-6})$，加入接触点相对切向速度、法向力衰减、切向力上升和触点数减少。融合值经 55 ms 时间常数平滑，超过 0.68 持续 60 ms 告警，低于 0.40 持续 120 ms 清除。突然丢失触点单独记录。分配掩码另外保留最近可信接触 55 ms，避免只因单帧漏触就归零。受力小于安全观测阈值的当前手指暂停加压。整体稳定性代理为 `1-max(risk_i)`。

### D. 协同分配 V1

稳态接管时记录已有抓取实测载荷 $F^{ref}$。圆果在试抬确认支撑后进入 LIFT 才接管，扫描芒果在稳定 HOLD 后进入 TRANSPORT 才接管。V1 继续使用已验证的接近、探测、姿态规划、抬升或释放保护。绝对目标限于统一的 1.95 N 工程上限及已有软限。正常分配中，单指从参考值释放量取 0.10 N 与 8% 的较小者，风险上升时可向稳定的其余手指分配小量储备。

五指力向量 $F$ 最小化对角凸目标 $J(F)=\sum_i(h_i F_i^2/2-b_iF_i)$。效用项由 $F^{ref}$ 锚定，平滑项由上一时刻 $F^{prev}$ 锚定，对低置信、滑移风险高、受力集中的指尖增大二次代价。线性项为 $b_i=1.22F_i^{ref}+0.65F_i^{prev}+0.18F_{preload}$，对角项为 $h_i=2.05+0.40r_i+0.20(1-c_i)$。对向接触成立时，使用

$$
 a_i=\max\{0,n_{i,z}+\mu\sqrt{1-n_{i,z}^2}\}(1-0.25r_i)(0.85+0.15c_i)
$$

近似单指单位法向载荷的上举能力，并约束 $a^\mathsf{T}F\geq1.28\widehat W$。$\widehat W$ 来自初始静止桌面承重。在逐指上下界、掩码、过载退让和 1.2 N/s 目标变化率约束内，若直接限幅不足以达到总支持需求，就对公共乘子 $\lambda$ 二分求根，$F_i=\operatorname{clip}((b_i+\lambda a_i)/h_i,l_i,u_i)$。

求解 50 Hz，五指观测 100 Hz，位置控制和原始物理轨迹 500 Hz。静态容量不足时采用有界参考回退，累计 160 ms 后进入既有暂停或终止逻辑。变化率导致的短暂不足在日志中记为 `slew_limited`。接触丢失的目标立即屏蔽，低层开指保护优先于正常变化率。D 策略的历史一次性摩擦锥证书仍用于其支撑流程，V1 的循环分配给出的上举标量是可解释的支撑代理。当前没有加入 6D 物体合力矩硬等式、执行器力矩反解和实验室材料标定。

## 对照协议与原始记录

| 策略 | 苹果、橙子、番茄 | 扫描芒果 |
| --- | --- | --- |
| Baseline | 原定时固定关节目标闭合 | Day 7 预定协同进度，沿用共用安全门控 |
| Original | 11 月 26 日逐指力环 V1 | 历史 Day 9 B，逐指力环 |
| Repaired | 11 月 26 日后 V2，几何、接触、试抬三项修复 | 历史 D，RGB-D 候选与渐进承重转移 |
| Ours-V1 | V2 支撑后接入共同分配器 | D 在搬运段接入共同分配器 |

标准条件使用配对种子产生同一初始 XY 微扰。脉冲条件在搬运开始 0.55 s 后，对果体施加世界坐标负 Y 方向 0.25 N，持续 0.18 s。提前终止的试次仍纳入各自组分母，脉冲响应统计只使用实际接收脉冲的试次。每个配对审计比较初始 XY、资产内容归一化后的物理场景哈希和初始观测哈希。圆果验收为目标放置，芒果核验入筐边界和静置承重。前期试跑使用独立的 112609 种子，并保留 0.50 N 应力条件的失败记录。

- `summary.csv` 为逐次结果。组间报告包含全部试次。成功、峰值和承载指标一起报告。
- `grasp_trajectory.csv` 或 `trajectory.csv` 为 500 Hz 物理时钟，包括关节状态、目标、接触和果体相对姿态。圆果另存空中夹持、运输目标和最终任务验收。芒果另存视觉轨迹、碰撞及入筐核验。
- `five_finger_state.csv` 是 100 Hz 逐指聚合、滑移和估计量，`fruit_pad_points.csv` 是同网格的逐接触点曲线，`five_finger_schema.json` 提供关节和几何名称映射、步长及实际脉冲边界。
- 统一风险门限设为 1.5 N，报告任一指超过该值的全程持续时间，各指超阈量的积分，以及承载窗的最大指占比。峰值用 500 Hz 果体触点力计算，历史 V2 公布的原 site 力口径另列。有效抬升统一要求离台至少 30 mm 且桌面反力低于 0.10 N。掉落记录要求非放置时从真实离台转为低位并持续 60 ms，异常退出前不足观测窗口时结合失败原因和相对位移解读。

## 实测结果

共 208 次独立仿真，包括 96 次三种子配对和 112 次标准扩展。标准组使用种子 112610–112619，脉冲组使用 112610–112612。52 个配对的初始 XY、物理场景和初始观测哈希全部匹配。51 次 Ours-V1 到达分配阶段并实际参与位置控制。一例扫描芒果在预成形退出，四策略同种子均失败。

每格为完整放置或入筐次数。左列为标准组，右列为搬运脉冲组。

| 水果 | Baseline 标准 / 脉冲 | Original 标准 / 脉冲 | Repaired 标准 / 脉冲 | Ours-V1 标准 / 脉冲 |
| --- | --- | --- | --- | --- |
| 苹果 | 10/10 / 0/3 | 10/10 / 0/3 | 10/10 / 3/3 | 10/10 / 3/3 |
| 橙子 | 10/10 / 3/3 | 10/10 / 0/3 | 10/10 / 3/3 | 10/10 / 3/3 |
| 番茄 | 10/10 / 3/3 | 0/10 / 0/3 | 10/10 / 3/3 | 10/10 / 3/3 |
| 芒果 scan004 | 9/10 / 3/3 | 9/10 / 3/3 | 9/10 / 3/3 | 9/10 / 3/3 |

标准组的全程单指峰值与 HOLD/TRANSPORT 总力均值。峰值列包含失败试次，承载均值只对进入对应阶段的试次有定义。

| 水果 | Baseline 峰值 N | Original 峰值 N | Repaired 峰值 N | Ours-V1 峰值 N | Repaired → Ours-V1 承载合力 N |
| --- | ---: | ---: | ---: | ---: | ---: |
| 苹果 | 2.194 | 2.822 | 1.913 | 1.947 | 3.766 → 3.734 |
| 橙子 | 2.012 | 2.532 | 1.866 | 1.900 | 3.765 → 3.740 |
| 番茄 | 1.852 | 2.564 | 1.714 | 1.753 | 3.759 → 3.760 |
| 芒果 scan004 | 1.481 | 1.625 | 1.624 | 1.644 | 4.293 → 4.242 |

- 扫描芒果标准组逐指全程峰值均值按 Repaired → Ours-V1 为 thumb 1.624→1.644、index 0.754→0.757、middle 0.800→0.806、ring 0.653→0.651、pinky 0.811→0.813 N。代表种子的首触顺序为pinky（7.422 s）、ring（9.036 s）、index（9.332 s）、middle（9.598 s）、thumb（9.912 s），记录阈值为 0.10 N。该次 Ours-V1 抓取记录的目标跟踪 MAE 为 0.048 N。
- 脉冲组共有 45/48 次实际接收扰动。Repaired → Ours-V1 的脉冲窗口腕相对位移增量峰值均值，按苹果、橙子、番茄和芒果顺序为 0.191→0.179、0.197→0.187、0.199→0.198、0.181→0.196 mm。两者均通过全部 12 次脉冲试验。原始闭环的苹果和橙子各有 3 次在脉冲后终止于恢复碰撞，番茄在进入搬运前已失败。固定策略苹果有 3 次在脉冲期间触发穿透保护。提前终止导致 6 次的实际脉冲缩短至 174–178 ms。
- 芒果标准种子 112617 在四策略均因预成形时掌部果体间隙保护而停止。该配对保留在成功率和峰值统计中。标准种子 112610 的搬运段，Ours-V1 五指平均目标依次为 1.433、0.725、0.672、0.631、0.769 N，修复版为 1.500、0.720、0.680、0.640、0.780 N。食指接收部分重新分配的力。
- Ours-V1 共记录 18809 次求解和 0 次非可行更新。各试次求解时间中位数的中位数为 117 µs，试次 P95 的中位数为 155 µs。这是并行批次的本机运行时间测量。
- 全批次只有 39/208 次产生置信度 ≥0.50 的窗口，共 169 个逐指采样。当前自然接触的激励不足以辨识可用于控制的果体刚度，估计字段保留供离线分析。
- 完整通过率和总力数据支持 Ours-V1 已能在两种工作台上闭环运行。与 Repaired 相比，本批次只显示小幅度承载合力变化，单指全程峰值整体未降。当前数据不足以确认稳定性优势或实际损伤降低。

结果位于 `outputs/sharpa/core_algorithm_2026-11-30_formal` 及 `outputs/sharpa/core_algorithm_2026-11-30_standard_extension`。合并统计见前者的 `report/aggregate.csv`，报告生成 11 组 PNG/SVG。代表种子 112610 的两段回放位于 `videos/mango_ours_v1_seed_112610.mp4` 和 `videos/tomato_ours_v1_seed_112610.mp4`，旁有源帧记录。精确复跑的历史 D 回放保存在 `core_algorithm_2026-11-30_history/mango/scan004_nominal/D/continuous_sorting.mp4`。

使用重新生成的参考工作台额外复跑了 112609 的 Ours-V1 扫描芒果。其归一化物理场景、初始观测哈希和成功结果与同种子的旧工作台冒烟一致。

## 复现

已有环境中使用 Python 3.11 和 MuJoCo 3.3.7。本地运行使用 NumPy 2.2.6、SciPy 1.17.0、OpenCV 4.12.0.88 及 OSMesa。建议首先按 [组合模型复现说明](REPRODUCIBILITY.md) 初始化固定版本 Menagerie 并生成 `outputs/sharpa/panda_sharpa.xml`。现有 Conda 环境通过 `PYTHONPATH` 使用工作区的原芒果依赖目录。独立环境可以用 `python -m pip install -e '.[mango]'` 安装脚本依赖。

```bash
conda activate fruit_mujoco
export PYTHONPATH=src:/home/lyc/.cache/fruit_sorting/mango_real_scans
export MUJOCO_GL=osmesa LP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MPLBACKEND=Agg
export LD_LIBRARY_PATH="$CONDA_PREFIX/lib/osmesa${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"

runner=scripts/sharpa/fruit_grasp/multifinger_benchmark.py
report=scripts/sharpa/fruit_grasp/report_multifinger_benchmark.py
out=outputs/sharpa/multifinger_repro
python -B "$runner" --output "$out" --conditions standard carry_pulse --seed 112610 --trials 3 --jobs 8
python -B "$report" "$out" --videos --ffmpeg /home/lyc/anaconda3/envs/dff/bin/ffmpeg
python -B -m unittest discover -s tests -p 'test_multifinger_core.py'
```

复现标准组扩展时追加 7 个种子，并在独立目录合并统计。

```bash
extension=outputs/sharpa/multifinger_repro_extension
python -B "$runner" --output "$extension" --conditions standard --seed 112613 --trials 7 --jobs 8
python -B "$report" "$out" --additional-run "$extension" --output "$out/report_extended"
```

原扫描资产在工作区的 `assets/fruits/mango/real_scans/mango_scan_004`。在使用同一资产的独立工作区，需恢复 `metadata.json` 与 `mujoco/{visual.obj,collision.obj,base_color.png}`。默认工作台引用 `configs/fruits/mango/day6_continuous.json` 的历史生成场景。历史生成场景不可用时，可以生成单独的参考工作台并用 `--mango-reference-scene` 传入。

```bash
reference=outputs/sharpa/multifinger_reference_repro
python -B scripts/sharpa/mango/prepare_multifinger_reference.py --output "$reference"
python -B "$runner" --output outputs/sharpa/multifinger_scan_repro \
  --mango-reference-scene "$reference/grasp.xml" --conditions standard --fruits mango --trials 1
```

## 局限和下一步

目前只有一个扫描芒果进入四策略正式配对，圆果视觉输入默认来自复位时的一次仿真观测，统一任务仍是两个历史工位上的共享策略接口。初始姿态、摩擦和柔顺性分条件的正式对照、三个算法消融，以及实体多轴触觉、触点运动与损伤实验仍待完成。优先增加负载转移后的对向合力与腕部力矩约束，以配对脉冲重做有载可行域，再在 `scan002` 和 `scan003` 上验证几何失配与局部滑移时的重抓策略。
