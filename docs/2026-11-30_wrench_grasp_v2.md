# 2026-11-30 多指协同抓取 V2

## V1 峰值根因

上一轮两份索引覆盖 208 次试验。逐物理步复算其中 Repaired 与 Ours-V1 的 104 条相关轨迹，按工况、水果和种子对齐 52 组。51 个共同成功配对的 V1 峰值均上升，配对增量均值为 0.0318 N，范围为 0.0056–0.0896 N。102 条成功轨迹的全程峰值都发生在 PLACE 阶段，来自已经与台面共同承重的拇指。唯一共同失败发生在芒果 seed 112617 的预成形阶段，早于分配器接管。[原始数据诊断](2026-11-30_v1_peak_force_diagnosis.md)

圆果峰值在首次检测到 0.1 N 台面反力后 6–12 ms 出现。苹果、橙子的大部分配对增量来自实测力高于目标的差额，番茄标准组的目标变化贡献较大。扫描芒果在台面接触后原先冻结手部位置，最后记录的拇指参考仍为 1.65 N，冻结后 36–88 ms 出现峰值。此时台面和手指形成新的载荷通路，腕部继续调节承重高度，指尖力随接触几何变化。现有配对能定位时序并分解目标和跟踪差额，尚不足以独立识别估计延迟、关节瞬态和局部几何的因果贡献。

## 旋量模型与 V2 控制

抓取矩阵在世界坐标表达。对法向朝向果体的触点 $p_j$，局部基底 $B_j$ 包含法向及两个正交切向。其抓取矩阵块为

$$
G_j = \begin{bmatrix} B_j \\ [p_j-c]_\times B_j \end{bmatrix}.
$$

力以 N 表示，关于参考点 $c$ 的力矩以 N·m 表示。$c$ 从初始视觉几何中心取得，离台时锚定到腕坐标系。圆果默认由复位观测提供中心，扫描芒果直接用 RGB‑D 测量。实测旋量由多点虚拟触觉力及局部扭矩合成。同指多个触点的法向力相加。抗旋转指标是零合力线性子空间内的最小力矩奇异值，摩擦可行性另由优化约束筛选。

每个触点以八条非负射线表示内接摩擦锥。设 $\lambda$ 为射线载荷，$R\lambda$ 为局部三轴力，$M\lambda$ 为五指法向目标，辅助变量 $p$ 满足 $M_i\lambda\leq p$。线性规划同时惩罚归一化力误差、力矩误差、$p$、总法向力及相邻两拍目标差。用静态桌面承重 $\hat W$ 归一化力，用 $\hat W\ell$ 归一化力矩，$\ell=0.04$ m。空中目标为竖直支撑 $\hat W$ 和零力矩，试抬诊断及放置从期望竖向力扣除当前桌面支持。未知的外部扰动采用零均值准静态先验，摩擦利用率和滑移风险调节摩擦裕度及加力余量。质量、实际摩擦系数及脉冲参数仅属于仿真环境。独立评价使用果体真实轨迹，V2 分配器使用模拟的力、接触几何、桌面承重和视觉参考。[HiGHS 接口](https://docs.scipy.org/doc/scipy-1.17.0/reference/generated/scipy.optimize.linprog.html)

逐指约束包括有效接触、置信度、力上下限、双向目标变化率及关节协同闭合余量。局部力上界锚定于已建立的实测稳定载荷，小幅加力余量可随风险上升。开发批次中，无经验力余量的 V2 曾为压低旋量残差把拇指或小指推向上限，保留该批结果。放置时平滑减小预载，随后随桌面接管继续卸载。低层使用 500 Hz 原始力做局部退让，芒果桌面承重交接时持续闭环，保留既有硬停及台面确认。八面摩擦锥描述预测可实现力。实际指令是五个法向参考映射到位置协同，切向力由接触产生。

优化周期 50 ms，触觉聚合周期 10 ms。仅当归一化的力和力矩残差范数各不超过 0.10 时标记 balanced。其余求得的解为 relaxed，无对向接触或求解失败时为 fallback。持续严重松弛或回退交由现有安全逻辑处理。日志分别记录实测旋量、求解时刻的模型参考点及目标、预测残差和求解耗时。

## 扫描芒果候选与安全回退

三种扫描网格与碰撞资产已核对。新候选评价结合对向闭合方向、对向跨度、预测旋量及联合闭合的掌部间隙。候选不合格时，可以在安全待机下最多追加一批 scratch 候选。所有真实接触、碰撞及承重保护继续生效。

历史 scan004 seed 112617 的姿态规划中，wave_palm026_collision 的距离查询从约 11.65 mm 变为精确零，返回的见证点远离现场。V2 仅在独立凸支撑平面分离下界足以满足原间隙限制时才接受该异常查询的替代结果。保持原姿态和 V1 力控制的 A/B 重放在停机前 3,201 帧关节状态完全一致，启用校验后纠正三次查询并完成入筐，最小获证间隙 8.665 mm。

scan002 开发试验用一次有限候选重选排除原先的中指提前接触，随后在探测中触发实际指间碰撞保护。scan003 开发试验通过预成形、探测和包络，在初始承重约 4.14 N 的情况下于离台阶段退出。该阶段需要更强的对向抓取几何，目前没有经过验证的物理撤退和二次实抓路径。记录中的重规划次数只表示安全待机下的候选重选。

## 冻结协议与评价

正式使用未参与开发的 170210、170211。四种水果运行标准组，苹果、番茄、芒果运行 0.25/0.35/0.50 N 负 Y 脉冲、0.45 N 正 X 脉冲，以及 0.85/0.70 倍滑动摩擦。保留开发组见到的强脉冲与低摩擦失败条件。软接触和不对称指尖摩擦另列为开发试验。三种扫描使用一致的评测入口，scan002 使用存量薄果夹具，scan003 使用存量宽度诊断夹具，scan004 增加 4° 偏航。果体尺寸差异来自资产，仿真接触参数变化不代表真实水果材料硬度。[MuJoCo 接触参数组合规则](https://mujoco.readthedocs.io/en/stable/modeling.html#contact-parameters)

对照共享物理场景、初始 XY、视觉输入及注入时序。报告同时保留全部试次与共同成功配对，以及逐阶段峰值、失败模式和小样本精确符号检验。脉冲恢复定义为回到脉冲前腕相对位置 0.25 mm 范围内并持续 80 ms，以脉冲结束后 0.7 s 为上限。提前停机或超窗按删失记。完整放置率与低载荷失败分开解读。

### 正式实测

共 150 次仿真，50 组三策略配对的初始场景及观测全部匹配。另运行 13 次只改变一个模块的消融。下表统计完整放置或入筐。标准组各策略在苹果、橙子、番茄上都为 2/2，三策略差异来自标称 scan004。

| 工况 | Repaired | Ours-V1 | Ours-V2 |
| --- | ---: | ---: | ---: |
| 标准抓取 | 7/8 | 7/8 | 8/8 |
| 0.25 N，−Y | 5/6 | 5/6 | 6/6 |
| 0.35 N，−Y | 5/6 | 5/6 | 6/6 |
| 0.50 N，−Y | 5/6 | 3/6 | 3/6 |
| 0.45 N，+X | 5/6 | 5/6 | 6/6 |
| 0.85 倍滑动摩擦 | 4/6 | 4/6 | 4/6 |
| 0.70 倍滑动摩擦 | 0/6 | 0/6 | 0/6 |
| scan002 | 0/2 | 0/2 | 0/2 |
| scan003 | 0/2 | 0/2 | 0/2 |
| scan004 偏航 +4° | 2/2 | 2/2 | 2/2 |
| 合计 | 33/50 | 31/50 | 35/50 |

- 对 V1 的 29 个共同成功配对中，V2 逐对峰值均下降，平均下降 0.139 N，中位数下降 0.125 N，单次降幅 0.050–0.287 N。搬运合力均值下降 0.081 N，超 1.5 N 局部力积分下降 0.318 N·s，最大腕相对位移平均下降 0.065 mm。对 Repaired 的 31 个共同成功配对，平均峰值降幅为 0.111 N。相同种子跨工况复用，这些汇总用于描述实测，统计表按工况给出样本量及精确符号检验。
- 0.50 N 负 Y 脉冲中，V2 番茄从 V1 的 0/2 提升到 2/2，苹果从 2/2 降到 0/2。170210 的苹果在脉冲起点总法向力由 3.752 N 降至 3.591 N，脉冲窗内有效指由 V1 的至少 4 指变为 V2 的最低 1 指。V2 在该工况的加力余量不足以避免快速失载。正式摩擦下降组的完成率持平。
- scan004 默认姿态和 +4° 偏航下，V2 均为 2/2。禁用 V2 几何后标称组回到 1/2，失败仍发生在预成形。scan002 在两次 V2 试验中各一次候选重规划，均在探测时触发指间自接触。scan003 一次在预成形触发间隙保护，一次在离台承重阶段退出。
- 单种子标准消融中，去掉峰值罚项后，四水果全程峰值分别上升约 0.131、0.057、0.107、0.196 N。去掉旋量残差后，模型平均力残差增至 1.17–2.00 N，两种设置都完成标准任务。该消融隔离了峰值罚项及旋量目标的作用，尚不能归因全部挑战工况下的稳定性差异。
- 正式 V2 共尝试 6,150 次分配，其中有同时间记录的 6,143 次，包括 3,974 次 balanced、2,168 次 relaxed、1 次 fallback。各试次求解中位数的中位数为 3.71 ms，试次 P95 的中位数为 4.69 ms，均为本次并行环境的测量。实际力和力矩残差另存，模型平衡属于支持能力估计。

正式数据、图表和两组配对回放位于 outputs/sharpa/wrench_v2_results。batch_indexes 直接提供逐次结果、配对审计及配置快照。wrench_v2_trials.tar.zst 保存正式和消融全部原始轨迹，解包到 outputs/sharpa 后可按索引中的 trace_folder 查阅。开发批次另存。主动探测夹具保存于 wrench_v2_probe_fixture。

下一步优先提高强横向脉冲下的短时支撑余量。在保持平稳搬运低峰值的基础上，用 100 Hz 局部滑移趋势更新负载约束，并为 scan002、scan003 评估经过轨迹约束的安全撤退和再抓取。

## 刚度观测性

原估计器逐样本重放和历史置信度一致。两种方法各约 7,993 个窗口达到最少样本数，只有 9 个达到 35 µm 法向行程，8 个同时达到力变化门槛，最终均未通过拟合。独立 MuJoCo 双滑块夹具对照保载和 0.14 mm 指令微探测，设实测行程上限 0.16 mm、法向力上限 0.8 N。峰值实测力不超过 0.344 N，实测行程不超过 0.127 mm。三个求解器参数下，保载均为 0 个可靠采样，主动探测分别为 0、7、9 个。使用原置信度门槛，估计器接收力、接触点和相对编码器速度。该结果只证明部分仿真接触条件下主动探测可以改善观测性，尚未接入抓取流程。[夹具试验入口](../scripts/sharpa/fruit_grasp/probe_contact_observability.py)

## 复现

使用上一轮的 Menagerie、Panda–Sharpa 组合场景和扫描资产。现有 Conda 环境使用本地依赖路径，独立环境安装本仓库声明的依赖与 mango 扩展。以下命令从仓库根运行，要求各结果路径尚未存在。

~~~bash
conda activate fruit_mujoco
export PYTHONPATH=src:/home/lyc/.cache/fruit_sorting/mango_real_scans
export MUJOCO_GL=osmesa LP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MPLBACKEND=Agg
export LD_LIBRARY_PATH="$CONDA_PREFIX/lib/osmesa"
runner=scripts/sharpa/fruit_grasp/multifinger_benchmark.py
suite=configs/experiments/wrench_v2.json
python -B "$runner" --output outputs/sharpa/wrench_v2_formal_standard --suite "$suite" \
  --conditions standard --seed 170210 --trials 2
python -B "$runner" --output outputs/sharpa/wrench_v2_formal_challenge --suite "$suite" \
  --conditions pulse_025 pulse_035 pulse_050 pulse_45x friction_085 friction_070 \
  --fruits apple tomato mango --seed 170210 --trials 2
python -B "$runner" --output outputs/sharpa/wrench_v2_formal_geometry --suite "$suite" \
  --conditions mango_002 mango_003 mango_004_pose --fruits mango --seed 170210 --trials 2
python -B "$runner" --output outputs/sharpa/wrench_v2_ablations_force --suite "$suite" \
  --conditions standard --strategies v2_no_wrench v2_no_peak --seed 170210 --trials 1
python -B "$runner" --output outputs/sharpa/wrench_v2_ablations_geometry --suite "$suite" \
  --conditions mango_002 mango_003 mango_004_pose --fruits mango --strategies v2_no_geometry --seed 170210 --trials 1
python -B "$runner" --output outputs/sharpa/wrench_v2_ablations_nominal_geometry --suite "$suite" \
  --conditions standard --fruits mango --strategies v2_no_geometry --seed 170210 --trials 2
~~~
