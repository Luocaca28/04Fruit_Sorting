# 第一阶段低风险清理执行报告

执行日期为 2026-11-19，项目根为 `$PROJECT_ROOT`。按批准范围完成，唯一删除对象是审计报告第 6 节中的 10 个 Python 缓存文件。其他清理与核心源码迁移需另行审批。

## 删除前校验与实际删除文件

逐项核对绝对路径和普通文件类型，按文件名对应的 CPython 3.11 或 3.13 检查 magic 和可解析的字节码结构，核对 SHA256 与审计值。对应源码逐项确认存在并通过 AST 解析，删除前再次校验文件身份和源码哈希。未发现哈希不匹配、缺失项或跳过项。

| 实际删除完整路径 | 字节数 | 删除前 SHA256 | 存在且通过核验的源码 |
| --- | ---: | --- | --- |
| `$PROJECT_ROOT/scripts/sharpa/__pycache__/build_panda_sharpa.cpython-311.pyc` | 8,157 | `5c073910b1f2e706ce50d12835ab6862c000075d37234f79c9a3f10de20c4fb6` | `scripts/sharpa/build_panda_sharpa.py` |
| `$PROJECT_ROOT/scripts/sharpa/__pycache__/motion_test.cpython-311.pyc` | 34,007 | `508ae4128122e606eab03437ab301b065c88eff65adfa2116bbaffd5bebf95ca` | `scripts/sharpa/motion_test.py` |
| `$PROJECT_ROOT/scripts/sharpa/__pycache__/render_utils.cpython-311.pyc` | 3,770 | `2f827af5eba5f87bae1713fa16b47ce8b7ed14ae27e3ee6084d302db01bbe346` | `scripts/sharpa/render_utils.py` |
| `$PROJECT_ROOT/scripts/sharpa/fruit_grasp/__pycache__/grasp_roll_v2.cpython-311.pyc` | 82,886 | `a28536ac032780487b5407441a4b8b52321443aff0736c1201289b010e705091` | `scripts/sharpa/fruit_grasp/grasp_roll_v2.py` |
| `$PROJECT_ROOT/scripts/sharpa/fruit_grasp/__pycache__/run_grasp.cpython-311.pyc` | 51,575 | `34feca0604a4b33847ba335f3feabf7326df2669b75035d3a27d4137e56eab3b` | `scripts/sharpa/fruit_grasp/run_grasp.py` |
| `$PROJECT_ROOT/scripts/sharpa/tactile_test/__pycache__/run_tactile.cpython-311.pyc` | 48,053 | `c945dec709f768443158c36f2064438ac66536da3c8c32deb705e0f558e76551` | `scripts/sharpa/tactile_test/run_tactile.py` |
| `$PROJECT_ROOT/scripts/sharpa/tactile_test/__pycache__/scene.cpython-311.pyc` | 14,831 | `b47ed1b68d47362dee7caa22cbb817f82b6fc5a5d706f50fea3f44776df42832` | `scripts/sharpa/tactile_test/scene.py` |
| `$PROJECT_ROOT/src/fruit_sorting/__pycache__/__init__.cpython-313.pyc` | 168 | `57208b081aead5d78b08e3b36f1c9d0b5ff39d7ec832e2d8c6d0177d94c4e996` | `src/fruit_sorting/__init__.py` |
| `$PROJECT_ROOT/src/fruit_sorting/evaluation/__pycache__/__init__.cpython-313.pyc` | 179 | `0e449443af2f9627a5bd5d10b156b29a04bdc48064ea3f27c84b6762e28f4ba1` | `src/fruit_sorting/evaluation/__init__.py` |
| `$PROJECT_ROOT/src/fruit_sorting/simulation/__pycache__/__init__.cpython-313.pyc` | 179 | `56547a68eeb03b565bccc12a150c6a761fd04459660720fcb17215469b930a1d` | `src/fruit_sorting/simulation/__init__.py` |

删除文件的逻辑大小合计 **243,805 字节（238.09 KiB）**。删除前分配块合计 **266,240 字节（260.00 KiB）**，作为文件系统空间释放估算。SMB 挂载中的实际可用空间还受服务器快照及并发 I/O 影响。

## 保留的试跑数据

`outputs/sharpa/fruit_grasp_v2/pilot_clearance/` 和 `outputs/sharpa/fruit_grasp_v2/pilot_seat/` 各自完整保留以下四份 CSV。

- `grasp_contact_force.csv`
- `grasp_contact_pairs.csv`
- `grasp_events.csv`
- `grasp_trajectory.csv`

两个目录的模型 XML、已有报告及回放路径均保持原位。其余 `pilot_*` 目录完整保留。读取测试从实际原路径打开了 `pilot_clearance` 的 7,741 个采样点和 `pilot_seat` 的 7,843 个采样点。

## 清理后验收

| 核验项 | 实测结果 |
| --- | --- |
| 运行环境与正式组合 XML | `fruit_mujoco` 中 Python 3.11.18、MuJoCo 3.3.7 加载 `outputs/sharpa/panda_sharpa.xml` 成功。由关节名称核对 Panda 7 轴、Sharpa Wave 22 轴、29 个执行器。 |
| 现有集成测试 | `python -B scripts/sharpa/test_panda_sharpa.py` 通过 3/3 项，耗时 10.501 秒。覆盖官方关节与执行器范围、指尖碰撞体、稳定 home 与安装间隙、逐执行器独立运动。稳定 home 的 850 步接触数为零。 |
| V1/V2 与触觉模块 | 从预期源码路径导入了 `render_utils`、`build_panda_sharpa`、`motion_test`、`scene`、`run_tactile`、`run_grasp` 和 `grasp_roll_v2`，确认 V2 的 `Grasp` 继承 V1 的 `Trial`。 |
| 现有 V2 回放数据 | 只读构造 `Replay` 并定位首个物理样本。正式 V2 读取 7,741 个样本，两个历史试跑也可在各自原路径读取。 |
| 正式产物与历史数据 | 对 `outputs/` 中 120 个 XML、CSV、MP4 文件（28 个 XML、88 个 CSV、4 个 MP4）逐项对比清理前后和审计的 SHA256，全部一致，包含正式抓取、两份 V2 视频和这 8 份试跑 CSV。 |
| 整个项目工作树 | 工作树基线有 485 个文件，排除 Menagerie 内部 Git 元数据。删除后、写本次两份报告前，原有目录集合一致，475 个保留文件内容一致；只少了获批的 10 个缓存。 |
| Menagerie | 清理前后状态均为 `## main...origin/main` 且工作树干净，HEAD 均为 `370c43965323c0944b433b202aac5058b5f907a9`。稀疏目录仍是 `franka_emika_panda` 与 `sharpa_wave`，暂存索引记录指纹一致，工作树内的 218 个文件均保留。 |

物理步骤限于集成测试的内存仿真。回放只读取轨迹、事件和场景，没有编码。没有运行会覆盖原有结果的模型构建、触觉标定或 V1/V2 实验入口。

## 未解决的路径与依赖风险

- V2 通过 `run_grasp` 复用 V1 的 `Trial`、场景构建和数据输出辅助，V1 也依赖触觉标定和运动模块。移动任何一环需要更新传递依赖、处理当前 `sys.path` 拼接，并保留正式入口。
- V1、V2 按脚本所在目录读取 `grasp_plan.json`。正式 XML 依赖当前目录层级的 Menagerie 网格，部分报告保存绝对路径。迁移计划与产物应按新旧路径各自做加载验证。
- 合模与多条实验入口默认写入现有结果目录。V2 的 `--verify-only` 也会写验证报告。动态回归应指向隔离结果和视频目录，或在完整的隔离项目副本中运行。历史数据仍需保持原路径。
- `pyproject.toml` 当前只直接声明 MuJoCo。NumPy、Pillow、Matplotlib 的直接依赖和 OSMesa、FFmpeg/ffprobe、系统字体等运行条件仍需在后续复现资料里明确。V2 的 FFmpeg 回退路径是当前机器专用路径。项目根尚无提交记录。

## 后续 Git 初始化

方案单独记录在 [项目 Git 初始化方案](git_setup_plan.md)。建议在批准后仅初始化项目根，忽略独立的 Menagerie 克隆并记录其固定提交。按明确文件清单暂存源码、配置、测试、说明及复现实验，检查暂存列表后才建立本地基线。实验成果单独备份，并使用校验清单与源码版本关联。本次只写方案。

## 后续源码模块化

当前 `src/fruit_sorting/` 主要是包骨架。建议逐项提取可复用实现，每次保有可运行的 V1/V2 旧命令，并在验证动态行为之前保留现有正式实验成果。

| 建议顺序 | 提取内容与目标包 | 兼容与验证 |
| --- | --- | --- |
| 1 · 固化现有行为与入口 | 先登记 V1/V2 的实测轨迹、配置、模型摘要、输出格式与入口，保留 29 执行器集成测试；未来的验收用例放 `tests/`。 | 用 `python -B` 和隔离输出分开验证。继续核对触觉标定、状态切换、各版本回放与主要产物。 |
| 2 · IK 与轨迹 | 将 V2 的 `WristIK`、minimum-jerk 轨迹和通用插值逐步提取到 `src/fruit_sorting/planning/`。 | 原模块保留同名兼容导入，比较参考轨迹的端点、时间和关节限位。 |
| 3 · 触觉处理 | 将指尖命名映射、五指接触力查询、滤波、接触阈值和保护判据放入 `src/fruit_sorting/tactile/`。 | `scene` 与 `run_tactile` 继续提供已有引用，核对逐接触对和五指读数。触觉数值相同时再切换 V1/V2。 |
| 4 · 场景、仿真与渲染 | 官方模型加载、合模、场景资产路径和触觉场景构建分阶段进入 `src/fruit_sorting/simulation/`。渲染、视角和回放辅助同包独立模块，运行配置显式传入。 | 现有 `build_panda_sharpa.py`、`tactile_test/scene.py`、`render_utils.py` 保留入口或兼容导入。验证网格路径、关节与碰撞体，并检查相同物理样本生成的两路视角。 |
| 5 · 控制器与版本工况 | 将公共的运动控制、V1 反馈与 V2 状态机逐步纳入 `src/fruit_sorting/control/`；版本参数归 `configs/`，比较方案归 `experiments/`。按需要分离通用 `Trial` 功能与具体实验策略。 | 继续支持旧 `run_grasp.py` 和 `grasp_roll_v2.py` 入口及调用方使用的导入名。迁移 `grasp_plan.json` 时同步两个入口及兼容路径，比较轨迹、事件、触觉数据和 V1 基线。 |

`scripts/` 负责启动实验，`assets/` 保留自定义模型，官方模型留在 `mujoco_menagerie/`，技术文档写入 `docs/`，运行数据写入 `outputs/`。V3 新工作以这个结构开始，并用源码版本、参数和输出清单关联每次运行。本次没有实际迁移算法或配置。
