# 柔性感知的水果分拣系统 · 项目清理审计

审计日期为 2026-11-19，范围为 `$PROJECT_ROOT`。本次只扫描并生成本报告。现有源码、模型、运行产物、Git 工作区和 Conda 环境均保持原位。以下类别和路径属于审批建议。

## 1. 扫描结论

- 新增本报告前，工作区有 **484 个文件、101 个目录**（含项目根目录，排除 Menagerie 的 `.git` 内部）。文件逻辑大小为 **610,386,696 字节**，其中 `outputs/` 有 **230 个文件、557,088,802 字节（531.3 MiB）**。Menagerie 的 `.git` 内部另有 112 个文件、21,320,198 字节。附录列出实际工作树，包括空目录。未发现项目内符号链接。
- 对 **26 个 Python 文件**做 AST 解析，结合入口、导入、`sys.path`、文件读写、动态 MJCF 装配及子进程调用复核。扫描 **41 个 XML** 的 **3,545 个文件引用**，按各文件的基准路径、`meshdir`、`texturedir` 和 `include` 解析，全部能在本地找到目标。正式组合 XML 和正式 V2 场景 XML 各有 **113** 个网格引用。这是静态路径检查。
- 读取 **14 个 JSON**，检查其中 **18 处**项目内绝对路径，并解析本项目 Markdown 中 **7 处**本地链接，均存在。对纯文本中的脚本命令、视频绝对路径和试跑目录名另作搜索。工作树中的 YAML/TOML 为环境、打包和上游配置，`configs/` 实际为空。未发现自定义 Python、Shell 或 Notebook 位于 `outputs/`。
- 项目根无 Git 工作树，跨挂载点向父级查找也未找到。项目自有文件因此没有可核验的 tracked/untracked 状态、提交版本或 Git 恢复点；报告按来源和实际依赖分类。根 `.gitignore` 已排除 Python 缓存、构建物、`outputs/` 和部分数据，但本工作区没有顶层 Git 执行这些规则。
- `mujoco_menagerie/` 是独立 Git 仓库，`main` 对应本地记录的 `origin/main`，HEAD 是 `370c43965323c0944b433b202aac5058b5f907a9`。状态无修改、未跟踪或忽略的工作树文件；稀疏目录为 `franka_emika_panda` 与 `sharpa_wave`，启用了 promisor。索引有 218 个工作树中存在的条目和 3,095 个带 skip-worktree 标记的条目。未检出范围属于上游仓库维护内容。
- 只读检查了 Ubuntu 20.04.6 和 `fruit_mujoco` 中的 Python 3.11.18、MuJoCo 3.3.7、NumPy 2.4.6、Matplotlib 3.11.2、Pillow 13.0.0，以及环境内 `lib/osmesa/libOSMesa.so*`。该环境的安装元数据中未找到 `pytest` 或 `fruit-sorting`，当前合模测试用标准库 `unittest`。系统当前 PATH 未找到 FFmpeg/ffprobe，项目旧命令及 V2 回退路径使用现有 `$CONDA_BASE/envs/dff/bin/` 二进制，已核实文件存在。

现有实验状态来自已保存的报告或日志。本次审计未运行会重写结果的入口，也未重新执行物理仿真、编码或测试。

## 2. 正式成果与历史版本

| 标记 | 实际入口及模型 | 必须保留的证据 |
| --- | --- | --- |
| A · 正式组合模型 | `scripts/sharpa/build_panda_sharpa.py` 以 `mujoco_menagerie/franka_emika_panda/panda_nohand.xml`、`mujoco_menagerie/sharpa_wave/left_hand.xml` 和网格，通过 `MjSpec` 将左手挂接到 `attachment_site`。生成 `outputs/sharpa/panda_sharpa.xml`，使用 `wave_` 前缀、8 mm 腕偏移与安装板。 | 7 个 Panda 轴、22 个 Sharpa 轴、29 个执行器。保留合模 XML、官方资源、整机/掌心/侧面三张安装图及测试入口。 |
| B · 29 执行器运动控制 | `scripts/sharpa/motion_test.py` 加载合模 XML；同时提供下游使用的 `pose`、`PINCH_THUMB`、`SINGLE` 和 `local_mount`。 | `outputs/sharpa/motion_test/` 中的 `motion_report.json` 记录十项动作通过，保留关节执行器范围、`motion_trace.npz`、快照、`open_close.mp4` 与标定记录。 |
| C · 五指触觉标定 | `scripts/sharpa/tactile_test/{scene,run_tactile}.py` 以合模及实际指尖碰撞体生成带 touch 的派生场景。 | `outputs/sharpa/tactile_test/` 中三组场景、逐步/逐接触点 CSV、图和 `tactile_report.json`，包括 `index_fixed`、`five_fixed` 和 `index_dynamic`；历史报告记录通过。 |
| D · 水果抓取算法 V1 | `scripts/sharpa/fruit_grasp/run_grasp.py` 和 `grasp_plan.json`。自由球场景、0.35 N 停止基线、自适应和缓慢增载。V2 直接导入 V1 的 `Trial`、`build` 等对象。 | `outputs/sharpa/fruit_grasp/` 六组工况、对比报告及曲线，包含未抬起的停止基线和低摩擦失败对照；`adaptive/grasp.mp4` 是 V1 历史视频。 |
| E · 水果抓取 V2 | `scripts/sharpa/fruit_grasp/grasp_roll_v2.py`，仍读取同一份 `grasp_plan.json`。11 状态事件驱动控制、DLS 腕部 IK、接触确认和双相机回放。 | `outputs/sharpa/fruit_grasp_v2/` 根部正式场景、轨迹、触觉、接触对、状态事件、帧索引和验证记录；`outputs/videos/grasp_roll_v2_{full_arm,dual_view}.mp4`。现有报告记录 7,740 步、抬升 48.44 mm、搬运 89.90 mm。 |
| F · 计划开发的抓取 V3 | 拟开发触觉优先与力平衡控制。工作区未发现对应 V3 源码、配置、实验方案或输出。 | 以后以五指触觉标定、V1 0.35 N 停止基线和 V2 物理轨迹作比较。0.35 N 是既有对照触发值。 |

表中标记对应用户要求识别的 A–F 成果，以下第 5 节的 A–D 是处置类别。

### 自制几何五指历史版本

本次递归扫描及 Menagerie 索引搜索均未找到 `day01_panda.py`、`day01_render.py`、`build_panda_five_finger.py`、`render_panda_five_finger.py`、`build_panda_five_finger_v2.py`、`render_panda_five_finger_v2.py`、`panda_fivefinger.xml`、`scene_fivefinger.xml`、同系列 `*_fivefinger_v2.xml` 或 `panda_sharpa_integrate.py`。未见其它自制五指 V1/V2 模型或早期 Sharpa 集成脚本。保留的 `assets/hands/custom_5finger/`、`assets/robots/panda_5finger/` 只是空目录。现存 `test_panda_sharpa.py` 是正式组合测试，包含官方范围/碰撞体对比、腕间隙和稳定 home、逐执行器独立运动三项验证。Panda 上游自带的 `panda.xml`、`scene.xml` 等属于官方模型。

自制几何手 V1/V2 的归档项当前为空。水果抓取算法 V1 具备正式调用方和对照实验，属于必须保留项。

### 结果文件的作用

- 组合模型目录的三张 `panda_sharpa_mounted_*.png` 记录安装视图。运动实验的编号 PNG 对应动作，`joint_actuator_ranges.csv` 记录运动范围，`motion_trace.npz` 保存状态轨迹，`motion_report.json` 和 `open_close.mp4` 分别是运行摘要与显示结果。
- 触觉标定目录按三种试验命名。XML 保存探球和传感器场景，`*_samples.csv` 保存逐步触觉测量，`*_contacts.csv` 保存逐接触点测量。曲线和截图提供交叉核验，日志和 `tactile_report.json` 保留执行与单项验收结果。
- V1 每组工况的 `grasp.xml`、`samples.csv`、`contacts.csv`、`report.json` 分别描述仿真场景、状态与触觉、配对接触、指标。快照按阶段命名，`failure.png` 是失败帧，`grasp_curves.png` 是力和球运动曲线。根部汇总、运行日志和单独工况报告均保留。
- V2 的 `grasp_events.csv` 是状态切换，`grasp_trajectory.csv` 是逐步位姿与执行器数据，`grasp_contact_force.csv` 是五指力与台面承重，`grasp_contact_pairs.csv` 是具体接触几何体和配对力。`grasp_video_frames.csv` 对应视频帧时刻、采样时刻和取景范围，`grasp_render.log` 与 `grasp_validation.md` 保存编码与验收证据。`pilot_*` 保存阶段试跑，各目录产物取决于中止时刻。

## 3. 逐脚本审计

下表除特别注明外，文件均在 `scripts/sharpa/`。所有入口均通过 `if __name__ == "__main__"` 调用。

| 文件 | 实际职责、导入和调用方 | 配置、模型和输出 |
| --- | --- | --- |
| `build_panda_sharpa.py` | 可执行合模入口及通用 `load_spec`、`combined_spec`、`home_data`、`assert_dimensions`。使用 MuJoCo、NumPy、ElementTree。被渲染、运动、场景辅助和测试导入。 | 源 XML、安装偏移、颜色及 `MODEL_XML` 路径写在模块内；先写 `panda_sharpa.tmp.xml`，编译确认后替换正式合模 XML。移动 XML 需重算资源相对路径。 |
| `render_panda_sharpa.py` | 整机/手部渲染入口，导入 `render_utils`、`build_panda_sharpa`。Root README 和 Sharpa README 提供调用命令。 | 读取正式合模 XML，输出 `panda_sharpa_mounted_{full,palm,side}.png` 到 `outputs/sharpa/`。 |
| `render_utils.py` | 公用模块，无可执行入口。导入 MuJoCo、NumPy、Pillow；设定 OSMesa 和 PyOpenGL 平台，提供相机、渲染和输出路径。上层渲染、运动、触觉、抓取 V1/V2 均直接或间接使用。 | 以自身文件的 `parents[2]` 推断根目录；相机、尺寸及 `outputs/sharpa` 在代码内。移动时需更新根定位，保证平台设置先于渲染导入。 |
| `test_panda_sharpa.py` | 标准库 unittest 入口，依赖 NumPy、MuJoCo 及合模辅助。没有其它业务脚本导入；根 README 和 Sharpa README 引用。 | 读取正式合模与官方 Panda/Sharpa XML，在内存中验证接触和 29 个执行器，未见结果文件写入。 |
| `motion_test.py` | 独立运动入口与可复用姿态辅助，依赖合模和渲染模块。被触觉场景和运行入口导入。 | 读合模 XML，姿态与门槛内嵌。写 `motion_test/` 的关节 CSV、NPZ、PNG 和 JSON；可选 FFmpeg 子进程输出 `open_close.mp4`。 |
| `tactile_test/scene.py` | `SceneBuilder` 枚举指尖、创建探球与 touch。无 CLI，用 `sys.path` 定位 Sharpa 模块，依赖 `render_utils`、`build_panda_sharpa`、`motion_test`。由 `run_tactile`、抓取 V1、间接由 V2 使用。 | 读取合模，内嵌指尖尺寸、探球和场景参数；生成 `outputs/sharpa/tactile_test/` 各试验 MJCF 并重写网格路径。 |
| `tactile_test/run_tactile.py` | 标定及反馈实验入口，依赖 `scene`、`motion_test.local_mount`、`render_utils`，绘图分支使用 Matplotlib。V1 从本入口模块导入 `smooth`。 | `--index-only`、`--threshold-n`（默认 0.35 N）；写标定报告、CSV、截图和曲线。 |
| `fruit_grasp/run_grasp.py` | V1 基线/自适应入口，导入 `scene`、`render_utils` 及 `run_tactile.smooth`，通过 `sys.path` 找到同级目录。V2 引用 `Trial`、`build`、`write_rows`、模型构建依赖和加载配置所需常量。 | 加载同目录 `grasp_plan.json`、合模 XML 和已标定的触觉几何。工况常量在代码内，`--case` 与可选 `--ffmpeg` 控制，写 `outputs/sharpa/fruit_grasp/` 下各工况 XML、CSV、PNG、JSON 和标称视频。 |
| `fruit_grasp/grasp_roll_v2.py` | V2 控制、回放和验证入口，沿用 V1、姿态计划、MuJoCo 和 Pillow。用 FFmpeg 编码、ffprobe 校验。未发现本项目其他脚本导入该模块。 | `--output`、`--video-output`、`--ffmpeg` 与三种阶段模式。读原始合模或已有 V2 `grasp.xml` 与 CSV，写 V2 表格、场景、报告和 `outputs/videos/` 的正式 MP4。运行参数大多内嵌，使用系统 DejaVu 字体。 |

`src/fruit_sorting/` 下的 11 个 `__init__.py` 均为零字节包标记（包根及 control、core、evaluation、perception、planning、robots、sensing、simulation、tasks、utils），无执行入口和运行调用。目录树中的 `tests/`、`assets/`、`configs/`、`data/`、`experiments/` 中未发现业务文件。

| Menagerie Python 文件 | 上游功能及调用关系 |
| --- | --- |
| `catalog.py` | 上游模型分类、许可与预览工具库，无 CLI；由上游 registry 和 gallery 导入。 |
| `build_registry.py` | 上游注册表构建 CLI，读取 catalog、MJCF、Git 和上游 Python 工具，默认写上游 registry。依赖的上游 Python 子树在当前稀疏工作树中未检出。 |
| `format_xml.py` | 上游 MJCF 格式化 CLI，依赖 lxml；有写回选项。 |
| `generate_gallery.py` | 上游模型目录图像生成 CLI，依赖 catalog、MuJoCo、NumPy、Pillow、tqdm、absl；读取上游模型并写图库。 |
| `regenerate_license.py` | 上游区域许可整理 CLI，读取/生成上游许可文本。 |
| `sharpa_wave/make_right.py` | 上游手部镜像模型与资源生成 CLI，属于 Sharpa Wave 发布内容。 |

本地项目脚本通过官方 XML、网格和 MuJoCo 加载上游模型。经 import、`subprocess` 和文档命令搜索，未见项目调用上述六个上游 Python 工具。它们连同上游 Notebook、Makefile、镜像手和资源一起保留。

## 4. 路径和可复现风险

1. **合模产物也是现用输入。** `outputs/sharpa/panda_sharpa.xml` 由脚本生成，但测试、三条实验链和历史报告使用这个路径。将其作为普通缓存清理会使现有入口无法加载。保留正式文件，后续由确定的官方提交、生成器和合模参数重建验证。
2. **实验模块同时是下游 API。** V2 → `run_grasp` → `scene` / `run_tactile.smooth`；`scene` 与 `run_tactile` → `motion_test`；合模和渲染辅助被多级调用。仅移动或归档 V1、标定、运动脚本会断开链路。不要将 `sys.path` 拼接路径、固定 `parents[2]` 和计划 JSON 相对路径当成可随意搬动的独立文件。
3. **路径与文件格式依赖。** V2 `Replay` 由输出目录读 `grasp.xml`、`grasp_events.csv`、`grasp_contact_force.csv`、`grasp_trajectory.csv`，验证还读取 `grasp_contact_pairs.csv`、帧 CSV 和版本化视频。V2 支持 `--output` 指定任意试跑目录，因此没有静态路径也可能作为人工回放目标。V1、运动和触觉现存 JSON 写有绝对结果路径；V2 验证 Markdown 也写入视频绝对路径。移动模型或结果前需要核查这些路径、文档链接、运行器、XML 引用和人工使用路径。
4. **已有实验的正常运行可能覆盖产物。** 合模入口会替换正式 XML；多个入口默认写回原结果；V1 `write_rows` 在列表为空时可移除同名结果；V2 `--verify-only` 也会重写 Markdown。后续验收应在隔离输出或完整备份后运行，并同时指定 V2 的 `--video-output`。本阶段仅验证静态关系。
5. **环境和说明存在补齐项。** `pyproject.toml` 仅直接声明 MuJoCo，代码直接使用 NumPy、Pillow、Matplotlib。环境文件写有 `pip -e .` 和 pytest，现场安装元数据与其不完全一致。FFmpeg/ffprobe、OSMesa 与 V2 字体是系统/运行时依赖。Sharpa README 最后一行称没有触觉或抓取实现，与已存在结果不符。先记录，批准后再调整文档和依赖清单。
6. **试跑参数与源码版本的来源记录不完整。** 一些旧试跑有不同轨迹但字节相同的场景 XML，单凭场景无法还原控制参数。项目根缺少提交版本。正式与失败对照均保留；V3 起用配置、源码版本、模型校验值与输出清单关联。

## 5. 文件处置建议

| 类别 | 当前范围 | 处置与影响 |
| --- | --- | --- |
| A · 必须保留 | 上游工作树及 Git sparse 元数据；正式合模及三个安装图；上述 9 个项目 Python 文件及 V1/V2 共用 JSON；项目级 README、`.gitignore`、`environment.yml`、`pyproject.toml`；正式运动/触觉/V1/V2 成果、V1 停止和失败对照、两份版本化视频；包骨架及保留目录。 | 任何迁移都需先保全原版本的加载、链接和复现；最先执行只应涉及已批准的 C 类文件。 |
| B · 建议归档 | `scripts/sharpa/README.md` 中的旧阶段说明，`outputs/sharpa/{motion_test,tactile_test}/calibration_notes.md`，`outputs/sharpa/fruit_grasp/experiment_notes.md`；V1 `pilot_initial`、`pilot_mid_thumb`、`pilot_wide_thumb`，V2 `pilot_initial`、`pilot_probe`、`pilot_thumb`、`pilot_wrap`、`pilot_soft_limit` 等有明确场景/实验意义的历史诊断记录。 | 方法和复现实验文字可归档到 `docs/` 或 `experiments/`；实际日志、场景、CSV 和图仍属于 outputs。试跑当前已按版本分组，建议就地保留。自制几何脚本未找到，如将来证实存在，先审计再考虑 `scripts/legacy/`。 |
| C · 确认后可删除 | 第 6 节列出的 **18 个具体文件**。 | 只涉及 10 个缓存和 8 个已验证副本；保留各 CSV 的正式或诊断副本。预计释放 **约 51.3 MiB**。 |
| D · 暂时无法判断 | V2 `pilot_ringlow`、`pilot_yplus`、`pilot_yminus`、`pilot_spread`、`pilot_spreadlow`、`pilot_margin`、`pilot_margin2`、`pilot_margin3` 等参数试跑的独有数据。部分历史来源只由目录名、轨迹或错误说明表明，缺少当时脚本快照/参数清单。 | 保留原位。待明确是否用于论文/比赛的消融、失败诊断与回归后再评估。无顶层 Git 降低恢复能力，已识别的正式依赖仍按 A 类保留。 |

### 重复文件的取舍

SHA256 全扫找到 **14 组非空字节完全相同的文件**，无重复 MP4。各工况相同初始姿态的 `approach.png`、部分 `first_contact.png` 和同模型 `grasp.xml` 仍是各自工况的复现材料，保留各自的目录位置。大小相同或同名的其他 CSV 不视为重复。各级空包标记也保留。

V2 `pilot_clearance/` 的四份 CSV 与 **V2 正式根目录**一一同哈希；其 XML 的相对网格路径层级不同，将 `file` 归一到同一个实际网格后内容一致，试跑报告有自己的验证上下文。V2 `pilot_seat/` 的四份 CSV 及 XML 与 **`pilot_soft_limit/`** 各自同哈希；后者还保存帧索引、历史报告和渲染日志。本次建议只移除两个试跑的四份重复 CSV，保留所有 XML 和报告。清理后两条旧 `--output` 回放路径需要改用各自对应的保留目录，正式控制与复现入口不受影响。若这两处仍是人工使用的回放路径，应先维持副本。

## 6. 拟删除文件完整路径

下面的候选逐项按内容、项目内路径、Python 导入和动态读取、MJCF 引用、配置、文档/测试、子进程与 Git 范围复核。未发现仓库内显式引用这两个试跑目录的命令或配置；对运行时 `--output` 的人工使用保留上述条件。缓存都有对应源码；现有运行解释器可从源码按需生成对应版本缓存。C 类全部在 Menagerie 之外，项目顶层 Git 无历史可恢复。候选均是独立 inode，链接数为 1。报告记录文件大小与 SHA256，执行审批前需要重新核验。


| 拟删除完整路径 | 逻辑字节数 | SHA256 | 保留目标或再生成来源 |
| --- | ---: | --- | --- |
| `$PROJECT_ROOT/outputs/sharpa/fruit_grasp_v2/pilot_clearance/grasp_contact_force.csv` | 2,454,169 | `f526a8c72f395c40a603ed9d5cf03a765f0ad6bde1ec469b2015977ec344b75a` | 同 SHA256 的 `outputs/sharpa/fruit_grasp_v2/grasp_contact_force.csv`。旧试跑路径将改用此副本。 |
| `$PROJECT_ROOT/outputs/sharpa/fruit_grasp_v2/pilot_clearance/grasp_contact_pairs.csv` | 5,445,050 | `e1462876d2025abfe6df24841c0b58ef131d3edb7891eaa055a86ad59391d9bb` | 同 SHA256 的 `outputs/sharpa/fruit_grasp_v2/grasp_contact_pairs.csv`。旧试跑路径将改用此副本。 |
| `$PROJECT_ROOT/outputs/sharpa/fruit_grasp_v2/pilot_clearance/grasp_events.csv` | 1,979 | `e649f58943f85d80f757323ab537777a0ae2582ddd7a5bb90219fae97834cda6` | 同 SHA256 的 `outputs/sharpa/fruit_grasp_v2/grasp_events.csv`。旧试跑路径将改用此副本。 |
| `$PROJECT_ROOT/outputs/sharpa/fruit_grasp_v2/pilot_clearance/grasp_trajectory.csv` | 18,873,303 | `96823a8e4e80030cc82f590db71348e5b27a788ec19202dfbd94f209728d9dae` | 同 SHA256 的 `outputs/sharpa/fruit_grasp_v2/grasp_trajectory.csv`。旧试跑路径将改用此副本。 |
| `$PROJECT_ROOT/outputs/sharpa/fruit_grasp_v2/pilot_seat/grasp_contact_force.csv` | 2,451,441 | `f9dca96b556489de4bff1ac2e2cd697f6fc89619ab0f6514d674a70cbb328e7f` | 同 SHA256 的 `outputs/sharpa/fruit_grasp_v2/pilot_soft_limit/grasp_contact_force.csv`。旧试跑路径将改用此副本。 |
| `$PROJECT_ROOT/outputs/sharpa/fruit_grasp_v2/pilot_seat/grasp_contact_pairs.csv` | 5,348,868 | `f92a052b37e2d16bf1c589ef14d35233dcc1679fc530b981736a7850b927e2a6` | 同 SHA256 的 `outputs/sharpa/fruit_grasp_v2/pilot_soft_limit/grasp_contact_pairs.csv`。旧试跑路径将改用此副本。 |
| `$PROJECT_ROOT/outputs/sharpa/fruit_grasp_v2/pilot_seat/grasp_events.csv` | 1,983 | `b795e58e23c90bf16a9cf4808e6335d1d697c5b9ed2d87174f166a9f36d3aa85` | 同 SHA256 的 `outputs/sharpa/fruit_grasp_v2/pilot_soft_limit/grasp_events.csv`。旧试跑路径将改用此副本。 |
| `$PROJECT_ROOT/outputs/sharpa/fruit_grasp_v2/pilot_seat/grasp_trajectory.csv` | 18,943,383 | `dda77782ccf51ecf88d7edf3b75f2133e52e64d20e583d1a178f1fd3a1597a3c` | 同 SHA256 的 `outputs/sharpa/fruit_grasp_v2/pilot_soft_limit/grasp_trajectory.csv`。旧试跑路径将改用此副本。 |
| `$PROJECT_ROOT/scripts/sharpa/__pycache__/build_panda_sharpa.cpython-311.pyc` | 8,157 | `5c073910b1f2e706ce50d12835ab6862c000075d37234f79c9a3f10de20c4fb6` | 源码 `scripts/sharpa/build_panda_sharpa.py`。缓存再生，无运行依赖。 |
| `$PROJECT_ROOT/scripts/sharpa/__pycache__/motion_test.cpython-311.pyc` | 34,007 | `508ae4128122e606eab03437ab301b065c88eff65adfa2116bbaffd5bebf95ca` | 源码 `scripts/sharpa/motion_test.py`。缓存再生，无运行依赖。 |
| `$PROJECT_ROOT/scripts/sharpa/__pycache__/render_utils.cpython-311.pyc` | 3,770 | `2f827af5eba5f87bae1713fa16b47ce8b7ed14ae27e3ee6084d302db01bbe346` | 源码 `scripts/sharpa/render_utils.py`。缓存再生，无运行依赖。 |
| `$PROJECT_ROOT/scripts/sharpa/fruit_grasp/__pycache__/grasp_roll_v2.cpython-311.pyc` | 82,886 | `a28536ac032780487b5407441a4b8b52321443aff0736c1201289b010e705091` | 源码 `scripts/sharpa/fruit_grasp/grasp_roll_v2.py`。缓存再生，无运行依赖。 |
| `$PROJECT_ROOT/scripts/sharpa/fruit_grasp/__pycache__/run_grasp.cpython-311.pyc` | 51,575 | `34feca0604a4b33847ba335f3feabf7326df2669b75035d3a27d4137e56eab3b` | 源码 `scripts/sharpa/fruit_grasp/run_grasp.py`。缓存再生，无运行依赖。 |
| `$PROJECT_ROOT/scripts/sharpa/tactile_test/__pycache__/run_tactile.cpython-311.pyc` | 48,053 | `c945dec709f768443158c36f2064438ac66536da3c8c32deb705e0f558e76551` | 源码 `scripts/sharpa/tactile_test/run_tactile.py`。缓存再生，无运行依赖。 |
| `$PROJECT_ROOT/scripts/sharpa/tactile_test/__pycache__/scene.cpython-311.pyc` | 14,831 | `b47ed1b68d47362dee7caa22cbb817f82b6fc5a5d706f50fea3f44776df42832` | 源码 `scripts/sharpa/tactile_test/scene.py`。缓存再生，无运行依赖。 |
| `$PROJECT_ROOT/src/fruit_sorting/__pycache__/__init__.cpython-313.pyc` | 168 | `57208b081aead5d78b08e3b36f1c9d0b5ff39d7ec832e2d8c6d0177d94c4e996` | 源码 `src/fruit_sorting/__init__.py`。缓存再生，无运行依赖。 |
| `$PROJECT_ROOT/src/fruit_sorting/evaluation/__pycache__/__init__.cpython-313.pyc` | 179 | `0e449443af2f9627a5bd5d10b156b29a04bdc48064ea3f27c84b6762e28f4ba1` | 源码 `src/fruit_sorting/evaluation/__init__.py`。缓存再生，无运行依赖。 |
| `$PROJECT_ROOT/src/fruit_sorting/simulation/__pycache__/__init__.cpython-313.pyc` | 179 | `56547a68eeb03b565bccc12a150c6a761fd04459660720fcb17215469b930a1d` | 源码 `src/fruit_sorting/simulation/__init__.py`。缓存再生，无运行依赖。 |

合计 **18 个文件，53,763,981 字节（51.27 MiB）**。扫描时文件分配块合计约 **53,800,960 字节（51.31 MiB）**。网络文件系统快照、备份或底层去重会影响实际释放量。候选不含目录、源码、模型、图片或视频。


## 7. 审批后的目录规范方案

当前阶段先保留路径。下面按依赖顺序拆分后续变更，保持项目原入口可用。

| 当前路径或职责 | 目标及路径更新 |
| --- | --- |
| `scripts/sharpa/render_utils.py` 与合模辅助 | 后续分别归入 `src/fruit_sorting/simulation/` 下的渲染和模型模块。调整 `render_panda_sharpa`、`motion_test`、`scene`、`run_grasp`、`grasp_roll_v2` 与测试的导入，替换基于脚本层级的根路径推断；可执行合模入口留在 `scripts/`。 |
| `motion_test.py` 的姿态/控制辅助、`tactile_test/scene.py` 的传感与场景辅助、`run_tactile.smooth` | 提取到 `src/fruit_sorting/{control,tactile,planning,simulation}/` 对应模块，保留运动和触觉 CLI。补上显式包导入并逐条切换 V1/V2 的调用。当前空的 `sensing/` 仍保留，V3 的新触觉算法使用 `tactile/`。 |
| `fruit_grasp/run_grasp.py` 与 V2 的可复用部分 | 先验证 V2 对 V1 `Trial`、`build`、`write_rows` 的兼容性，再分离 V2 的 IK、触觉保护、状态机和回放通用模块。把 `scripts/` 清晰限定为入口；现有 V1/V2 的命令与对比工况继续可运行。 |
| `scripts/sharpa/fruit_grasp/grasp_plan.json` | 拟移至 `configs/experiments/`。两个入口当前均用 `HERE/"grasp_plan.json"`，同时更新并记录计划 SHA256。原实验结果中涉及该文件的复现说明一并核对。其它运动、触觉、仿真、视频配置按需分离到现有子目录。 |
| `scripts/sharpa/test_panda_sharpa.py` | 归入 `tests/integration/` 后更新真实模块导入、根 README、Sharpa 说明和命令示例。需要过渡时保留原命令兼容入口。 |
| `scripts/sharpa/README.md` | 拟归入 `docs/`，更新根 README 的 Markdown 链接，并更新过时的抓取和触觉状态。此文件未被实验入口读取。 |
| `outputs/sharpa/motion_test/calibration_notes.md`、`outputs/sharpa/tactile_test/calibration_notes.md`、`outputs/sharpa/fruit_grasp/experiment_notes.md` | 这些是人工方法与复现记录，拟归入 `docs/` 或 `experiments/` 对应阶段；扫描未见运行器读取或写这三份文件。归档时保留来源与现有结果路径，并核对项目说明和用户常用链接。生成的 `grasp_validation.md`、日志和图表仍存 `outputs/`。 |
| `outputs/sharpa/panda_sharpa.xml` 和现有实验 XML/结果 | 近期原位保留。合模生成器与上游模型是可版本化源，合模 XML 是正式可重建产物。以后若将失败试跑归档到版本目录的子目录，须在复制品中按新层级重写 `file`、检查 `include`、保留参数和原入口，并实际重新加载。 |
| `assets/`、`data/`、`mujoco_menagerie/` | `assets/` 留给自定义水果、机械手、夹具和内置场景资产；`data/` 只供输入原始数据、标签、处理数据与数据集；`mujoco_menagerie/` 仅按上游 Git 管理。 |

**移动候选的核对方式。** 上表的文件和模块均已查 Python 导入、`sys.path`/JSON 读取、XML 引用、FFmpeg 等子进程、README/标定说明及现有测试。测试、入口、计划与通用模块都是 A 类，迁移之后必须有可用的替代路径和回归验收。当前未给任何旧试跑安排实际移动路径，避免相对网格引用、绝对报告链接和 CLI 回放路径失效。三份人工方法说明与脚本目录 README 是明确的 B 类可迁移对象，内容须保持，且须先更新实际链接。顶层 Git 缺失的情况下，以附录校验值和备份确认文件版本。

### 执行顺序及回退

1. 获得明确的文件及动作批准后，重扫候选、SHA256、文件统计与 Menagerie Git 状态。根目录无 Git 时，先记录清单并备份待动的不可重建源码、配置、说明及试跑唯一数据。对 C 类 CSV 逐一确认其保留副本仍同哈希；批准可另附仅清缓存或仅清副本的范围。
2. 仅对获批的完整路径执行动作。目录结构调整先在隔离副本替换引用和验证，再移交。禁止无范围的递归删除，保护 Menagerie 的稀疏克隆、原始模型和运行中的实验。不调整其它 Conda 环境。
3. 在 `fruit_mujoco` 下进行用户要求的迁移验收。先用 `python -B` 做实际导入，重新加载正式组合及 Panda、Sharpa 原始模型，断言 7+22 关节、29 执行器、网格可解析。运行现有 `python -B scripts/sharpa/test_panda_sharpa.py` 或迁移后的等效入口。再实例化触觉场景构建器，核对五指，加载既有标定场景和 V2 场景、轨迹、触觉 CSV 与视频；动态标定或 V2 复现安排在受控的独立输出路径。用同一快照中的校验值复核正式 CSV、PNG、MP4 和报告。此处列的是后续验收，当前没有在正式目录重跑。
4. 任一项失败时停止后续操作。按备份恢复已动文件和路径引用；从保留副本复原重复 CSV，重新校验被影响的模型和核心数据。恢复状态清楚后再提交新的调整方案。

## 8. V3 开发规范

V3 尚处于计划阶段。核心算法使用现有包根 `src/fruit_sorting/`，触觉力估计、滤波和接触判据放 `tactile/`，Panda/Sharpa 控制与力平衡放 `control/`，IK 和轨迹放 `planning/`，识别定位放 `perception/`，模型和仿真放 `simulation/`。入口放 `scripts/`，配置放 `configs/`，实验方案、对照工况和复现命令放 `experiments/`，自动化测试放 `tests/`，技术与方法文档放 `docs/`。只有程序运行产物写入 `outputs/`。

V3 的每次运行使用唯一运行标识，结果可写入 `outputs/sharpa/fruit_grasp_v3/<run_id>/`，其中运行清单记录源码 Git 提交或已打包源码清单的 SHA256、配置路径和 SHA256、Menagerie 提交、模型 SHA256、MuJoCo/环境版本、种子、运行命令、输出目录和验证状态。在顶层 Git 建立之前以可恢复的源码快照和校验值关联。视频继续采用 `实验名_版本_视角.mp4` 的版本命名，集中写入 `outputs/videos/`，清单引用视频路径和哈希。V1/V2 的原产物、旧视频及主要输入保持可复现，V3 输出使用新的版本目录。


## 附录 A · 关键文件 SHA256

本表覆盖正式脚本、配置、模型、标定、两版抓取的主要结果，以及待归档方法记录。相对路径从项目根解析。

```text
c53238886e0942f6836c1b5a20ea4f88933ee761fe858f2a40fb9a786b61d371  .gitignore
b22a2c307eb9d68de96b7454a2262575b9aa32d021b77b21a074a0acb68c47ea  README.md
6b6532d57472d8fc81485d1c75813f8e09d85be1a46efeef27a0805d3f1665e2  environment.yml
f05c9674dbc6081c8f096133d8537bdd977f87ec8eeb6264a77a9295ae88af09  mujoco_menagerie/franka_emika_panda/panda_nohand.xml
3ebba8cf18bd6c7ed31c257408e43d19eefcadb5cd253c286ba66350a5fd00cc  mujoco_menagerie/sharpa_wave/left_hand.xml
f56b39f694700370fc5a1d7e247c0486567cb6e1f2ba64c7052d20de027d0b0e  outputs/sharpa/fruit_grasp/adaptive/approach.png
b9517d9fda40ab0593af89fc48f56b56d8607700dd493e4f4ea232d2b23783cd  outputs/sharpa/fruit_grasp/adaptive/closing.png
0d2a427197d0c6ee147908076bb19162eaba3c902209d1bbd844e6b240c0fc09  outputs/sharpa/fruit_grasp/adaptive/contacts.csv
b5ca3b020cfb88906da35341146a52a37032b406d04b91ad8bc5c47070a4ef81  outputs/sharpa/fruit_grasp/adaptive/first_contact.png
5da418e9c04df39ef6e17ece4d5cf9720b40b967c7d132b6fb0625bcff7dad52  outputs/sharpa/fruit_grasp/adaptive/grasp.mp4
a64d42527e3dcc7aec026ae7a093c6f19a9d0bb99edca4747d33fa07309d8dcb  outputs/sharpa/fruit_grasp/adaptive/grasp.xml
9d5e6b8fe4cf4d320805ca005cd146f87dbdfa10d08573232a9d936031c22c59  outputs/sharpa/fruit_grasp/adaptive/grasp_curves.png
758c458bf2189930b5d6ec6353359b080a29f7afa4dcb75991de55b11aa799be  outputs/sharpa/fruit_grasp/adaptive/hold.png
7d8baf95c5966a7a0775e120e2f371381b8cae9f1c5ec2ed046d837179641a48  outputs/sharpa/fruit_grasp/adaptive/lift.png
ffde7b76fa142eaae85ac5ebe5aada0a394a8ece5ab716ed0e9f4ff4aec061bc  outputs/sharpa/fruit_grasp/adaptive/place_settle.png
5aebaf9f2028454de3e409c4ad9389933d316afe8ec17dadb5a2f9cffbcef506  outputs/sharpa/fruit_grasp/adaptive/release.png
3c5db14f75a3d88f6201fedbaa9a4a9331d06bedefebd4822c402de340b68ec3  outputs/sharpa/fruit_grasp/adaptive/released_open.png
af8dad2b0343ba671f0e9285414bfc02065da7b0c565716445843c49962ccd52  outputs/sharpa/fruit_grasp/adaptive/report.json
8144d7ced789349aaaba2637fce65cf90c4a4fb943944b95a43662869b0b2fe2  outputs/sharpa/fruit_grasp/adaptive/samples.csv
f56b39f694700370fc5a1d7e247c0486567cb6e1f2ba64c7052d20de027d0b0e  outputs/sharpa/fruit_grasp/baseline/approach.png
c62f5ee8402d3c8da6b50a515b18a4386804ca3b3883026d9a9887f52da2f195  outputs/sharpa/fruit_grasp/baseline/closing.png
c74692244d5161ea27059f2ad9c286a028e15ec776688d85801697cb17c63339  outputs/sharpa/fruit_grasp/baseline/contacts.csv
dc48fff696e4135f7e8545dc2be4e261dbe44644be48b8df4bcc12c1134cf063  outputs/sharpa/fruit_grasp/baseline/failure.png
c88e25b2c58eda5be2efec456de970af6f174753708837b27f35df16e46cd2c6  outputs/sharpa/fruit_grasp/baseline/first_contact.png
a64d42527e3dcc7aec026ae7a093c6f19a9d0bb99edca4747d33fa07309d8dcb  outputs/sharpa/fruit_grasp/baseline/grasp.xml
76105accc76de5129206df7cbbcfaeca92ff9d9c31b978bf1130ebecc2bb6327  outputs/sharpa/fruit_grasp/baseline/grasp_curves.png
27abf6c6ea8aa5ae07c035ceaaa6984c41546a47ac8c623fd9ebec4a2caf981c  outputs/sharpa/fruit_grasp/baseline/lift.png
92c3708e0256838848b2bed1fbc32aae8816de266e3468d1ad2a29ee83993646  outputs/sharpa/fruit_grasp/baseline/report.json
ca6d9f2bf8d3500c4ece541c5c06045af9319502407028051e25c7805decb361  outputs/sharpa/fruit_grasp/baseline/samples.csv
c0b3e69a15e1eafec8988e983f4567f7ce9e0f256389da8aeef7096882392060  outputs/sharpa/fruit_grasp/comparison_report.json
045efbe64a84936a5276fbb9e4a9610f6f81797985709869919d6bbbfae0aaa8  outputs/sharpa/fruit_grasp/experiment_notes.md
f56b39f694700370fc5a1d7e247c0486567cb6e1f2ba64c7052d20de027d0b0e  outputs/sharpa/fruit_grasp/friction_065/approach.png
40d8b8a992315b5edd330012858f1bccfd0f89c8e4c29cc1f66f9428306de8d6  outputs/sharpa/fruit_grasp/friction_065/closing.png
c68bedba434a5c08129d1c70251d694200c36ec8fb6469c9b8a361ab4c78a239  outputs/sharpa/fruit_grasp/friction_065/contacts.csv
a0d8800743f23bc103432365066f105ec609387d9441de10f7ef6c2459d3cab8  outputs/sharpa/fruit_grasp/friction_065/failure.png
b5ca3b020cfb88906da35341146a52a37032b406d04b91ad8bc5c47070a4ef81  outputs/sharpa/fruit_grasp/friction_065/first_contact.png
2a83a5ab001e5c131d384fa91e16a4070d19b752a5363987579b0f858343c1a8  outputs/sharpa/fruit_grasp/friction_065/grasp.xml
f79dbf6cf1892e3962fc4588775b018275108480b8c93e515409b10d80a13b14  outputs/sharpa/fruit_grasp/friction_065/grasp_curves.png
80e26bbbc936fb912d291a383d782446f6bf5b8cf719b8cc95ee28d219df0b02  outputs/sharpa/fruit_grasp/friction_065/report.json
165d054d606a4656809af10babc0480c4a905f05b806a19e5e24f640dd431ade  outputs/sharpa/fruit_grasp/friction_065/samples.csv
f56b39f694700370fc5a1d7e247c0486567cb6e1f2ba64c7052d20de027d0b0e  outputs/sharpa/fruit_grasp/mass_180g/approach.png
646c0f6b1fe6b53f3c7d14f57e7d37334359e0bd65a04ed4f6c7977890ba9790  outputs/sharpa/fruit_grasp/mass_180g/closing.png
575b045ac7212ddf2fd0ae1051af99ea2b5e338189dede4a280054ff9e74e98d  outputs/sharpa/fruit_grasp/mass_180g/contacts.csv
b5ca3b020cfb88906da35341146a52a37032b406d04b91ad8bc5c47070a4ef81  outputs/sharpa/fruit_grasp/mass_180g/first_contact.png
ec6ccdf8c9738303aa1623b57b4fb14c3e49ba0ad71453ebd0f285c11fb0a0e1  outputs/sharpa/fruit_grasp/mass_180g/grasp.xml
bde95726d148b7fe2c73c3cf6d9d085a072c7c4bcd3480edcfcaf78551580a01  outputs/sharpa/fruit_grasp/mass_180g/grasp_curves.png
90f1536ceb3f3c89b1eace759184c35674b52890ed34cdaabb989aac399dd28c  outputs/sharpa/fruit_grasp/mass_180g/hold.png
4890bb1d6449a5249d8971038566cd4776bb7e317afcfd6fa73d5513a39308f9  outputs/sharpa/fruit_grasp/mass_180g/lift.png
82a9d8c2717c9892a552e4dedc24406b5d5deae68e6ea7715801dd5fefa3265a  outputs/sharpa/fruit_grasp/mass_180g/place_settle.png
b9e104684dfb0f4935d43f5086b07bfa7f78cd1e37a8442e73e161a284f7dccc  outputs/sharpa/fruit_grasp/mass_180g/release.png
d954c937a7e7d9f4fd75923e8f1b18ed6d92e96a42f3fbef831ebb18376cc4a7  outputs/sharpa/fruit_grasp/mass_180g/released_open.png
72b38009eae57e5bc7084d8b902ab94c3b5a3fa6015b6e313077165ada90c57d  outputs/sharpa/fruit_grasp/mass_180g/report.json
f9f83564c696b4e13eb9e07c327bab779a8e6cc8d8726bd0bea7dc5f6fba54c1  outputs/sharpa/fruit_grasp/mass_180g/samples.csv
f56b39f694700370fc5a1d7e247c0486567cb6e1f2ba64c7052d20de027d0b0e  outputs/sharpa/fruit_grasp/ramped/approach.png
d5c5b477a0d805010a38bd49e91e7515925556d8bf682fdcba8b1638be2b3185  outputs/sharpa/fruit_grasp/ramped/closing.png
6451a918b3357c3d9ae7cf87c565689f3cf4cdac8b2d306d2b656a8fe87fc3a6  outputs/sharpa/fruit_grasp/ramped/contacts.csv
b5ca3b020cfb88906da35341146a52a37032b406d04b91ad8bc5c47070a4ef81  outputs/sharpa/fruit_grasp/ramped/first_contact.png
a64d42527e3dcc7aec026ae7a093c6f19a9d0bb99edca4747d33fa07309d8dcb  outputs/sharpa/fruit_grasp/ramped/grasp.xml
caf0e6f0ce4081185358e4a57818e919f4aa6b553c1310dd76f08c250d596aa2  outputs/sharpa/fruit_grasp/ramped/grasp_curves.png
41562c29e5576323bd1a4dd7c55ee91958737b6d0cd421d20127c9acd2a2f2cc  outputs/sharpa/fruit_grasp/ramped/hold.png
46db46208821911cc08b366fc2781a8dff2c6024d9db41627b76af46218234a3  outputs/sharpa/fruit_grasp/ramped/lift.png
1f301f0ce5698759f2eae828db5f0fe4396fc912d7e0eed040bde152d2c0caac  outputs/sharpa/fruit_grasp/ramped/place_settle.png
12f7a5f69031b20a6e2aa16fe2db67543a4188ce39f0b529cf3ecd204481bd30  outputs/sharpa/fruit_grasp/ramped/release.png
075cfdbf855fb1f43071e998706bab76ba58f4cd327bb6a1cc7fc246b5e58b53  outputs/sharpa/fruit_grasp/ramped/released_open.png
57b66c86f3f900ac64d1438b2e8529cd58c09a6571a628c3053d0f7f92980f39  outputs/sharpa/fruit_grasp/ramped/report.json
113048f10887f2e87f5791b35fd92fabeeee7778ba34fb3728da4357b32f71b9  outputs/sharpa/fruit_grasp/ramped/samples.csv
f56b39f694700370fc5a1d7e247c0486567cb6e1f2ba64c7052d20de027d0b0e  outputs/sharpa/fruit_grasp/speed_130pct/approach.png
a754aa2f6f74e9c50d465bb8eab8bae66b5fdebfa2ca534b72e62360c65321d8  outputs/sharpa/fruit_grasp/speed_130pct/closing.png
7f25e5f19bc2dd7d294e3a286c696d3dc897470c2ca7fc071c9950accb275f2f  outputs/sharpa/fruit_grasp/speed_130pct/contacts.csv
f5d2dff6c2ed8cf21a983699c9563723eee4df16d6aa8052dada3130869fb4ac  outputs/sharpa/fruit_grasp/speed_130pct/first_contact.png
a64d42527e3dcc7aec026ae7a093c6f19a9d0bb99edca4747d33fa07309d8dcb  outputs/sharpa/fruit_grasp/speed_130pct/grasp.xml
ac3a41b04c60c645de867340719464b70b244785e275314d5924b1ec8e7d926e  outputs/sharpa/fruit_grasp/speed_130pct/grasp_curves.png
ddb12334fa683bab6d392f47d049dc9ce74075421ea1ff37d3382b6ae8e9f892  outputs/sharpa/fruit_grasp/speed_130pct/hold.png
2f18d0b3833edb42b4c6164cb9789b2cc8f4aa6da0d3d9591df340a0b3007865  outputs/sharpa/fruit_grasp/speed_130pct/lift.png
ccc35bbb91272b787a4321ba69587d0b3efc70336380939f430b7b4596dbb8b0  outputs/sharpa/fruit_grasp/speed_130pct/place_settle.png
879b3e55d8925e924988ca4653c8b942f2cf30fc43e6e6a3dd939993614f37f9  outputs/sharpa/fruit_grasp/speed_130pct/release.png
30ce75342e41477fadee2758dd46f38c5db54266321e4b28ede3e823c3774386  outputs/sharpa/fruit_grasp/speed_130pct/released_open.png
b4a40483c9bfc83761c23f519adc032e1a6e825b7dfc8f99845e724a4558c754  outputs/sharpa/fruit_grasp/speed_130pct/report.json
0ea854c9565cca8a4b8b319770313fb37ca725db30e7fecd7e5178a873b133f7  outputs/sharpa/fruit_grasp/speed_130pct/samples.csv
2122b7045df61aec61b43673045b9a855d3627906c0db67f3c8a55bb30e70d91  outputs/sharpa/fruit_grasp/verification.log
cdf0c43d1106601222bde8d5c4bf56fea9d24da0098bdc8d7ddb4e18011eb7ba  outputs/sharpa/fruit_grasp_v2/grasp.xml
f526a8c72f395c40a603ed9d5cf03a765f0ad6bde1ec469b2015977ec344b75a  outputs/sharpa/fruit_grasp_v2/grasp_contact_force.csv
e1462876d2025abfe6df24841c0b58ef131d3edb7891eaa055a86ad59391d9bb  outputs/sharpa/fruit_grasp_v2/grasp_contact_pairs.csv
e649f58943f85d80f757323ab537777a0ae2582ddd7a5bb90219fae97834cda6  outputs/sharpa/fruit_grasp_v2/grasp_events.csv
7556182bfe75eee8c5ef499256e8783372f83946a0acf019ba2f272964bca9ef  outputs/sharpa/fruit_grasp_v2/grasp_render.log
96823a8e4e80030cc82f590db71348e5b27a788ec19202dfbd94f209728d9dae  outputs/sharpa/fruit_grasp_v2/grasp_trajectory.csv
8fa8cb08c669ea02ec9534f7c4214e69a74e1eff2d7ad0127d870209ff88a841  outputs/sharpa/fruit_grasp_v2/grasp_validation.md
a97e91a148cd57b86197a3c275b8ee4330c6362a549229a96c48b056bd023502  outputs/sharpa/fruit_grasp_v2/grasp_video_frames.csv
c55f8000eb5f221d74b9ed2dfe98fefa4bc4b111dd18775d55ad2b4d751c1302  outputs/sharpa/motion_test/01_open.png
67ac4313cc8d398486c0464cdc824f8cfe22e44f4729865a1c275246394e3e89  outputs/sharpa/motion_test/02_half_fist.png
9d6a8bffa1ab98ede7788c3dc0dfb3873229715213a761a53961566cac098181  outputs/sharpa/motion_test/03_fist.png
66372f616461018be1e75a3e1fd8a4ddbc6c14717a258a393d63b8a5dd6e897e  outputs/sharpa/motion_test/04_reopened.png
e006a1fefe3c1eedf779cb134b0cc29c5898a3de27dfa95fc6986e117f44570c  outputs/sharpa/motion_test/05_index_curl.png
cabdf28250bf1de296baf8dd3d5cf61c5912a6b8327ab8c8728cb113585857ff  outputs/sharpa/motion_test/06_middle_curl.png
acd73a9b99e9ac8c107b7580eadea5c4c59b6bcdbae1a503d810a3a495cd3a77  outputs/sharpa/motion_test/07_ring_curl.png
4d97e673fedb36a15682b4711d64f1bf92efce73004392febd3d3f1409c71db0  outputs/sharpa/motion_test/08_pinky_curl.png
a74c86cdb3e664e29b1460cc70956981a7143ce6f2dc4b68a9efa541b9ec8b1b  outputs/sharpa/motion_test/09_thumb_opposition.png
d301940a0a40ea8f95a26808993535bdcd577b09ef239b6f4f15d690e7dc385e  outputs/sharpa/motion_test/10_thumb_index_pinch.png
ffc57a8ccbd850511be361853ca2aa707acc1573e791d56e85a849e272d8d98e  outputs/sharpa/motion_test/calibration_notes.md
32ae3dee9fe08abcae7410acc271dc319fc9c7928e20130bdc121add978a53e6  outputs/sharpa/motion_test/joint_actuator_ranges.csv
03fd83182fcd4fa326c1363476cd1920d4077cd96e501186e45148a950b20f19  outputs/sharpa/motion_test/motion_report.json
07c0662c5695d6768876c588b5df19017f9beb3dd2adfb15286607713c8ac52f  outputs/sharpa/motion_test/motion_trace.npz
b537475be39c1ef8a23815e6b521ee9641642f016ae06c35c0e85ffb5503266c  outputs/sharpa/motion_test/open_close.mp4
549981607b8397cd299a4d0621e48fbef327764fa0eddc8d0c4dca7dc5287cbf  outputs/sharpa/panda_sharpa.xml
ba777ae327a6c6de14640842bf74ad0f91035e2a91fa59505124addbf122bd7b  outputs/sharpa/panda_sharpa_mounted_full.png
0a771e64e9b8301381cf51e8d96248355e02ecd0d503cf228c2f59a4f506815e  outputs/sharpa/panda_sharpa_mounted_palm.png
9a49a8d277feaaef9187cb966aac0e0212bf1eafcec17a230f999b7dde09b9c0  outputs/sharpa/panda_sharpa_mounted_side.png
6d0a65f31f3be256e82e31da0925e2050f26c86fe4bf72fb9be96c1bed0eeb63  outputs/sharpa/tactile_test/calibration_notes.md
78a4ac7118d6133c6df683dbd5221cd5b7d2aaf1f861d04c529e1976607c65ac  outputs/sharpa/tactile_test/five_finger_force_comparison.png
d3e23231167969122e1d6b047c554ee158619fc986e4bfdeac2e4310c9f7c641  outputs/sharpa/tactile_test/five_fixed.xml
c36c7b5d1a7f431cc899e5ee1c8563213f23385c44eb7244bafbdc767e2bb14d  outputs/sharpa/tactile_test/five_fixed_contacts.csv
6ded08baf4440603ececb3b39171cc3d6a648efbad7839d202a1314d65842a6f  outputs/sharpa/tactile_test/five_fixed_samples.csv
9111bcf2679ce2f660d326435d753168c04c777fe8aa3496f2edf2fb2f2ce961  outputs/sharpa/tactile_test/index_after_release.png
03ee59fb702b6b9229fbc5326aa3bf0e31581df5eaa67688fe4a8f4f63936911  outputs/sharpa/tactile_test/index_before_contact.png
fb2b20bf38af7bf0d19d0814ace66ed57190751ea2ef5ff3b571c46f1de15574  outputs/sharpa/tactile_test/index_calibration.log
5bd9e13751a272dc38fab4926672b34f2a9c572eafd04e03a62563ef5382e724  outputs/sharpa/tactile_test/index_during_contact.png
18a77892abe72b463394f06431c659284b272319b25782c05a1686b16c5cdc57  outputs/sharpa/tactile_test/index_dynamic.xml
75e1a0c32a7c7987c67623c013a940309676c02eb6b64fafc7d4fda010704c65  outputs/sharpa/tactile_test/index_dynamic_contacts.csv
d3fb055f0e02d45853ddafa3a7bfe6c05a9e1c10ea4a232d5db6f6983fe0668b  outputs/sharpa/tactile_test/index_dynamic_samples.csv
1afe7f9b71a46e456451abd5a8e28047854e4478b601e35ec71c241bbf1ca78a  outputs/sharpa/tactile_test/index_fixed.xml
bfad4bbe0bfbace8d85525f73ccc31b9ce74afe90f91b593556687232d352b93  outputs/sharpa/tactile_test/index_fixed_contacts.csv
d01936776bdfa5d1b83edfc3b66d35627775a252f7b456560adbecb75eeb976d  outputs/sharpa/tactile_test/index_fixed_samples.csv
738253adde8e9b1cb3affe47dc7d26ca3f4064a0a036295d80a762f903ced04a  outputs/sharpa/tactile_test/index_force_curve.png
14b7fa90496c09459859495e6c2d757136ac1b5c0006b4d57c221cee55c9cc27  outputs/sharpa/tactile_test/tactile_report.json
277919f7cd0b83b7165502cd110f2f5053cb6baf2e14d878f3ce9f3a82047afb  outputs/sharpa/tactile_test/tactile_test.log
80730b29ef318f70606f560c6b81b45e093d138c624d99a4ff97610ee67215e8  outputs/videos/grasp_roll_v2_dual_view.mp4
9ad5911131bbca46fc5cb67c9c13a61a0cb44f24258df09c4c87a1adb1118eae  outputs/videos/grasp_roll_v2_full_arm.mp4
ad68e5a573c2753f8e2ad20623e301680e45ee41f9c40d1991c5cae8dc2e66ff  pyproject.toml
739f3e5941d8d287495bb1fdd5f7cf1cbfaea87b0da8c2041f47df96a25664ab  scripts/sharpa/README.md
d02c19f6c4bc2d97ea93cd379a0eceaf53d01e2239e376e92d1cf8351c1bc386  scripts/sharpa/build_panda_sharpa.py
69070c8aceca975fa24d29b178d2345a3b272905d4684501e81a07c2955664de  scripts/sharpa/fruit_grasp/grasp_plan.json
438669f09ea7ce02baef3b73a44416fbf5cf13e35d536fc22888257d0c78aed5  scripts/sharpa/fruit_grasp/grasp_roll_v2.py
f7285249d752b7829124f8dbe5713b14a381206bdffbc53ed69c4413799290ef  scripts/sharpa/fruit_grasp/run_grasp.py
6476e4441c00cd56f01f2f57df14dc9a379b15e930ce8cefaeb6523413206173  scripts/sharpa/motion_test.py
ed893750b5006123ecaa11e3eea8ec681e9786bab9550b619df6e74966c8472e  scripts/sharpa/render_panda_sharpa.py
dabab568c23b66c8fbffb48ce51cf33916942c442975374219f0a97af495b5eb  scripts/sharpa/render_utils.py
75a14b6b578b1f2df1c2a16d4f29eac8cd5036b1de781bb9cc603641fabd9dce  scripts/sharpa/tactile_test/run_tactile.py
f0eee2ef772db34d9d696e992b1290203dab0fe4c50151ed284ea604f2cc18c6  scripts/sharpa/tactile_test/scene.py
efffdd4a710c07389c4c6942ace8bae091a437ba269518b5af95ab74f3f2366b  scripts/sharpa/test_panda_sharpa.py
```

正式组合所引用的全部网格按相对路径去重并排序。清单每行由 SHA256、两个空格、相对路径和换行符组成。以下指纹由 UTF-8 清单计算，配合 Menagerie 提交核对网格集。

```text
64acb811fafc19e0712442c553636990096130ac3718d48b9d72074582ebc70d  formal_assembly_mesh_manifest (113 paths)
```

## 附录 B · 实际工作树

包括空目录以及稀疏工作树中存在的所有文件。Menagerie 的 Git 元数据压缩显示为一行。本报告是此快照之后唯一新增的项目文件。

```text
04Fruit_Sorting/
├── .gitignore
├── README.md
├── assets/
│   ├── fixtures/
│   ├── fruits/
│   │   └── meshes/
│   ├── hands/
│   │   └── custom_5finger/
│   │       └── meshes/
│   ├── robots/
│   │   └── panda_5finger/
│   ├── scenes/
│   └── sensors/
├── configs/
│   ├── control/
│   ├── experiments/
│   ├── fruits/
│   ├── robots/
│   ├── sensors/
│   ├── simulation/
│   └── tasks/
├── data/
│   ├── annotations/
│   ├── processed/
│   ├── raw/
│   └── synthetic/
├── docs/
│   └── project_cleanup_audit.md
├── environment.yml
├── experiments/
│   ├── ablation/
│   ├── baseline/
│   └── tactile/
├── mujoco_menagerie/
│   ├── .git/ [112 个内部文件]
│   ├── .gitignore
│   ├── .pre-commit-config.yaml
│   ├── CHANGELOG.md
│   ├── CITATION.cff
│   ├── CONTRIBUTING.md
│   ├── CONTRIBUTORS.md
│   ├── FAQ.md
│   ├── LICENSE
│   ├── Makefile
│   ├── README.md
│   ├── build_registry.py
│   ├── catalog.py
│   ├── format_xml.py
│   ├── franka_emika_panda/
│   │   ├── CHANGELOG.md
│   │   ├── LICENSE
│   │   ├── README.md
│   │   ├── assets/
│   │   │   ├── finger_0.obj
│   │   │   ├── finger_1.obj
│   │   │   ├── hand.stl
│   │   │   ├── hand_0.obj
│   │   │   ├── hand_1.obj
│   │   │   ├── hand_2.obj
│   │   │   ├── hand_3.obj
│   │   │   ├── hand_4.obj
│   │   │   ├── link0.stl
│   │   │   ├── link0_0.obj
│   │   │   ├── link0_1.obj
│   │   │   ├── link0_10.obj
│   │   │   ├── link0_11.obj
│   │   │   ├── link0_2.obj
│   │   │   ├── link0_3.obj
│   │   │   ├── link0_4.obj
│   │   │   ├── link0_5.obj
│   │   │   ├── link0_7.obj
│   │   │   ├── link0_8.obj
│   │   │   ├── link0_9.obj
│   │   │   ├── link1.obj
│   │   │   ├── link1.stl
│   │   │   ├── link2.obj
│   │   │   ├── link2.stl
│   │   │   ├── link3.stl
│   │   │   ├── link3_0.obj
│   │   │   ├── link3_1.obj
│   │   │   ├── link3_2.obj
│   │   │   ├── link3_3.obj
│   │   │   ├── link4.stl
│   │   │   ├── link4_0.obj
│   │   │   ├── link4_1.obj
│   │   │   ├── link4_2.obj
│   │   │   ├── link4_3.obj
│   │   │   ├── link5_0.obj
│   │   │   ├── link5_1.obj
│   │   │   ├── link5_2.obj
│   │   │   ├── link5_collision_0.obj
│   │   │   ├── link5_collision_1.obj
│   │   │   ├── link5_collision_2.obj
│   │   │   ├── link6.stl
│   │   │   ├── link6_0.obj
│   │   │   ├── link6_1.obj
│   │   │   ├── link6_10.obj
│   │   │   ├── link6_11.obj
│   │   │   ├── link6_12.obj
│   │   │   ├── link6_13.obj
│   │   │   ├── link6_14.obj
│   │   │   ├── link6_15.obj
│   │   │   ├── link6_16.obj
│   │   │   ├── link6_2.obj
│   │   │   ├── link6_3.obj
│   │   │   ├── link6_4.obj
│   │   │   ├── link6_5.obj
│   │   │   ├── link6_6.obj
│   │   │   ├── link6_7.obj
│   │   │   ├── link6_8.obj
│   │   │   ├── link6_9.obj
│   │   │   ├── link7.stl
│   │   │   ├── link7_0.obj
│   │   │   ├── link7_1.obj
│   │   │   ├── link7_2.obj
│   │   │   ├── link7_3.obj
│   │   │   ├── link7_4.obj
│   │   │   ├── link7_5.obj
│   │   │   ├── link7_6.obj
│   │   │   └── link7_7.obj
│   │   ├── hand.xml
│   │   ├── mjx_hand.xml
│   │   ├── mjx_panda.xml
│   │   ├── mjx_panda_nohand.xml
│   │   ├── mjx_scene.xml
│   │   ├── mjx_single_cube.xml
│   │   ├── panda.png
│   │   ├── panda.xml
│   │   ├── panda_nohand.xml
│   │   └── scene.xml
│   ├── generate_gallery.py
│   ├── pyproject.toml
│   ├── regenerate_license.py
│   ├── sharpa_wave/
│   │   ├── CHANGELOG.md
│   │   ├── LICENSE
│   │   ├── README.md
│   │   ├── assets/
│   │   │   ├── left/
│   │   │   │   ├── DP_HB1_4F.STL
│   │   │   │   ├── DP_HB1_TH.STL
│   │   │   │   ├── DP_Visual_HB1_TH.STL
│   │   │   │   ├── DP_visual_HB1_4F.STL
│   │   │   │   ├── MCP_VL.STL
│   │   │   │   ├── elastomer_HB1_4F.STL
│   │   │   │   ├── elastomer_HB1_TH.STL
│   │   │   │   ├── finger_DP_merged.STL
│   │   │   │   ├── left_MCP_VL_visual.STL
│   │   │   │   ├── left_MP.STL
│   │   │   │   ├── left_MP_visual.STL
│   │   │   │   ├── left_PP.STL
│   │   │   │   ├── left_PP_visual.STL
│   │   │   │   ├── left_hand_C_MC.STL
│   │   │   │   ├── left_hand_C_MC_visual.STL
│   │   │   │   ├── left_pinky_MC.STL
│   │   │   │   ├── left_pinky_MC_visual.STL
│   │   │   │   ├── left_thumb_CMC_VL.STL
│   │   │   │   ├── left_thumb_MC.STL
│   │   │   │   ├── left_thumb_MCP_VL_visual.STL
│   │   │   │   ├── left_thumb_MC_visual.STL
│   │   │   │   ├── left_thumb_PP.STL
│   │   │   │   ├── left_thumb_PP_visual.STL
│   │   │   │   ├── palm/
│   │   │   │   │   ├── palm000.obj
│   │   │   │   │   ├── palm001.obj
│   │   │   │   │   ├── palm002.obj
│   │   │   │   │   ├── palm003.obj
│   │   │   │   │   ├── palm004.obj
│   │   │   │   │   ├── palm005.obj
│   │   │   │   │   ├── palm006.obj
│   │   │   │   │   ├── palm007.obj
│   │   │   │   │   ├── palm008.obj
│   │   │   │   │   ├── palm009.obj
│   │   │   │   │   ├── palm010.obj
│   │   │   │   │   ├── palm011.obj
│   │   │   │   │   ├── palm012.obj
│   │   │   │   │   ├── palm013.obj
│   │   │   │   │   ├── palm014.obj
│   │   │   │   │   ├── palm015.obj
│   │   │   │   │   ├── palm016.obj
│   │   │   │   │   ├── palm017.obj
│   │   │   │   │   ├── palm018.obj
│   │   │   │   │   ├── palm019.obj
│   │   │   │   │   ├── palm020.obj
│   │   │   │   │   ├── palm021.obj
│   │   │   │   │   ├── palm022.obj
│   │   │   │   │   ├── palm023.obj
│   │   │   │   │   ├── palm024.obj
│   │   │   │   │   ├── palm025.obj
│   │   │   │   │   ├── palm026.obj
│   │   │   │   │   ├── palm027.obj
│   │   │   │   │   ├── palm028.obj
│   │   │   │   │   ├── palm029.obj
│   │   │   │   │   ├── palm030.obj
│   │   │   │   │   └── palm031.obj
│   │   │   │   └── thumb_DP_merged.STL
│   │   │   └── right/
│   │   │       ├── DP_HB1_4F.STL
│   │   │       ├── DP_HB1_TH.STL
│   │   │       ├── DP_Visual_HB1_TH.STL
│   │   │       ├── DP_visual_HB1_4F.STL
│   │   │       ├── MCP_VL.STL
│   │   │       ├── elastomer_HB1_4F.STL
│   │   │       ├── elastomer_HB1_TH.STL
│   │   │       ├── finger_DP_merged.STL
│   │   │       ├── palm/
│   │   │       │   ├── palm000.obj
│   │   │       │   ├── palm001.obj
│   │   │       │   ├── palm002.obj
│   │   │       │   ├── palm003.obj
│   │   │       │   ├── palm004.obj
│   │   │       │   ├── palm005.obj
│   │   │       │   ├── palm006.obj
│   │   │       │   ├── palm007.obj
│   │   │       │   ├── palm008.obj
│   │   │       │   ├── palm009.obj
│   │   │       │   ├── palm010.obj
│   │   │       │   ├── palm011.obj
│   │   │       │   ├── palm012.obj
│   │   │       │   ├── palm013.obj
│   │   │       │   ├── palm014.obj
│   │   │       │   ├── palm015.obj
│   │   │       │   ├── palm016.obj
│   │   │       │   ├── palm017.obj
│   │   │       │   ├── palm018.obj
│   │   │       │   ├── palm019.obj
│   │   │       │   ├── palm020.obj
│   │   │       │   ├── palm021.obj
│   │   │       │   ├── palm022.obj
│   │   │       │   ├── palm023.obj
│   │   │       │   ├── palm024.obj
│   │   │       │   ├── palm025.obj
│   │   │       │   ├── palm026.obj
│   │   │       │   ├── palm027.obj
│   │   │       │   ├── palm028.obj
│   │   │       │   ├── palm029.obj
│   │   │       │   ├── palm030.obj
│   │   │       │   └── palm031.obj
│   │   │       ├── right_MCP_VL_visual.STL
│   │   │       ├── right_MP.STL
│   │   │       ├── right_MP_visual.STL
│   │   │       ├── right_PP.STL
│   │   │       ├── right_PP_visual.STL
│   │   │       ├── right_hand_C_MC.STL
│   │   │       ├── right_hand_C_MC_visual.STL
│   │   │       ├── right_pinky_MC.STL
│   │   │       ├── right_pinky_MC_visual.STL
│   │   │       ├── right_thumb_CMC_VL.STL
│   │   │       ├── right_thumb_MC.STL
│   │   │       ├── right_thumb_MCP_VL_visual.STL
│   │   │       ├── right_thumb_MC_visual.STL
│   │   │       ├── right_thumb_PP.STL
│   │   │       ├── right_thumb_PP_visual.STL
│   │   │       └── thumb_DP_merged.STL
│   │   ├── left_hand.xml
│   │   ├── make_right.py
│   │   ├── right_hand.xml
│   │   ├── scene_left.xml
│   │   ├── scene_right.xml
│   │   └── sharpa_wave.png
│   └── tutorial.ipynb
├── outputs/
│   ├── checkpoints/
│   ├── images/
│   ├── logs/
│   ├── metrics/
│   ├── runs/
│   ├── sharpa/
│   │   ├── fruit_grasp/
│   │   │   ├── adaptive/
│   │   │   │   ├── approach.png
│   │   │   │   ├── closing.png
│   │   │   │   ├── contacts.csv
│   │   │   │   ├── first_contact.png
│   │   │   │   ├── grasp.mp4
│   │   │   │   ├── grasp.xml
│   │   │   │   ├── grasp_curves.png
│   │   │   │   ├── hold.png
│   │   │   │   ├── lift.png
│   │   │   │   ├── place_settle.png
│   │   │   │   ├── release.png
│   │   │   │   ├── released_open.png
│   │   │   │   ├── report.json
│   │   │   │   └── samples.csv
│   │   │   ├── baseline/
│   │   │   │   ├── approach.png
│   │   │   │   ├── closing.png
│   │   │   │   ├── contacts.csv
│   │   │   │   ├── failure.png
│   │   │   │   ├── first_contact.png
│   │   │   │   ├── grasp.xml
│   │   │   │   ├── grasp_curves.png
│   │   │   │   ├── lift.png
│   │   │   │   ├── report.json
│   │   │   │   └── samples.csv
│   │   │   ├── comparison_report.json
│   │   │   ├── experiment_notes.md
│   │   │   ├── friction_065/
│   │   │   │   ├── approach.png
│   │   │   │   ├── closing.png
│   │   │   │   ├── contacts.csv
│   │   │   │   ├── failure.png
│   │   │   │   ├── first_contact.png
│   │   │   │   ├── grasp.xml
│   │   │   │   ├── grasp_curves.png
│   │   │   │   ├── report.json
│   │   │   │   └── samples.csv
│   │   │   ├── grasp_experiment.log
│   │   │   ├── mass_180g/
│   │   │   │   ├── approach.png
│   │   │   │   ├── closing.png
│   │   │   │   ├── contacts.csv
│   │   │   │   ├── first_contact.png
│   │   │   │   ├── grasp.xml
│   │   │   │   ├── grasp_curves.png
│   │   │   │   ├── hold.png
│   │   │   │   ├── lift.png
│   │   │   │   ├── place_settle.png
│   │   │   │   ├── release.png
│   │   │   │   ├── released_open.png
│   │   │   │   ├── report.json
│   │   │   │   └── samples.csv
│   │   │   ├── pilot_initial/
│   │   │   │   ├── report.json
│   │   │   │   └── trial.log
│   │   │   ├── pilot_mid_thumb/
│   │   │   │   ├── approach.png
│   │   │   │   ├── closing.png
│   │   │   │   ├── contacts.csv
│   │   │   │   ├── failure.png
│   │   │   │   ├── first_contact.png
│   │   │   │   ├── grasp.xml
│   │   │   │   ├── grasp_curves.png
│   │   │   │   ├── hold.png
│   │   │   │   ├── lift.png
│   │   │   │   ├── report.json
│   │   │   │   ├── samples.csv
│   │   │   │   └── trial.log
│   │   │   ├── pilot_wide_thumb/
│   │   │   │   ├── approach.png
│   │   │   │   ├── closing.png
│   │   │   │   ├── contacts.csv
│   │   │   │   ├── failure.png
│   │   │   │   ├── first_contact.png
│   │   │   │   ├── grasp.xml
│   │   │   │   ├── grasp_curves.png
│   │   │   │   ├── report.json
│   │   │   │   ├── samples.csv
│   │   │   │   └── trial.log
│   │   │   ├── ramped/
│   │   │   │   ├── approach.png
│   │   │   │   ├── closing.png
│   │   │   │   ├── contacts.csv
│   │   │   │   ├── first_contact.png
│   │   │   │   ├── grasp.xml
│   │   │   │   ├── grasp_curves.png
│   │   │   │   ├── hold.png
│   │   │   │   ├── lift.png
│   │   │   │   ├── place_settle.png
│   │   │   │   ├── release.png
│   │   │   │   ├── released_open.png
│   │   │   │   ├── report.json
│   │   │   │   └── samples.csv
│   │   │   ├── ramped_experiment.log
│   │   │   ├── ramped_report.json
│   │   │   ├── speed_130pct/
│   │   │   │   ├── approach.png
│   │   │   │   ├── closing.png
│   │   │   │   ├── contacts.csv
│   │   │   │   ├── first_contact.png
│   │   │   │   ├── grasp.xml
│   │   │   │   ├── grasp_curves.png
│   │   │   │   ├── hold.png
│   │   │   │   ├── lift.png
│   │   │   │   ├── place_settle.png
│   │   │   │   ├── release.png
│   │   │   │   ├── released_open.png
│   │   │   │   ├── report.json
│   │   │   │   └── samples.csv
│   │   │   └── verification.log
│   │   ├── fruit_grasp_v2/
│   │   │   ├── grasp.xml
│   │   │   ├── grasp_contact_force.csv
│   │   │   ├── grasp_contact_pairs.csv
│   │   │   ├── grasp_events.csv
│   │   │   ├── grasp_render.log
│   │   │   ├── grasp_trajectory.csv
│   │   │   ├── grasp_validation.md
│   │   │   ├── grasp_video_frames.csv
│   │   │   ├── pilot_clearance/
│   │   │   │   ├── grasp.xml
│   │   │   │   ├── grasp_contact_force.csv
│   │   │   │   ├── grasp_contact_pairs.csv
│   │   │   │   ├── grasp_events.csv
│   │   │   │   ├── grasp_trajectory.csv
│   │   │   │   └── grasp_validation.md
│   │   │   ├── pilot_initial/
│   │   │   │   ├── grasp.xml
│   │   │   │   ├── grasp_contact_force.csv
│   │   │   │   ├── grasp_events.csv
│   │   │   │   └── grasp_trajectory.csv
│   │   │   ├── pilot_margin/
│   │   │   │   ├── grasp.xml
│   │   │   │   ├── grasp_contact_force.csv
│   │   │   │   ├── grasp_contact_pairs.csv
│   │   │   │   ├── grasp_events.csv
│   │   │   │   ├── grasp_trajectory.csv
│   │   │   │   └── grasp_validation.md
│   │   │   ├── pilot_margin2/
│   │   │   │   ├── grasp.xml
│   │   │   │   ├── grasp_contact_force.csv
│   │   │   │   ├── grasp_contact_pairs.csv
│   │   │   │   ├── grasp_events.csv
│   │   │   │   ├── grasp_trajectory.csv
│   │   │   │   └── grasp_validation.md
│   │   │   ├── pilot_margin3/
│   │   │   │   ├── grasp.xml
│   │   │   │   ├── grasp_contact_force.csv
│   │   │   │   ├── grasp_contact_pairs.csv
│   │   │   │   ├── grasp_events.csv
│   │   │   │   ├── grasp_trajectory.csv
│   │   │   │   └── grasp_validation.md
│   │   │   ├── pilot_probe/
│   │   │   │   ├── grasp.xml
│   │   │   │   ├── grasp_contact_force.csv
│   │   │   │   ├── grasp_contact_pairs.csv
│   │   │   │   ├── grasp_events.csv
│   │   │   │   └── grasp_trajectory.csv
│   │   │   ├── pilot_ringlow/
│   │   │   │   ├── grasp.xml
│   │   │   │   ├── grasp_contact_force.csv
│   │   │   │   ├── grasp_contact_pairs.csv
│   │   │   │   ├── grasp_events.csv
│   │   │   │   └── grasp_trajectory.csv
│   │   │   ├── pilot_seat/
│   │   │   │   ├── grasp.xml
│   │   │   │   ├── grasp_contact_force.csv
│   │   │   │   ├── grasp_contact_pairs.csv
│   │   │   │   ├── grasp_events.csv
│   │   │   │   └── grasp_trajectory.csv
│   │   │   ├── pilot_soft_limit/
│   │   │   │   ├── grasp.xml
│   │   │   │   ├── grasp_contact_force.csv
│   │   │   │   ├── grasp_contact_pairs.csv
│   │   │   │   ├── grasp_events.csv
│   │   │   │   ├── grasp_render.log
│   │   │   │   ├── grasp_trajectory.csv
│   │   │   │   ├── grasp_validation.md
│   │   │   │   └── grasp_video_frames.csv
│   │   │   ├── pilot_spread/
│   │   │   │   ├── grasp.xml
│   │   │   │   ├── grasp_contact_force.csv
│   │   │   │   ├── grasp_contact_pairs.csv
│   │   │   │   ├── grasp_events.csv
│   │   │   │   └── grasp_trajectory.csv
│   │   │   ├── pilot_spreadlow/
│   │   │   │   ├── grasp.xml
│   │   │   │   ├── grasp_contact_force.csv
│   │   │   │   ├── grasp_contact_pairs.csv
│   │   │   │   ├── grasp_events.csv
│   │   │   │   └── grasp_trajectory.csv
│   │   │   ├── pilot_thumb/
│   │   │   │   ├── grasp.xml
│   │   │   │   ├── grasp_contact_force.csv
│   │   │   │   ├── grasp_contact_pairs.csv
│   │   │   │   ├── grasp_events.csv
│   │   │   │   └── grasp_trajectory.csv
│   │   │   ├── pilot_wrap/
│   │   │   │   ├── grasp.xml
│   │   │   │   ├── grasp_contact_force.csv
│   │   │   │   ├── grasp_contact_pairs.csv
│   │   │   │   ├── grasp_events.csv
│   │   │   │   └── grasp_trajectory.csv
│   │   │   ├── pilot_yminus/
│   │   │   │   ├── grasp.xml
│   │   │   │   ├── grasp_contact_force.csv
│   │   │   │   ├── grasp_contact_pairs.csv
│   │   │   │   ├── grasp_events.csv
│   │   │   │   └── grasp_trajectory.csv
│   │   │   └── pilot_yplus/
│   │   │       ├── grasp.xml
│   │   │       ├── grasp_contact_force.csv
│   │   │       ├── grasp_contact_pairs.csv
│   │   │       ├── grasp_events.csv
│   │   │       └── grasp_trajectory.csv
│   │   ├── motion_test/
│   │   │   ├── 01_open.png
│   │   │   ├── 02_half_fist.png
│   │   │   ├── 03_fist.png
│   │   │   ├── 04_reopened.png
│   │   │   ├── 05_index_curl.png
│   │   │   ├── 06_middle_curl.png
│   │   │   ├── 07_ring_curl.png
│   │   │   ├── 08_pinky_curl.png
│   │   │   ├── 09_thumb_opposition.png
│   │   │   ├── 10_thumb_index_pinch.png
│   │   │   ├── calibration_notes.md
│   │   │   ├── joint_actuator_ranges.csv
│   │   │   ├── motion_report.json
│   │   │   ├── motion_trace.npz
│   │   │   └── open_close.mp4
│   │   ├── panda_sharpa.xml
│   │   ├── panda_sharpa_mounted_full.png
│   │   ├── panda_sharpa_mounted_palm.png
│   │   ├── panda_sharpa_mounted_side.png
│   │   └── tactile_test/
│   │       ├── calibration_notes.md
│   │       ├── five_finger_force_comparison.png
│   │       ├── five_fixed.xml
│   │       ├── five_fixed_contacts.csv
│   │       ├── five_fixed_samples.csv
│   │       ├── index_after_release.png
│   │       ├── index_before_contact.png
│   │       ├── index_calibration.log
│   │       ├── index_during_contact.png
│   │       ├── index_dynamic.xml
│   │       ├── index_dynamic_contacts.csv
│   │       ├── index_dynamic_samples.csv
│   │       ├── index_fixed.xml
│   │       ├── index_fixed_contacts.csv
│   │       ├── index_fixed_samples.csv
│   │       ├── index_force_curve.png
│   │       ├── tactile_report.json
│   │       └── tactile_test.log
│   └── videos/
│       ├── grasp_roll_v2_dual_view.mp4
│       └── grasp_roll_v2_full_arm.mp4
├── pyproject.toml
├── scripts/
│   └── sharpa/
│       ├── README.md
│       ├── __pycache__/
│       │   ├── build_panda_sharpa.cpython-311.pyc
│       │   ├── motion_test.cpython-311.pyc
│       │   └── render_utils.cpython-311.pyc
│       ├── build_panda_sharpa.py
│       ├── fruit_grasp/
│       │   ├── __pycache__/
│       │   │   ├── grasp_roll_v2.cpython-311.pyc
│       │   │   └── run_grasp.cpython-311.pyc
│       │   ├── grasp_plan.json
│       │   ├── grasp_roll_v2.py
│       │   └── run_grasp.py
│       ├── motion_test.py
│       ├── render_panda_sharpa.py
│       ├── render_utils.py
│       ├── tactile_test/
│       │   ├── __pycache__/
│       │   │   ├── run_tactile.cpython-311.pyc
│       │   │   └── scene.cpython-311.pyc
│       │   ├── run_tactile.py
│       │   └── scene.py
│       └── test_panda_sharpa.py
├── src/
│   └── fruit_sorting/
│       ├── __init__.py
│       ├── __pycache__/
│       │   └── __init__.cpython-313.pyc
│       ├── control/
│       │   └── __init__.py
│       ├── core/
│       │   └── __init__.py
│       ├── evaluation/
│       │   ├── __init__.py
│       │   └── __pycache__/
│       │       └── __init__.cpython-313.pyc
│       ├── perception/
│       │   └── __init__.py
│       ├── planning/
│       │   └── __init__.py
│       ├── robots/
│       │   └── __init__.py
│       ├── sensing/
│       │   └── __init__.py
│       ├── simulation/
│       │   ├── __init__.py
│       │   └── __pycache__/
│       │       └── __init__.cpython-313.pyc
│       ├── tasks/
│       │   └── __init__.py
│       └── utils/
│           └── __init__.py
└── tests/
    ├── integration/
    ├── smoke/
    └── unit/
```
