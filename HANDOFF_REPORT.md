# 工程交付验收报告

验收日期为 2026-12-01，时区为 Asia/Shanghai。交付入口为 [快速开始](README_QUICKSTART.md) 和 [Compose 配置](compose.yaml)。

## Git 与交付地址

- 分支为 `feat/adaptive-multifinger-grasp`，起始提交为 `f909db166564e520b4035d9a91b2ddfb6732fb22`。独立目录验收的代码快照为 `2e243eff61a429939f7e492f8eaedece40207c6e`。
- 交付提交以 `DELIVERY_COMMIT.txt` 为准。在交付 bundle 克隆中执行 `git rev-parse HEAD` 可核对完整 SHA。验收快照与交付提交的行为差异为零，交付提交增加本报告。
- 当前项目没有配置 Git 远程。可用源码入口为私有交接文件 `04Fruit_Sorting.bundle`。
- 可用镜像为通过 `docker load` 恢复的 `lunaforge/fruit-sorting:env-v1`。镜像 ID 为 `sha256:ae306d3d4d25a49cdf235d7ccd5b353d44b7dafaa76e03697196f733aac942b6`，平台为 `linux/amd64`。Docker Hub 匿名查询返回访问拒绝，本次交付使用离线档案。
- 源码、模型和镜像文件放在工作区 `outputs/handoff-2026-12-01/`。交接包的校验清单为 `SHA256SUMS`。

## 资源与可移植性

| 资源 | 获取或生成方式 |
| --- | --- |
| Python 源码、配置、声明的静态纹理、CC0 扫描 001 | 直接来自 Git。扫描 001 的三个运行时文件以各自 SHA256 保持字节一致 |
| Panda、Sharpa Wave XML 和网格 | Menagerie 固定提交 `370c43965323c0944b433b202aac5058b5f907a9`。交接包中的两个模型目录含 201 个与该 Git 树 Blob ID 逐个比对过的文件和 Apache 2.0 许可证 |
| 003/004 原版 GLB | 用官方匿名下载链接恢复。大小与 SHA256 不匹配会停止，已保存的转换结果同样校验。受限原版和可提取的转换网格留在各自机器 |
| Panda–Sharpa 组合模型、Day 6 校准场景及木纹 | 在 `outputs/` 重新生成。参考 XML 与历史参考名义场景在相对路径前缀归一化后无差异，三张木纹 PNG 逐字节一致 |
| 历史轨迹、旧视频、输出表格及 Day 7–9/GWGP 的归档输入 | 由相应历史复现协议另行恢复。标准 Day 6 不读取这些归档 |

| 文件 | 字节数 | SHA256 |
| --- | ---: | --- |
| `mujoco-menagerie-panda-sharpa-370c439.tar.gz` | 15,127,256 | `8c445e0b8336ec3004afe1d47c735a3ca8f69a52cb5ef2553aa43d0034df72bd` |
| `fruit-sorting-env-v1-linux-amd64.tar.gz` | 508,111,939 | `1ab3b6ba2a2e9eb276940717540ddbb7e4737a808981a394f65e58750f05ae63` |
| 官方 003 `gltf_c7a9751b-54e2-41af-9a81-9969eb15970b.glb` | 582,220 | `300534eb39d0b429ca955f5aeca5e3607c59c2d9c88ca9feb67480805dc9279c` |
| 官方 004 `gltf_319115d4-6618-4a24-b4e5-fa2ca2d61e92.glb` | 231,076 | `04385049daaa82b48cde3f1d5b626a7694e04648c73b4dd6470a4b47812b655b` |

003/004 发布元数据含六个转换后的 OBJ/PNG 校验值。Git、Docker 构建上下文和离线镜像档案均排除受限扫描。模型对齐、力限、安全保护和验收指标沿用现有逻辑。[扫描来源、许可和校验](assets/fruits/mango/real_scans/README.md)

## 问题修复

- Day 6 由 Git 中的工位配置生成参考场景，运行时验证 MJCF 引用。以前依赖的历史试次场景从启动链路移除。
- Python 和 Bash 运行脚本优先使用 PATH 查找 Python、FFmpeg 和 FFprobe，保留参数和环境变量覆盖。相对资源按项目根定位。历史报告保留当时记录的路径。
- Compose 和 Dev Container 共用固定镜像与 `/workspace`。Compose 自动以检出目录所有者身份写结果。物理实验、视频和独立校验各自保留带编号的输出。
- Docker 构建上下文实测排除了 `assets/downloads/`、受限转换网格和历史输出。用 `core.autocrlf=true` 克隆验证了入口脚本仍使用 LF，扫描 001 的三项哈希均匹配。

## 独立环境验收

验收环境是 Ubuntu 20.04.6 x86_64、Docker Engine 28.1.1 和 Compose v2.35.1。新目录从 Git bundle 克隆，只加入校验过的官方模型包，并从离线镜像档案导入运行环境。开始时没有 `outputs/`、003/004 转换文件或官方 GLB 缓存。容器仅挂载此副本到 `/workspace`。现场服务器对外访问依赖宿主机回环代理，首次官方扫描下载用 Compose 声明的主机网络选项通过代理完成。

| 项目 | 实测结果 |
| --- | --- |
| Compose 启动 | Python 3.11.18、MuJoCo 3.3.7、OpenCV 4.12.0、SciPy 1.17.0。通过 CPU OSMesa 离屏渲染、`pip check` 和 PATH 媒体工具验证。FFmpeg 支持 libx264 |
| 资源恢复与核验 | 官方 003/004 的原始 SHA256 和六个运行时 SHA256 通过。独立断网容器的 `assets --check` 通过。另用官方 GLB 文件验证了断网恢复，损坏文件被拒绝 |
| 模型加载 | 7 个机械臂关节、22 个手关节以及 29 个执行器。模型集成校验 3 项通过 |
| 全量 pytest | 128 项通过 |
| 橙子 RGB-D 抓取 | `metrics.json` 中 `passed=true`，搬运和放置均通过，10,348 个物理采样 |
| 默认 Day 6 | RGB-D 识别 3 个目标，成功分拣 2 个，1 个转人工复核，异常碰撞及重试均为 0。物理时钟为 63.618 秒、31,810 个采样。恢复资源后的常规网桥重复运行也通过，并创建新试次 |
| Day 6 视频与独立结果校验 | 断网容器生成 1280×720、15 FPS、956 帧的 MP4。逐帧清单、物理轨迹及触觉状态匹配，独立 `verify --require-video` 返回 `passed=true`，FFmpeg 完整解码无错误 |
| 宿主机输出持久化 | `--rm` 容器退出后，从宿主机读取两组试次的 JSON，文件 UID/GID 与检出目录一致 |
| VS Code 调试 | Dev Containers CLI 0.91.0 实际启动，`fruit` 用户 UID 与宿主机一致。debugpy 1.8.22 按 launch 配置启动后命中子进程 `multifruit_grasp.py:373` 的断点 |

初次验收生成的运行日志、指标 JSON、独立校验和回放放在交接目录的 `verification/` 下。

## 尚待验证或依赖外部条件

- Windows Docker Desktop/WSL2 的图形界面启动和 F5 操作未在实体 Windows 主机执行。Linux 已验证 Compose 开发容器和 debugpy 断点协议。
- 首次获取 003/004 依赖官方资产服务或用户从官方取得的固定版本 GLB。如果服务不可达，可按快速开始中的离线校验方式恢复。受限扫描不随交接包传播。
- Git 远程地址和匿名可访问的 Docker Hub 发布标签均未确认。团队现可通过本地私有 bundle 和镜像档案复现。

## 本次修改的文件

- `.devcontainer/devcontainer.json`
- `.dockerignore`
- `.gitattributes`
- `.gitignore`
- `.vscode/launch.json`
- `HANDOFF_REPORT.md`
- `README.md`
- `README_QUICKSTART.md`
- `assets/fruits/mango/real_scans/.gitignore`
- `assets/fruits/mango/real_scans/README.md`
- `compose.yaml`
- `configs/fruits/mango/day6_continuous.json`
- `configs/fruits/mango/day6_continuous_shifted.json`
- `docs/DOCKER.md`
- `environment.yml`
- `scripts/fruit_sorting_run.py`
- `scripts/prepare_day6.py`
- `scripts/sharpa/fruit_grasp/day3_hold.py`
- `scripts/sharpa/fruit_grasp/day3_report.py`
- `scripts/sharpa/fruit_grasp/grasp_approach_scene.py`
- `scripts/sharpa/fruit_grasp/grasp_humanlike.py`
- `scripts/sharpa/fruit_grasp/humanlike_video.py`
- `scripts/sharpa/fruit_grasp/refined_analysis.py`
- `scripts/sharpa/fruit_grasp/refined_video.py`
- `scripts/sharpa/fruit_grasp/test_media_tools.py`
- `scripts/sharpa/fruit_grasp/verify_approach_scene.py`
- `scripts/sharpa/fruit_grasp/verify_day3.py`
- `scripts/sharpa/fruit_grasp/verify_humanlike.py`
- `scripts/sharpa/fruit_grasp/verify_refined.py`
- `scripts/sharpa/fruit_grasp/verify_workbench_presentation.py`
- `scripts/sharpa/fruit_grasp/workbench_presentation.py`
- `scripts/sharpa/mango/competition_showcase.py`
- `scripts/sharpa/mango/continuous_replay.py`
- `scripts/sharpa/mango/day8_video.py`
- `scripts/sharpa/mango/day9_video.py`
- `scripts/sharpa/mango/reproduce_adaptive_grasp.sh`
- `scripts/sharpa/mango/reproduce_competition_showcase.sh`
- `scripts/sharpa/mango/reproduce_day7.sh`
- `scripts/sharpa/mango/reproduce_day8.sh`
- `scripts/sharpa/mango/reproduce_day9.sh`
- `scripts/sharpa/mango/verify_competition_showcase.py`
- `scripts/sharpa/mango/verify_continuous_sorting.py`
- `tests/test_day6_resources.py`
- `tests/test_delivery_run.py`
