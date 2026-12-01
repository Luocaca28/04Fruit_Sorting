# 水果分拣系统快速开始

本项目在 MuJoCo 中运行 Franka Panda 与 Sharpa Wave 左手。默认 Day 6 场景从 RGB-D 图像识别芒果，执行抓取规划、五指触觉闭环、搬运与分箱，并记录拒收、人工复核和失败原因。

## 环境要求

- **Ubuntu**：64 位 x86 Ubuntu 22.04 LTS 或 24.04 LTS，安装 Docker Engine、Compose v2 和 Git。[Docker 官方安装说明](https://docs.docker.com/engine/install/ubuntu/)
- **Windows**：使用受 Docker Desktop 支持的 64 位 Windows、WSL 2 和 Docker Desktop 的 Linux 容器。Docker 的 x86_64 WSL 后端要求 WSL 2.1.5 或更新、8 GB 内存和已启用硬件虚拟化。打开 Ubuntu 的 WSL 集成，在 WSL 的 Linux 文件系统内解包、克隆和运行以下命令。[Docker Desktop 官方要求](https://docs.docker.com/desktop/setup/install/windows-install/)
- 项目运行镜像为 `linux/amd64`，使用 CPU 和 OSMesa 离屏渲染。Python、MuJoCo、OpenCV、FFmpeg 与 FFprobe 已包含于镜像。请为镜像、模型和实验输出预留至少 5 GB 可用空间。

## 获取项目与镜像

从项目负责人处取得私有交接目录，将以下文件放在同一个目录。`SHA256SUMS` 用于核对交接包，`DELIVERY_COMMIT.txt` 记录源码提交。

- `04Fruit_Sorting.bundle`：Git 源码和分支历史。
- `mujoco-menagerie-panda-sharpa-370c439.tar.gz`：固定版本的 Panda 与 Sharpa 模型及许可证。
- `fruit-sorting-env-v1-linux-amd64.tar.gz`：已验证的运行与开发环境镜像。
- `SHA256SUMS`、`DELIVERY_COMMIT.txt`。

从交接目录执行以下命令。

```bash
sha256sum -c SHA256SUMS
git clone -b feat/adaptive-multifinger-grasp ./04Fruit_Sorting.bundle 04Fruit_Sorting
tar -xzf mujoco-menagerie-panda-sharpa-370c439.tar.gz -C 04Fruit_Sorting
docker load -i fruit-sorting-env-v1-linux-amd64.tar.gz
cd 04Fruit_Sorting
git rev-parse HEAD
docker compose version
```

核对 `git rev-parse HEAD` 与 `DELIVERY_COMMIT.txt`。若已通过获授权的 Git 服务取得同一提交，可使用交接模型包，或在仓库根执行 `git submodule update --init -- mujoco_menagerie` 获取官方固定版本。

拥有 GitHub 和 Docker Hub 仓库访问权限的队友，也可在有网络的 Linux 或 WSL 终端克隆源码，用自己的 Docker Hub 账号登录并拉取已发布的 `env-v1` 镜像。

```bash
git clone -b feat/adaptive-multifinger-grasp git@github.com:Luocaca28/04Fruit_Sorting.git 04Fruit_Sorting
cd 04Fruit_Sorting
git submodule update --init -- mujoco_menagerie
docker login
docker pull --platform linux/amd64 lunaforge/fruit-sorting:env-v1
```

## 一键运行

```bash
docker compose run --rm fruit-sorting
```

首次运行会构建组合模型，从 Blendkit 官方站点获取扫描 003/004 的原始 GLB，核对原始和转换资产的 SHA256，再生成校准场景。后续运行使用已校验的本地资源。扫描按源许可在各自机器恢复。[扫描来源和许可](assets/fruits/mango/real_scans/README.md)

## 其他运行模式

在 `04Fruit_Sorting` 根目录执行所需命令。

| 用途 | 命令 |
| --- | --- |
| 恢复 Day 6 资源 | `docker compose run --rm fruit-sorting assets` |
| 校验已恢复资源 | `docker compose run --rm fruit-sorting assets --check` |
| 检查 Python、渲染、媒体工具和组合模型 | `docker compose run --rm fruit-sorting model` |
| 运行全量 pytest | `docker compose run --rm fruit-sorting test` |
| 运行橙子 RGB-D 抓取 | `docker compose run --rm fruit-sorting orange` |
| 显式运行 Day 6 | `docker compose run --rm fruit-sorting mango` |
| 为最近一次 Day 6 生成视频并独立校验 | `docker compose run --rm fruit-sorting video` |
| 独立校验最近一次 Day 6 | `docker compose run --rm fruit-sorting verify` |
| 校验最近一次 Day 6 及视频 | `docker compose run --rm fruit-sorting verify --require-video` |

针对指定批次，可把运行时打印的 `RESULT=` 路径作为 `video` 或 `verify` 的 `--trial` 参数。视频默认 15 FPS，也可传入 `--fps`。

## 输出位置

每次实验都会在 `outputs/runs/<模式>-<UTC 时间>-<随机后缀>/trial/` 写入结果。橙子使用 `metrics.json`。芒果使用 `summary.json`、`vision_decisions.json`、`events.csv`、`telemetry.csv` 和 `physics.npz`。视频模式打印 `REPLAY=`，并在该目录保存 `continuous_sorting.mp4`、逐帧清单和 `verification.json`。每次生成视频或独立校验都会分配独立子目录。

## VS Code 开发与调试

在 Windows 上先从 VS Code 连接 WSL。打开 `04Fruit_Sorting` 根目录并安装 Dev Containers 扩展，执行 **Dev Containers: Reopen in Container**。开发容器共用 Compose 的镜像、挂载位置和模型初始化入口。Python 和 Python Debugger 扩展由 Dev Container 配置安装。

在「运行和调试」选择 Day 6 或橙子配置，按 **F5**。可在 `scripts/sharpa/mango/continuous_sorting.py` 的 `Episode.run` 或 `src/fruit_sorting/` 的视觉和控制模块设置断点。实验在 Python 子进程执行，调试配置启用了子进程跟踪。

## 常见故障

- **镜像拉取被拒绝**。确认 Docker Hub 账号已获私有仓库的访问权限。离线时从交接目录运行 `docker load -i fruit-sorting-env-v1-linux-amd64.tar.gz`，再用 `docker image inspect lunaforge/fruit-sorting:env-v1` 检查标签。
- **模型缺失**。核对交接包 SHA256，从父目录重新执行模型包的解压命令，确保 XML 和网格位于 `04Fruit_Sorting/mujoco_menagerie/`。
- **扫描下载或校验失败**。检查容器联网和官方资产可用性。若 Ubuntu 的代理只监听宿主机回环地址，可运行 `FRUIT_SORTING_NETWORK_MODE=host docker compose run --rm fruit-sorting assets`。如果已有通过官方渠道取得的固定版本 003/004 GLB，把它们按元数据中的原文件名放到 `assets/downloads/`，再运行 `docker compose run --rm fruit-sorting assets --downloads assets/downloads`。校验错误时保留日志，依据 `metadata.json` 核对文件版本。
- **输出目录不可写**。在 Ubuntu 或 WSL 的 Linux 文件系统中使用自己的普通账号克隆项目。默认入口以工作区所有者身份写入结果。已有的共享目录需授予项目所有者写权限。
- **视频生成耗时**。视频根据完整物理轨迹离屏重渲染，可另外运行 `verify` 先校验指标。缺少视频时，`verify --require-video` 会返回错误。
