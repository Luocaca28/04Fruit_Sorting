# 水果分拣系统的团队开发与发布

GitHub 私有仓库保存项目源码、分支历史和可分发的模型。Docker Hub 的 `lunaforge/fruit-sorting` 用于分发开发环境。公开标签 `env-v1` 和 `env-latest` 只发布 `env` 阶段。完整的 `release` 阶段用于本地复现实验。

| 构建目标 | 用途 | 内容 |
| --- | --- | --- |
| `env`（默认） | 在 Linux、Windows Docker Desktop 或 VS Code 内开发 | Python 3.11、MuJoCo 3.3.7、OSMesa CPU 渲染、OpenCV Headless、NumPy、SciPy、trimesh、Pytest、Git/SSH 和 FFmpeg |
| `release` | 本地生成可独立运行的项目镜像 | `env` 的运行依赖、项目源码与配置、测试、可分发模型和预生成的 Panda–Sharpa 组合 XML |

两种镜像均构建为 `linux/amd64`。离屏运行使用 OSMesa，无需显示器、X11 或 GPU。依赖版本由 `requirements-docker.txt` 锁定。

## 1. 首次恢复项目

请先接受 GitHub 私有仓库邀请，并将 SSH 公钥配置到自己的 GitHub 账号。在 Bash 或 Windows 的 WSL 终端执行以下命令。输入发布者提供的私有仓库 SSH 地址。

```bash
read -r -p 'GitHub 私有仓库的 SSH URL: ' repo
git clone -c core.autocrlf=false "$repo" 04Fruit_Sorting
cd 04Fruit_Sorting
git switch feat/adaptive-multifinger-grasp
git submodule update --init -- mujoco_menagerie
git submodule status -- mujoco_menagerie
```

只需要 Panda 和 Sharpa Wave 两个模型目录时，可按项目复现指南稀疏下载。当前父项目固定的 Menagerie 提交为 `370c43965323c0944b433b202aac5058b5f907a9`。Git 不携带实验输出，按第 7 节恢复需要的参考数据。 [模型稀疏检出](REPRODUCIBILITY.md)

公开环境镜像发布后，在项目根运行：

```bash
image=lunaforge/fruit-sorting:env-v1
docker pull --platform linux/amd64 "$image"
docker run --rm --network none "$image" python -m pip check
```

团队复现实验时记录 `docker image inspect "$image" --format '{{json .RepoDigests}}'` 返回的仓库 Digest。保持版本标签和对应 Git 提交一致。

## 2. 启动开发容器和 VS Code

Linux 与 WSL 在各自克隆的项目根执行。容器的 `/workspace` 对应宿主机仓库，`/workspace/outputs` 对应本次会话专用的宿主机结果目录。原实验结果保留在宿主机的 `outputs/`。

```bash
image=lunaforge/fruit-sorting:env-v1
mkdir -p outputs
results=$(mktemp -d "$PWD/outputs/docker-dev.XXXXXX")
docker run --rm -it --init --platform linux/amd64 \
  --user "$(id -u):$(id -g)" -e HOME=/tmp \
  --mount "type=bind,src=$PWD,dst=/workspace" \
  --mount "type=bind,src=$results,dst=/workspace/outputs" \
  "$image" bash
```

在容器里运行。退出后可在 `$results` 查看结果。

```bash
python scripts/sharpa/build_panda_sharpa.py
python -m pytest -q -p no:cacheprovider tests scripts/sharpa
python scripts/sharpa/fruit_grasp/multifruit_grasp.py \
  --fruit orange --mode vision --output outputs/orange-rgbd
python scripts/sharpa/tactile_test/run_tactile.py
```

VS Code 中打开各自的克隆目录，安装 **Dev Containers** 扩展，运行 **Dev Containers: Reopen in Container**。配置会绑定当前仓库到 `/workspace`，使用镜像中的 `fruit` 用户并在 Linux 上匹配宿主机 UID/GID。首次启动会在模型 XML 缺失时重新生成。Windows 推荐从 WSL 的 Linux 文件系统打开仓库。更换环境标签后执行 **Dev Containers: Rebuild Container**。 [VS Code 开发容器](https://code.visualstudio.com/docs/devcontainers/create-dev-container)

## 3. Git 分支协同

每个成员用独立分支开发，推送后提交 PR。当前研发基线为 `feat/adaptive-multifinger-grasp`。团队共同审阅源码、配置和测试证据，再按仓库规则决定是否合入目标分支。

```bash
git fetch origin
read -r -p '个人开发分支名: ' branch
git switch -c "$branch" origin/feat/adaptive-multifinger-grasp
# 编辑后先确认 git status，再按文件暂存。
git diff --cached --check
git push -u origin HEAD
```

已有共享分支更新用 `git pull --ff-only`。出现分叉时先检查 `git log --left-right --oneline HEAD...@{upstream}`，并与分支维护者明确合并方案。项目配置、测试代码、轻量模型和复现文档进入私有仓库。大型测量数据、视频、缓存、模型下载归档和个人凭据留在授权存储中。

## 4. 更新和发布公开环境

修改环境依赖后，从项目根在 Bash 或 WSL 构建。临时构建目录只包含 Dockerfile 和公开的依赖清单。使用新版本标签先测试，确认可用后更新 `env-latest`，随后在团队分支更新 `.devcontainer/devcontainer.json`。

```bash
set -e
context=$(mktemp -d)
cp Dockerfile requirements-docker.txt "$context/"
image=lunaforge/fruit-sorting:env-v1
docker buildx build --target env --load --platform linux/amd64 -t "$image" "$context"
test "$(docker image inspect "$image" --format '{{index .Config.Labels "io.fruit-sorting.target"}}')" = env
docker run --rm --network none "$image" python -m pip check
docker tag "$image" lunaforge/fruit-sorting:env-latest
```

发布者确认目标为 `env`，在终端完成 `docker login -u lunaforge`，并在提示中输入有写权限的 Docker Hub 访问令牌。个人令牌只经终端或凭据管理器交给客户端。用远程清单和拉取测试验证两个标签。 [Docker 登录](https://docs.docker.com/reference/cli/docker/login/) · [Docker Hub 访问令牌](https://docs.docker.com/security/access-tokens/personal-access-tokens/)

```bash
set -e
test "$(docker image inspect lunaforge/fruit-sorting:env-v1 --format '{{index .Config.Labels "io.fruit-sorting.target"}}')" = env
test "$(docker image inspect lunaforge/fruit-sorting:env-v1 --format '{{.Id}}')" = \
     "$(docker image inspect lunaforge/fruit-sorting:env-latest --format '{{.Id}}')"
docker push lunaforge/fruit-sorting:env-v1
docker push lunaforge/fruit-sorting:env-latest
docker buildx imagetools inspect lunaforge/fruit-sorting:env-v1
docker buildx imagetools inspect lunaforge/fruit-sorting:env-latest
docker pull --platform linux/amd64 lunaforge/fruit-sorting:env-v1
```

### Windows Docker Desktop 中转

当服务器 Docker daemon 的 DNS 或代理不可用时，将已审计的 `fruit-sorting-env.tar.gz` 和 `env-archive.sha256` 拷到 Windows。自行导出时用 `docker save lunaforge/fruit-sorting:env-v1 lunaforge/fruit-sorting:env-latest | gzip > fruit-sorting-env.tar.gz` 保留两个标签。启动 Docker Desktop 的 Linux 容器，在 PowerShell 中执行：

```powershell
Get-FileHash .\fruit-sorting-env.tar.gz -Algorithm SHA256
docker load -i .\fruit-sorting-env.tar.gz
$target = docker image inspect lunaforge/fruit-sorting:env-v1 --format '{{index .Config.Labels "io.fruit-sorting.target"}}'
$versionId = docker image inspect lunaforge/fruit-sorting:env-v1 --format '{{.Id}}'
$latestId = docker image inspect lunaforge/fruit-sorting:env-latest --format '{{.Id}}'
if ($target -ne 'env' -or $versionId -ne $latestId) { throw '镜像标签核验失败' }
docker login -u lunaforge
docker push lunaforge/fruit-sorting:env-v1
docker push lunaforge/fruit-sorting:env-latest
docker pull lunaforge/fruit-sorting:env-v1
```

也可把仅含 Dockerfile 和依赖清单的环境构建上下文交给 Windows，在 WSL 执行本节的构建命令。终端代理和 Docker daemon 代理各自生效。服务器原有反向端口可用 `curl -x http://127.0.0.1:17890 -I https://registry-1.docker.io/v2/` 检查，Registry 返回 401 说明代理已接通并要求认证。镜像离线导入可继续用于本地开发。

## 5. 构建本地完整镜像

在已初始化子模块的项目根执行。完整镜像使用本地标签，通过只读挂载或授权存储共享所需历史数据。

```bash
set -e
revision=$(git rev-parse HEAD)
menagerie=$(git -C mujoco_menagerie rev-parse HEAD)
state=clean
if [ -n "$(git status --porcelain)" ]; then state=worktree; fi
local_build="fruit-sorting:release-build-${revision:0:12}"
docker buildx build --target release --load --platform linux/amd64 \
  --build-arg GIT_SHA="$revision" --build-arg MENAGERIE_SHA="$menagerie" \
  --build-arg SOURCE_STATE="$state" -t "$local_build" .
snapshot=$(docker run --rm --network none "$local_build" \
  cat /usr/local/share/fruit-sorting/source.sha256)
release="fruit-sorting:release-0.1.0-${revision:0:12}-${snapshot:0:12}"
docker tag "$local_build" "$release"
docker run --rm --network none "$release" \
  python -m pytest -q -p no:cacheprovider tests scripts/sharpa
```

镜像内 `/usr/local/share/fruit-sorting/source-files.sha256` 记录打包文件。Panda、Sharpa Wave 和 CC0 扫描 001 所需文件可随私有项目保存。002–004 的原始与转换网格按项目许可记录留在原服务器。 [扫描资产记录](../assets/fruits/mango/real_scans/README.md) · [ambientCG 许可证](https://docs.ambientcg.com/license/)

## 6. 复现连续芒果分拣与 GWGP

原服务器可将整个项目只读挂载为 `/workspace`，供实验读取已授权的扫描网格、参考 XML、纹理和 Git 元数据。每次运行创建新的结果目录。新设备可先运行第 2 节的橙子流程。

```bash
image=lunaforge/fruit-sorting:env-v1
mkdir -p outputs
results=$(mktemp -d "$PWD/outputs/docker-day6.XXXXXX")
docker run --rm --network none --user "$(id -u):$(id -g)" -e HOME=/tmp \
  --mount "type=bind,src=$PWD,dst=/workspace,readonly" \
  --mount "type=bind,src=$results,dst=/results" "$image" bash -ec '
    python scripts/sharpa/mango/continuous_sorting.py --output /results/day6
    python scripts/sharpa/mango/verify_continuous_sorting.py \
      --trial /results/day6 --report /results/day6-verification.json
  '
```

Day 6 从 `configs/fruits/mango/day6_continuous.json` 读取历史参考场景，并使用 003/004 扫描。保留工作区结构和相同的容器挂载路径可加载结果 XML。可在同一容器命令中运行 `python scripts/sharpa/mango/continuous_replay.py /results/day6 --ffmpeg /usr/bin/ffmpeg --fps 15` 生成回放。

```bash
mkdir -p outputs
results=$(mktemp -d "$PWD/outputs/docker-gwgp.XXXXXX")
docker run --rm --network none --user "$(id -u):$(id -g)" -e HOME=/tmp \
  --mount "type=bind,src=$PWD,dst=/workspace,readonly" \
  --mount "type=bind,src=$results,dst=/results" "$image" \
  python scripts/sharpa/mango/gwgp_benchmark.py development \
    --suite configs/experiments/gwgp_mango_retry_development.json \
    --output /results/gwgp --jobs 1
```

同样的挂载可运行 `python scripts/sharpa/mango/trwo_mango_regrasp.py --condition mango_002 --seed 170311 --output /results/regrasp`。使用单独的结果目录，查看试次的 `outcome.json` 和 `physical_regrasp.json`。Day 7–9 的全量脚本还需要各自引用的历史数据。 [历史重抓结果](2026-11-30_trwo_v3_mango_regrasp.md)

## 7. 实验数据、备份和跨设备恢复

- 每次运行在独立的宿主机目录保存配置、轨迹、指标、RGB-D 和报告。备份同时记录 Git SHA、Menagerie SHA、镜像仓库 Digest、命令和种子。保存 XML 时保留其依赖资源和相对路径。
- 在团队授权的存储中用实验编号归档 `data/` 中必要的输入与 `outputs/` 中可追溯的结果。权限受限扫描按各自授权恢复。归档后生成 SHA-256，并在另一份存储副本上核对。
- 迁移或换机时，先克隆私有项目并检出记录的提交，再初始化 Menagerie，拉取记录的环境 Digest 或导入环境归档，最后恢复需要的实验目录。执行第 2 节测试和橙子流程验证恢复。
- 需要离线迁移 Git 历史时，可在授权目录执行 `git bundle create fruit-sorting.git.bundle --branches --tags`，用 `git bundle verify fruit-sorting.git.bundle` 核对。Menagerie 的文件和实验数据通过各自途径恢复。

## 8. 常见故障

- **找不到组合 XML 或模型网格。** 确认 Menagerie 的两个模型目录和 `assets/`，再运行 `python scripts/sharpa/build_panda_sharpa.py`。
- **OSMesa 或 DISPLAY 报错。** 用 `ldconfig -p | grep OSMesa` 检查容器运行库。导入 MuJoCo 前设置 `MUJOCO_GL=osmesa` 和 `PYOPENGL_PLATFORM=osmesa`。容器使用自己的 Python 和动态库。
- **实验文件无法写入或目标目录已存在。** 为每次运行新建父目录，Linux 命令使用宿主机 UID/GID。核对输出挂载是否可写。
- **公开标签拉取失败。** 核对 Docker Hub 发布状态和仓库命名空间。离线时导入已经审核的 `env` 归档，再按第 2 节使用两枚本地标签。
- **GitHub SSH 直连超时。** 使用已知的 GitHub SSH host key，按官方文档检查 `ssh.github.com:443`。若终端已有代理，配置限定于该连接。 [GitHub SSH 443](https://docs.github.com/en/authentication/troubleshooting-ssh/using-ssh-over-the-https-port)
