# GitHub 初始化执行报告

日期为 2026-11-19。服务器负责本地 Git 管理，Windows 工作站负责 GitHub 登录和推送。

## 本地版本与保护结果

| 项目 | 实际结果 |
| --- | --- |
| Git 初始化 | 项目根独立仓库，分支为 `main`，使用已有 Git 身份。身份设置只写入本项目配置。 |
| 首次提交 | `ce213a12ba7f596be96411f7ad9c07288e3f79b8`，提交信息为 `chore: initialize fruit sorting simulation repository`。 |
| 版本标签 | 本地注释标签 `v0.1.0-simulation-baseline` 指向首次提交。 |
| 清理 | 本轮获批的 10 个缓存全部已不存在。实际删除 0 个，释放 0 字节。8 份重复 CSV 和全部试跑目录保留。 |
| 轻量源码备份 | 在用户主目录的 `project-source-backups/` 下创建独立备份并校验了 29 个源文件和文档。备份范围为项目源码及文档。 |
| Menagerie 子模块 | 沿用现有工作树，父项目的 `160000` gitlink 固定为 `370c43965323c0944b433b202aac5058b5f907a9`，来源为 MuJoCo Menagerie 官方仓库。上游工作树干净，仍只稀疏检出 Panda 和 Sharpa Wave。 |
| 基线与交接文档 | 基线含 31 个文本文件和 1 个子模块引用，文本 blob 共 225,130 字节。其后的交接提交增加本文。两次提交均按清单核查路径、大小、空白和凭据模式，审计文档使用通用路径占位符。 |
| 本地保留结果 | `outputs/`、`data/`、检查点、缓存、临时文件和本机凭据文件被排除。对审计记录中的 122 个输出做了 SHA256 校验，另按工作区快照校验全部 230 个输出及 218 个官方模型工作树文件。 |

## 仿真与复现测试

- `fruit_mujoco` 中 Python 3.11.18、MuJoCo 3.3.7 正常加载正式模型，验证 Panda 7 轴、Sharpa Wave 22 轴和 29 个执行器。已有工作区 `python -B scripts/sharpa/test_panda_sharpa.py` 通过 3/3 项。
- V1、V2 及其共享模块导入正常。正式 V2 轨迹、`pilot_clearance` 与 `pilot_seat` 可读取并定位到首帧。
- 独立目录使用拟提交的源码与固定的官方模型资源重建了 `panda_sharpa.xml`，并通过相同的 3 项测试。重建 XML 与正式 XML 的 SHA256 一致，均为 `549981607b8397cd299a4d0621e48fbef327764fa0eddc8d0c4dca7dc5287cbf`。
- V2 的 FFmpeg 默认解析已改为 PATH 查找，其他机器也可显式提供 `--ffmpeg`。Python 包元数据已补充 NumPy、Pillow 和 Matplotlib。依赖准备、模型重建及各实验运行方式见 [复现指南](REPRODUCIBILITY.md)。

## 连通性与交接

服务器对 `github.com` 和 `api.github.com` 的系统 DNS 查询均超时。绕过代理的 HTTPS 请求也在解析阶段超时。使用现有代理环境时，两站均返回 HTTP 200。网络配置维持原状，GitHub 登录和推送由 Windows 工作站完成。

交接文件为服务器用户主目录中的 `fruit_sorting_repo.bundle`。它导出父项目的提交、`main` 和注释标签，Menagerie 以固定 gitlink 记录。由 `git bundle list-heads` 可查 Bundle 当时的 `main` 提交，由 `git rev-parse v0.1.0-simulation-baseline^{}` 可查基线提交。

在 Windows PowerShell 中，从可访问服务器的目录下载 Bundle，替换 `SSH_USER`、`SSH_HOST` 和 `SERVER_HOME`。

```powershell
scp SSH_USER@SSH_HOST:SERVER_HOME/fruit_sorting_repo.bundle .
Get-FileHash .\fruit_sorting_repo.bundle -Algorithm SHA256
git clone -b main .\fruit_sorting_repo.bundle 04Fruit_Sorting
Set-Location .\04Fruit_Sorting
git bundle verify ..\fruit_sorting_repo.bundle
git rev-parse main
git show-ref --tags v0.1.0-simulation-baseline
gh auth login --hostname github.com --web --git-protocol https
$owner = gh api user --jq .login
$repo = "$owner/04Fruit_Sorting"
gh repo view $repo --json owner,isPrivate,url,defaultBranchRef
```

确认登录账号和目标。若目标仓库尚不存在，可把从 Bundle 继承的 `origin` 改名，然后创建私有仓库。

```powershell
git remote rename origin bundle-source
gh repo create $repo --private --source . --remote origin
gh repo view $repo --json owner,isPrivate,url
```

若已存在同名仓库，先核对所有者、私有可见性和分支历史。只有确认当前提交可以安全地快进远端之后，才配置它为 `origin`。核对新仓库或既有仓库的状态后推送并验证。保持普通推送方式。

```powershell
git push -u origin main
git push origin refs/tags/v0.1.0-simulation-baseline
git ls-remote origin refs/heads/main refs/tags/v0.1.0-simulation-baseline
gh repo view $repo --json owner,isPrivate,url,defaultBranchRef
```

推送仅使用父仓库历史。若需要在恢复出的项目中运行仿真，再按复现指南初始化固定版本的模型子模块。

## 后续变更

日常开发先检查 `git status --short`，仅暂存明确的文件路径，使用
`git diff --cached --stat` 和 `git diff --cached --check` 核对索引。
通过相关测试后提交。在确认预期远程和分支的前提下推送，例如
`git push origin main`。已完成的实验结果仍通过版本、配置和校验清单在本地关联。
