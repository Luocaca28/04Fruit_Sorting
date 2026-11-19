# 项目 Git 初始化方案

制定日期为 2026-11-19。适用根目录为 `$PROJECT_ROOT`。本文为待批准方案。

## 项目根仓库与 Menagerie

项目根当前没有 Git 仓库。`mujoco_menagerie/` 是独立的稀疏 Git 克隆，检出了 `franka_emika_panda` 和 `sharpa_wave`。本次核验的上游提交是 `370c43965323c0944b433b202aac5058b5f907a9`，来源是 `https://github.com/google-deepmind/mujoco_menagerie.git`。

建议在根仓库用 `/mujoco_menagerie/` 排除整棵上游克隆，并在项目配置或复现说明中记录上游地址、完整提交和稀疏目录。现有克隆继续由自己的 Git 管理。项目仓库追踪依赖记录和调用官方模型的项目代码。若以后需要 submodule，再单独评估现有克隆的迁移。

全新恢复工作区可按下列命令准备依赖。这些命令适用于还没有 Menagerie 克隆的恢复目录。

```bash
git clone --filter=blob:none --no-checkout https://github.com/google-deepmind/mujoco_menagerie.git mujoco_menagerie
git -C mujoco_menagerie sparse-checkout init --cone
git -C mujoco_menagerie sparse-checkout set franka_emika_panda sharpa_wave
git -C mujoco_menagerie checkout --detach 370c43965323c0944b433b202aac5058b5f907a9
git -C mujoco_menagerie rev-parse HEAD
```

## 忽略规则评估

当前 `.gitignore` 覆盖 Python 字节码、pytest 缓存、构建目录、虚拟环境、`outputs/` 和 `data/{raw,processed,synthetic}/`。现有输出目录下的视频、CSV 和检查点已经被覆盖。缺少对 Menagerie 嵌套仓库、散落在其他目录的运行产物及临时文件的明确规则。拟在初始化前审阅以下增补。

```gitignore
/mujoco_menagerie/

# Experiment products outside outputs/
*.csv
*.mp4
*.mov
*.mkv
*.avi
*.webm
*.ckpt
*.pt
*.pth
*.safetensors
*.npz
*.npy

# Temporary runtime files
/tmp/
.cache/
*.log
*.tmp
*.tmp.*
*.part
*.partial
```

纳入源码、`environment.yml`、`pyproject.toml`、README、手写实验和控制配置、测试、必要实验方案及技术文档。自定义模型资产逐项审阅后添加。当前 `grasp_plan.json` 仍位于脚本目录，V1/V2 均使用它，应随首个版本纳入。以后若某个自动化测试依赖小型 CSV 或二进制夹具，可单独审查并放行该文件。

正式组合 XML、V1/V2 结果、触觉标定和运动验证产物存入与 Git 提交关联的独立实验档案。档案应保留相对目录、SHA256 清单、源码版本和参数。恢复组合 XML 时保留它与 Menagerie 的相对层级。暂在输出目录的人工说明也随档案保存，后续经批准可把方法与复现内容纳入 `docs/` 或 `experiments/`。

## 建立首个可恢复版本

1. **记录现状并备份。** 核对项目根目录和 Menagerie 的状态、HEAD、稀疏目录。为正式 XML、CSV、视频、历史试跑和人工说明建立外部档案，逐项验证 SHA256。记录 `fruit_mujoco` 的版本、系统运行依赖和现有 V1/V2 入口。
2. **仅初始化项目根。** 经单独批准并应用审阅过的忽略规则后，在指定根目录初始化。当前宿主机 Git 为 2.25.1，用 `symbolic-ref` 在首次提交前设置本地 `main`。核验根仓库、Menagerie 目录和排除规则。

   ```bash
   cd $PROJECT_ROOT
   git init
   git symbolic-ref HEAD refs/heads/main
   git rev-parse --show-toplevel
   git -C mujoco_menagerie rev-parse --show-toplevel
   git check-ignore -v mujoco_menagerie/README.md outputs/videos/grasp_roll_v2_dual_view.mp4
   ```

3. **按审阅后的清单暂存。** 下列路径是现有关键文件示例。`src/fruit_sorting/` 先核对内容，再暂存；配置、测试、实验方案和自定义资产按具体文件补入。

   ```bash
   git add -- .gitignore README.md environment.yml pyproject.toml
   git add -- scripts/sharpa/README.md scripts/sharpa/build_panda_sharpa.py \
     scripts/sharpa/render_panda_sharpa.py scripts/sharpa/render_utils.py \
     scripts/sharpa/test_panda_sharpa.py scripts/sharpa/motion_test.py \
     scripts/sharpa/tactile_test/scene.py scripts/sharpa/tactile_test/run_tactile.py \
     scripts/sharpa/fruit_grasp/grasp_plan.json scripts/sharpa/fruit_grasp/run_grasp.py \
     scripts/sharpa/fruit_grasp/grasp_roll_v2.py
   git add -- src/fruit_sorting
   git add -- docs/project_cleanup_audit.md docs/git_setup_plan.md docs/cleanup_execution_report.md
   git status --short
   git diff --cached --name-status
   git diff --cached --stat
   git ls-files --stage -- mujoco_menagerie outputs
   ```

   最后一条命令预期无输出。审阅暂存清单中的介质、CSV、检查点、临时文件与缓存。遇到误暂存先撤回对应索引项。禁止使用 `git add .`。

4. **提交本地基线并做恢复演练。** 首次提交审阅后加本地标签，例如 `project-baseline-2026-11-19`。记录根提交、上游提交及实验档案校验值。在项目外用 Git bundle 保存根仓库，核验并从 bundle 恢复到独立工作区。在恢复目录加载固定提交的 Menagerie 与对应实验档案，用 `fruit_mujoco` 检查组合模型、29 个执行器、集成测试和 V1/V2 导入。组合 XML 如需重新生成，在恢复目录运行构建入口。后续视频继续用带版本文件名保存到 `outputs/videos/`。远程发布另行审批。

本次只制定方案，忽略规则修改、初始化、暂存、提交、打标签及远程操作留待批准。
