# 复现 Panda + Sharpa Wave 仿真

## 克隆与固定官方模型

用有权访问私有仓库的 GitHub 账户克隆。将 `OWNER` 替换为仓库所有者。

```bash
git clone https://github.com/OWNER/04Fruit_Sorting.git
cd 04Fruit_Sorting
```

父项目固定 MuJoCo Menagerie 官方提交
`370c43965323c0944b433b202aac5058b5f907a9`。组合模型使用其中的
`franka_emika_panda/panda_nohand.xml` 和 `sharpa_wave/left_hand.xml`。
完整检出可用 `git submodule update --init -- mujoco_menagerie`。
下面的稀疏下载流程适用于尚未初始化该子模块的工作区。

```bash
git submodule init -- mujoco_menagerie
git clone --filter=blob:none --no-checkout \
  https://github.com/google-deepmind/mujoco_menagerie.git mujoco_menagerie
git -C mujoco_menagerie sparse-checkout init --cone
git -C mujoco_menagerie sparse-checkout set franka_emika_panda sharpa_wave
git -C mujoco_menagerie checkout --detach 370c43965323c0944b433b202aac5058b5f907a9
git submodule update --init -- mujoco_menagerie
git submodule status -- mujoco_menagerie
```

`git submodule status` 应显示父项目记录的提交。已有工作区可直接核对已检出的
子模块版本和目录。这样重建生成物时能使用与基准一致的官方 XML 及网格。

## Python、OSMesa 与视频工具

在项目根执行。现有 `fruit_mujoco` 环境可直接激活。

```bash
conda env create -f environment.yml
conda activate fruit_mujoco
python -B -c 'import mujoco; assert mujoco.__version__ == "3.3.7"'
```

实验使用 Python 3.11、MuJoCo 3.3.7、NumPy、Pillow 和 Matplotlib。
离屏渲染使用 OSMesa。Linux 可装系统 OSMesa 运行库（例如 Ubuntu 的
`libosmesa6`），或使用 Conda 环境中已安装的 OSMesa 库。库若位于
`$CONDA_PREFIX/lib/osmesa/`，可为当前终端设置：

```bash
export MUJOCO_GL=osmesa
export PYOPENGL_PLATFORM=osmesa
if [ -d "$CONDA_PREFIX/lib/osmesa" ]; then
  export LD_LIBRARY_PATH="$CONDA_PREFIX/lib/osmesa${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
fi
```

视频编码依赖带 `libx264` 的 FFmpeg，V2 还调用 `ffprobe`，并使用系统
DejaVu Sans 字体。Ubuntu 可通过系统包 `ffmpeg` 和 `fonts-dejavu-core`
安装。确保 `ffmpeg` 和 `ffprobe` 在同一可执行目录，或在实验命令中用
`--ffmpeg /path/to/ffmpeg` 指定。

## 重建组合 XML 与集成验证

组合 XML 是本地生成的正式输入。新克隆中生成缺失的 XML 即可开始验证。
下列命令可重复执行，已有 XML 时会直接使用该文件。

```bash
if [ ! -e outputs/sharpa/panda_sharpa.xml ]; then
  python -B scripts/sharpa/build_panda_sharpa.py
fi
python -B scripts/sharpa/test_panda_sharpa.py
```

测试校验 Panda 7 轴、Sharpa Wave 22 轴和 29 个执行器，也验证关节范围、
安装间隙、稳定 home 和手指驱动。组合 XML 通过相对路径引用官方网格，
应保留项目和子模块的相对目录结构。

## 运动、触觉与抓取

若工作区已有正式实验结果，使用独立克隆复现实验。运动、触觉和 V1 按固定
目录写入结果。V2 支持独立指定结果目录和视频目录。

```bash
# 组合模型的整机和手部截图
python -B scripts/sharpa/render_panda_sharpa.py

# 运动和触觉标定
python -B scripts/sharpa/motion_test.py
python -B scripts/sharpa/tactile_test/run_tactile.py

# V1 停止基线以及其它抓取工况
python -B scripts/sharpa/fruit_grasp/run_grasp.py

# V2 连续抓取和双视角视频
python -B scripts/sharpa/fruit_grasp/grasp_roll_v2.py \
  --output outputs/sharpa/repro_v2 --video-output outputs/videos/repro_v2
```

| 实验 | 默认输出 |
| --- | --- |
| 运动验证 | `outputs/sharpa/motion_test/`，包括关节范围 CSV、轨迹、图片及可选视频 |
| 触觉标定 | `outputs/sharpa/tactile_test/`，包括逐步和逐接触点 CSV、曲线及报告 |
| 抓取 V1 | `outputs/sharpa/fruit_grasp/`，按工况写入场景、数据和报告。指定 `--ffmpeg` 可为标称工况编码视频 |
| 抓取 V2 | `outputs/sharpa/fruit_grasp_v2/` 保存场景、事件、轨迹、力和验证报告。两路视频默认写入 `outputs/videos/` |

V2 支持 `--simulate-only`、`--render-only` 和 `--verify-only`。
`--verify-only` 会更新结果目录中的报告。已完成的历史 CSV、视频和其他
实验数据从独立实验档案恢复。Git 保存用于生成它们的项目文本和模型版本引用。
