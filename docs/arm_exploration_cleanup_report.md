# 机械臂探索清理报告

日期为 2026-11-20。后续正式水果抓取、触觉反馈、柔顺控制和分拣实验统一使用 Franka Panda + Sharpa Wave。

## 删除清单与依据

| 范围 | 审查结论 | 文件数 |
| --- | --- | ---: |
| `outputs/sharpa/arm_design_comparison/` | xArm7、Gen3 和 Panda 对比专用副本。包含网格、装配 XML、图片和试探数据 | 33 |
| `outputs/sharpa/arm_visual_redesign/` | Rizon 4 及独立美化 Panda 预览。Panda 预览 XML 属于该对比，不在正式抓取入口或木桌复现链路中 | 44 |
| `outputs/sharpa/rm75_visual_study/` | RM75-B 官方 URDF、8 个 STL 网格、来源清单、试装场景、转接件定义及配套预览和报告 | 21 |
| `scripts/sharpa/compare_arm_designs.py`、`redesign_arm_visuals.py`、`study_rm75_visuals.py` | 专用工具按对比 → 重设计 → RM75 形成内部依赖。正式控制、数据处理与渲染入口均不导入它们 | 3 |
| 上述脚本对应的 3 个 `.pyc` | 已删除入口的可重生成缓存 | 3 |

依据：在项目源码、配置、文档及生成场景中搜索探索目录、脚本模块名和候选臂名称。字面命中只在三个探索脚本和三个探索报告内。逐个解析候选目录之外的 **45 个输出 XML**，解析 mesh、纹理和其他 file 属性的实际路径。也检查了项目主目录下的符号链接。没有发现指向候选目录的正式引用。探索脚本读取正式 Panda 模型和木桌资产，其依赖方向为从探索代码到正式资产。清单中的文件均来自已忽略输出或未跟踪文件，Git 跟踪候选为 **0**。

## 保留与待确认

- 保留 `outputs/sharpa/panda_sharpa.xml`、组合生成器 `scripts/sharpa/build_panda_sharpa.py`、29 路校验 `scripts/sharpa/test_panda_sharpa.py`、`motion_test.py` 和五指触觉标定代码、场景与记录。
- 保留 `scripts/sharpa/fruit_grasp/` 现有 V1、V2、拟人化、精修、张手接近、实木工作台、数据记录以及同步渲染与核验代码。保留 `outputs/sharpa/fruit_grasp/`、`outputs/sharpa/fruit_grasp_v2/` 和 `outputs/videos/` 的现有结果，包括已保存的木纹 PNG、正式 MJCF 与视频。
- 保留项目源码、配置、环境文件、README、复现文档与固定 Menagerie。子模块内未检出的候选机械臂仍属于上游固定目录树。
- 审查范围内没有额外的依赖不明候选资源。项目目录外的个人临时文件不在本次清理范围内。

## 清理前 Git 状态

分支 `main`，HEAD `c0ad472`。没有暂存变更、已跟踪文件改动或删除。可见未跟踪文件 24 个，其中 3 个为待删探索脚本，另 21 个为保留代码与配置。Menagerie 固定在 `370c43965323c0944b433b202aac5058b5f907a9`，工作区清洁。

<details>
<summary>逐文件清单</summary>

### `outputs/sharpa/arm_design_comparison/`

- `A_panda_preview.png`
- `B_xarm7_preview.png`
- `C_gen3_preview.png`
- `arm_design_report.md`
- `gen3_arm_only.xml`
- `gen3_assembly_unverified.xml`
- `panda_assembly.xml`
- `sources/kinova_gen3/LICENSE`
- `sources/kinova_gen3/README.md`
- `sources/kinova_gen3/assets/base_link.stl`
- `sources/kinova_gen3/assets/bracelet_with_vision_link.stl`
- `sources/kinova_gen3/assets/forearm_link.stl`
- `sources/kinova_gen3/assets/half_arm_1_link.stl`
- `sources/kinova_gen3/assets/half_arm_2_link.stl`
- `sources/kinova_gen3/assets/shoulder_link.stl`
- `sources/kinova_gen3/assets/spherical_wrist_1_link.stl`
- `sources/kinova_gen3/assets/spherical_wrist_2_link.stl`
- `sources/kinova_gen3/gen3.xml`
- `sources/ufactory_xarm7/LICENSE`
- `sources/ufactory_xarm7/README.md`
- `sources/ufactory_xarm7/assets/end_tool.stl`
- `sources/ufactory_xarm7/assets/link1.stl`
- `sources/ufactory_xarm7/assets/link2.stl`
- `sources/ufactory_xarm7/assets/link3.stl`
- `sources/ufactory_xarm7/assets/link4.stl`
- `sources/ufactory_xarm7/assets/link5.stl`
- `sources/ufactory_xarm7/assets/link6.stl`
- `sources/ufactory_xarm7/assets/link7.stl`
- `sources/ufactory_xarm7/assets/link_base.stl`
- `sources/ufactory_xarm7/xarm7_nohand.xml`
- `static_checks.json`
- `xarm7_assembly.xml`
- `xarm7_mount_offset_probe.json`

### `outputs/sharpa/arm_visual_redesign/`

- `comparison.jpg`
- `flexiv_rizon4/approach.png`
- `flexiv_rizon4/detail.png`
- `flexiv_rizon4/scene.xml`
- `flexiv_rizon4/standby.png`
- `panda_restyle/approach.png`
- `panda_restyle/detail.png`
- `panda_restyle/scene.xml`
- `panda_restyle/standby.png`
- `report.md`
- `sources/flexiv_rizon4/LICENSE`
- `sources/flexiv_rizon4/README.md`
- `sources/flexiv_rizon4/assets/link0/link0.obj`
- `sources/flexiv_rizon4/assets/link0/link0.xml`
- `sources/flexiv_rizon4/assets/link0/material.mtl`
- `sources/flexiv_rizon4/assets/link1/link1.xml`
- `sources/flexiv_rizon4/assets/link1/link1_0.obj`
- `sources/flexiv_rizon4/assets/link1/link1_1.obj`
- `sources/flexiv_rizon4/assets/link1/material.mtl`
- `sources/flexiv_rizon4/assets/link2/link2.xml`
- `sources/flexiv_rizon4/assets/link2/link2_0.obj`
- `sources/flexiv_rizon4/assets/link2/link2_1.obj`
- `sources/flexiv_rizon4/assets/link2/material.mtl`
- `sources/flexiv_rizon4/assets/link3/link3.xml`
- `sources/flexiv_rizon4/assets/link3/link3_0.obj`
- `sources/flexiv_rizon4/assets/link3/link3_1.obj`
- `sources/flexiv_rizon4/assets/link3/material.mtl`
- `sources/flexiv_rizon4/assets/link4/link4.xml`
- `sources/flexiv_rizon4/assets/link4/link4_0.obj`
- `sources/flexiv_rizon4/assets/link4/link4_1.obj`
- `sources/flexiv_rizon4/assets/link4/material.mtl`
- `sources/flexiv_rizon4/assets/link5/link5.xml`
- `sources/flexiv_rizon4/assets/link5/link5_0.obj`
- `sources/flexiv_rizon4/assets/link5/link5_1.obj`
- `sources/flexiv_rizon4/assets/link5/material.mtl`
- `sources/flexiv_rizon4/assets/link6/link6.xml`
- `sources/flexiv_rizon4/assets/link6/link6_0.obj`
- `sources/flexiv_rizon4/assets/link6/link6_1.obj`
- `sources/flexiv_rizon4/assets/link6/material.mtl`
- `sources/flexiv_rizon4/assets/link7/link7.obj`
- `sources/flexiv_rizon4/assets/link7/link7.xml`
- `sources/flexiv_rizon4/assets/link7/material.mtl`
- `sources/flexiv_rizon4/flexiv_rizon4.xml`
- `static_checks.json`

### `outputs/sharpa/rm75_visual_study/`

- `panda_reference/approach.png`
- `panda_reference/detail.png`
- `panda_reference/standby.png`
- `report.md`
- `rm75_sharpa/approach.png`
- `rm75_sharpa/detail.png`
- `rm75_sharpa/scene.xml`
- `rm75_sharpa/standby.png`
- `rm75_vs_panda.jpg`
- `sources/LICENSE`
- `sources/RM75/urdf/RM75-B/meshes/base_link.STL`
- `sources/RM75/urdf/RM75-B/meshes/link_1.STL`
- `sources/RM75/urdf/RM75-B/meshes/link_2.STL`
- `sources/RM75/urdf/RM75-B/meshes/link_3.STL`
- `sources/RM75/urdf/RM75-B/meshes/link_4.STL`
- `sources/RM75/urdf/RM75-B/meshes/link_5.STL`
- `sources/RM75/urdf/RM75-B/meshes/link_6.STL`
- `sources/RM75/urdf/RM75-B/meshes/link_7.STL`
- `sources/RM75/urdf/RM75-B/urdf/RM75-B.urdf`
- `sources/source_manifest.json`
- `static_checks.json`

### 专用脚本和缓存

- `scripts/sharpa/compare_arm_designs.py`
- `scripts/sharpa/redesign_arm_visuals.py`
- `scripts/sharpa/study_rm75_visuals.py`
- `scripts/sharpa/__pycache__/compare_arm_designs.cpython-311.pyc`
- `scripts/sharpa/__pycache__/redesign_arm_visuals.cpython-311.pyc`
- `scripts/sharpa/__pycache__/study_rm75_visuals.cpython-311.pyc`

</details>

## 清理结果和 Git 状态

已按清单逐文件删除 **104 个文件**，并移除三个目录树中清空的 29 个目录。清理前后对保留清单中的 **439 个文件**逐项比较 SHA-256，文件集合和内容完全一致。范围包括候选以外的全部 `outputs/` 常规文件、现有已跟踪文件以及需保留的未跟踪代码和配置。Menagerie 另行检查固定提交与子模块工作区状态。

清理后仍在 `main`，HEAD 仍是 `c0ad472`。已跟踪文件及暂存区无变化。可见未跟踪文件共 22 个，即原有的 21 个抓取文件与本报告。Menagerie 固定提交未变且工作区清洁。未创建提交或执行推送。

## 验证命令与结果

在项目根目录运行。验证脚本的衍生报告、PNG 和重定位场景 XML 都写入 `/tmp/panda-cleanup.qkYMwI/`。临时输入引用现有正式日志和视频，生成路径与原实验数据分开。

```bash
PY=/home/lyc/anaconda3/envs/fruit_mujoco/bin/python
export LD_LIBRARY_PATH=/home/lyc/anaconda3/envs/fruit_mujoco/lib/osmesa
export MUJOCO_GL=osmesa

"$PY" -B scripts/sharpa/test_panda_sharpa.py
"$PY" -B -m unittest -v \
  scripts/sharpa/fruit_grasp/test_humanlike_math.py \
  scripts/sharpa/fruit_grasp/test_refined_control.py \
  scripts/sharpa/fruit_grasp/test_refined_analysis.py

export PYTHONPATH=scripts/sharpa/fruit_grasp:scripts/sharpa
"$PY" -B /tmp/panda-cleanup.qkYMwI/verify_preserved.py verify
"$PY" -B /tmp/panda-cleanup.qkYMwI/verify_preserved.py preview

"$PY" -B /tmp/panda-cleanup.qkYMwI/audit.py before  # 删除前执行
"$PY" -B /tmp/panda-cleanup.qkYMwI/audit.py after   # 删除后执行
git status --short --branch
git submodule status
git -C mujoco_menagerie status --short
```

| 检查 | 实际结果 |
| --- | --- |
| 正式 Panda + Wave 组合与控制 | 模型正常加载，7 臂轴 + 22 手轴共 29 个执行器。现有 3 项测试均通过，包含腕部装配、稳定 home 姿态、五指 34 次执行器跟踪子试验。跟踪最大误差 0.0145 rad |
| 拟人化与精修控制单测 | 11 项通过。首次从根目录把基础测试作为 unittest 模块加载时，缺少该脚本目录的导入路径。按复现文档使用直接脚本入口后通过 |
| V1 已保存场景 | `adaptive/grasp.xml` 和 `mass_180g/grasp.xml` 以 `MjModel.from_xml_path` 分别加载并执行 home 帧 `mj_forward`，两者均为 29 个执行器与 5 个传感器，球质量分别为 0.15 kg 和 0.18 kg |
| V2 和拟人化结果 | `grasp_roll_v2.verification` 核验 V2 原视频对与记录通过。现有拟人化、张手接近与精修核验器均通过逐帧核对，分别为 500、522、530 帧 |
| 木桌与触觉 | 现有工作台核验器通过，覆盖 9 个有纹理和碰撞的木桌部件、物理参数、522 帧全景／画中画／力值同步。实测抓持帧用保存关节姿态、速度及控制输入执行一次 `mj_forward`，五路 touch 读数为 1.0972、0.3197、0.3136、0.3987、0.6581 N |
| 渲染与曲线 | 调用原有 `grasp_humanlike.plots` 生成可读的五指力与位移 PNG。通过 OSMesa 执行原 `workbench_presentation_video.render(..., preview=True)`，全景、画中画及五指曲线的 6 张回放预览均生成并成功校验 |
| 数据完整性 | 清理前后受保护清单中的 439 个文件全部逐一通过 SHA-256 比对 |

本轮复用已有实验数据进行加载、回放和离屏检查。完整抓取轨迹未重新模拟，原有 MP4 未重新编码。
