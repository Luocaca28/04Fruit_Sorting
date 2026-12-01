# 柔性感知的水果分拣系统

首次交接、Docker Compose 一键运行和 VS Code 调试见 [快速开始](README_QUICKSTART.md)。

当前采用的机械臂仿真模型是 **Franka Panda + Sharpa Wave 左手**。项目使用
MuJoCo Menagerie 的 `franka_emika_panda/panda_nohand.xml` 与
`sharpa_wave/left_hand.xml` 及其原始网格，在运行时组合并导出模型。

## 当前研究方向

正式研究对象为广西芒果。当前工作面向百色芒果加工工位，准备外观缺陷剔除、尺寸分级、触觉夹持与规格分装。桂七芒、台农1号和金煌芒的近似资产、数据域与复现步骤见[芒果资产与 RGB-D 场景](docs/mango_workcell.md)。

## 当前模型

- 组合脚本：[build_panda_sharpa.py](scripts/sharpa/build_panda_sharpa.py)
- 导出的场景：[panda_sharpa.xml](outputs/sharpa/panda_sharpa.xml)
- 与当前模型一致的整机图：[panda_sharpa_mounted_full.png](outputs/sharpa/panda_sharpa_mounted_full.png)
- 手部视图：[掌心](outputs/sharpa/panda_sharpa_mounted_palm.png)、[侧面](outputs/sharpa/panda_sharpa_mounted_side.png)
- 验证脚本：[test_panda_sharpa.py](scripts/sharpa/test_panda_sharpa.py)

新工作区从[复现指南](docs/REPRODUCIBILITY.md)开始。初始化 Menagerie 子模块和
`fruit_mujoco` 后，在项目根目录生成缺失的组合模型并运行集成测试。

```bash
if [ ! -e outputs/sharpa/panda_sharpa.xml ]; then
  python -B scripts/sharpa/build_panda_sharpa.py
fi
python -B scripts/sharpa/test_panda_sharpa.py
```

渲染脚本在导入 MuJoCo 前设置 OSMesa 环境变量。组合模型的 XML 引用
`mujoco_menagerie/` 中的网格文件，因此使用或迁移该 XML 时须同时保留原始模型资源。
模型安装、验证结果和渲染说明见 [Sharpa 实验说明](scripts/sharpa/README.md)。

## 触觉闭环与对照实验

Panda–Sharpa 多水果工作台支持固定位置 Baseline 与逐指触觉 P 控制 Ours。协议、复现命令、状态判定和视觉接入见[触觉抓取对照实验](docs/tactile_benchmark.md)，开工审查与实测数据见[2026-11-26 研发进度](docs/progress/2026-11-26.md)。

## 触觉抓取 V2.0

V2 增加形状自适应预成形、低峰值接触建立和试抬支撑确认。三组对照、未参与调参的种子、消融和复现命令见[触觉抓取 V2.0](docs/tactile_benchmark_v2.md)。[番茄 V1 失败诊断](docs/tomato_grasp_failure_diagnosis.md)记录逐种子证据。

## 目录

- `mujoco_menagerie/`：官方 Panda 与 Sharpa Wave 原始模型及网格。
- `scripts/sharpa/`：当前组合模型的构建、渲染与验证脚本。
- `outputs/sharpa/`：当前模型 XML 与渲染图。
- `assets/`、`configs/`、`src/fruit_sorting/`：后续水果分拣开发的资源、配置与 Python 包骨架。
- `tests/`、`data/`、`experiments/`、`docs/`：后续测试、数据、实验分析与文档目录。

`mujoco_menagerie/` 通过 Git 子模块固定上游模型版本。生成的组合 XML、视频、
CSV 和其他运行结果在 `outputs/` 本地保存。
