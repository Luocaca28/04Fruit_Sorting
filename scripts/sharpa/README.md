# Panda + Sharpa Wave

这里保留与当前整机渲染图对应的一条构建流程：

1. `build_panda_sharpa.py` 读取 Menagerie 的 Panda 无夹爪模型和 Sharpa Wave 左手模型，安装到 Panda 的 `attachment_site`，生成 `outputs/sharpa/panda_sharpa.xml`。
2. `render_panda_sharpa.py` 加载该 XML，生成整机、掌心和侧面三张图。
3. `test_panda_sharpa.py` 检查关节、执行器、指尖碰撞体、安装间隙及运动稳定性。

在项目根目录执行：

```bash
conda activate fruit_mujoco
python scripts/sharpa/build_panda_sharpa.py
LD_LIBRARY_PATH="$CONDA_PREFIX/lib/osmesa" python scripts/sharpa/render_panda_sharpa.py
python scripts/sharpa/test_panda_sharpa.py
```

`render_utils.py` 提供渲染辅助函数。构建脚本使用 8 mm 腕部轴向偏移和安装板；
原始 Panda 与 Sharpa Wave 的关节、执行器和网格保留在 `mujoco_menagerie/`。
组合模型有 7 个机械臂关节、22 个手部关节和 29 个执行器。
正式组合模型用于五指触觉标定和 V1/V2 水果抓取。运行命令和输出路径见
[复现指南](../../docs/REPRODUCIBILITY.md)。
