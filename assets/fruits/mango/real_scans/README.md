# 独立芒果扫描资产库

这些编号各对应一份由独立发布者注明为实物扫描的资产。查看每颗果实的 `metadata.json` 可追溯作者、许可证、实物扫描证据、SHA-256、比例变换、来源和仿真物性。原发布网格和贴图在 `original/`，MuJoCo 资产在 `mujoco/`。同一发布页的原生文件及兼容导出共享一个编号。

`mujoco/visual.obj` 保留发布网格轮廓和 UV。转换仅施加平移、刚性旋转和一个统一比例。原底色纹理解码为适用 MuJoCo 的 PNG，模型使用各自网格生成的独立凸包碰撞体。原始法线、粗糙度等贴图保存在原文件中，当前预览用 MuJoCo 底色着色。

可靠品种、产地、实测尺寸、实测质量及缺陷标签均缺失。品种使用 `unknown_cultivar`，可见表皮特征保留。邻近的 `../derived/` 为历史近似模型。

Blendkit Royalty Free 文件用于此服务器内的研究预览，原始文件与可提取的改编网格保持本地存储。用于生成训练图像的具体授权仍待确认。扫描 001 的 CC0 发布允许生成训练图像。 [Blendkit 许可证](https://www.blendkit.com/docs/licenses/) · [Blendkit 使用条款](https://www.blendkit.com/terms-and-conditions-2026/) · [ambientCG 许可证](https://docs.ambientcg.com/license/)

## Day 6 运行资源

扫描 003 和 004 由使用者从 Blendkit 官方接口获取。交付仓库记录来源、版本、校验值和转换代码。Blendkit 使用条款第 5.4、5.8 节限制可提取资产的再分发，因此运行时在各自机器上恢复网格，镜像和仓库均排除这些网格及原始文件。可分发的扫描 001 MuJoCo 资产随 Git 提供。 [003 官方发布页](https://www.blendkit.com/asset-gallery-detail/ba500133-ed84-4e43-b1d5-249525169672/) · [004 官方发布页](https://www.blendkit.com/asset-gallery-detail/b3b51e53-66ba-4ecc-9aad-fb5e26b687ef/) · [Blendkit 使用条款](https://www.blendkit.com/terms-and-conditions-2026/#5-licence-contract-and-licence)

| 扫描 | 官方兼容版文件 | 字节 | SHA256 |
| --- | --- | ---: | --- |
| 003 | `gltf_c7a9751b-54e2-41af-9a81-9969eb15970b.glb` | 582220 | `300534eb39d0b429ca955f5aeca5e3607c59c2d9c88ca9feb67480805dc9279c` |
| 004 | `gltf_319115d4-6618-4a24-b4e5-fa2ca2d61e92.glb` | 231076 | `04385049daaa82b48cde3f1d5b626a7694e04648c73b4dd6470a4b47812b655b` |

恢复程序用锁定的 Docker 环境将 GLB 转换为 `visual.obj`、`collision.obj` 和 `base_color.png`，逐文件对照扫描元数据中的 `mujoco_hashes_sha256`。后续运行校验现有运行资产。Day 6 的参考场景和木纹由项目配置与代码生成到 `outputs/.day6_reference/`。复现 Day 6 只需官方兼容版 GLB，原生 `.blend` 和历史实验输出可单独归档。 [上游版本清单](../../../../configs/fruits/mango/real_scans.json) · [资源恢复说明](../../../../README_QUICKSTART.md)
