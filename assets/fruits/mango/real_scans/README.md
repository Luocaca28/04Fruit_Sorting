# 独立芒果扫描资产库

这些编号各对应一份由独立发布者注明为实物扫描的资产。查看每颗果实的 `metadata.json` 可追溯作者、许可证、实物扫描证据、SHA-256、比例变换、来源和仿真物性。原发布网格和贴图在 `original/`，MuJoCo 资产在 `mujoco/`。同一发布页的原生文件及兼容导出共享一个编号。

`mujoco/visual.obj` 保留发布网格轮廓和 UV。转换仅施加平移、刚性旋转和一个统一比例。原底色纹理解码为适用 MuJoCo 的 PNG，模型使用各自网格生成的独立凸包碰撞体。原始法线、粗糙度等贴图保存在原文件中，当前预览用 MuJoCo 底色着色。

可靠品种、产地、实测尺寸、实测质量及缺陷标签均缺失。品种使用 `unknown_cultivar`，可见表皮特征保留。邻近的 `../derived/` 为历史近似模型。

Blendkit Royalty Free 文件用于此服务器内的研究预览，原始文件与可提取的改编网格保持本地存储。用于生成训练图像的具体授权仍待确认。扫描 001 的 CC0 发布允许生成训练图像。 [Blendkit 许可证](https://www.blendkit.com/docs/licenses/) · [Blendkit 使用条款](https://www.blendkit.com/terms-and-conditions-2026/) · [ambientCG 许可证](https://docs.ambientcg.com/license/)
