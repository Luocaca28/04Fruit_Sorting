# 广西芒果质量分选仿真基础

Panda + Sharpa Wave 保留既有标定、触觉、木台与固定相机。本阶段准备入料、检测、三规格箱、剔除和复检箱。模型是自由刚体，保留接触与重力。视觉和碰撞 geom 分开，主体惯量显式定义，渲染网格质量为零。柔性模型可通过 `mango_scene.compose(..., body_factory=...)` 替换刚体创建步骤，继续沿用资产 ID、外观和标注关联。需要进一步适配接触及形态观测。当前无法研究局部压痕，力阈值沿用仿真试验上限作为筛查参考。

## 依据与许可

- [国家知识产权局地理标志产品技术要求](https://www.cnipa.gov.cn/attach/0/20250826010509.pdf) 的百色芒果条目给出桂七、台农1号、金煌对应的单果重下限 200、200、600 g。这里仅把它用于初始质量量级，模型的具体尺寸、质量、密度代理、摩擦和惯量分布均为工程假设。
- [百色产区上市通知](https://m.longlin.gov.cn/index.php?c=show&id=73361) 确认实际种植品种。[芒果贮藏导则修订草案](https://std.samr.gov.cn/dcpspTools/gbPlan/download?path=%2Fzxd%2F2022003906%2F20_%E6%A0%87%E5%87%86%E8%B5%B7%E8%8D%89%2F20_WD_2022003906_%E8%8A%92%E6%9E%9C++%E8%B4%AE%E8%97%8F%E5%AF%BC%E5%88%99.pdf) 与[海南品种描述](https://amr.hainan.gov.cn/zw/tztg/202409/P020240926630633686905.pdf) 用于颜色、果形的定性参考，地区参考与百色物性测量分开。
- 全国标准平台标为现行的 [NY/T 3011-2025《芒果质量分级》](https://std.samr.gov.cn/hb/search/stdHBDetailedCNF?id=51D65ECF24DB1D34E06397BE0A0AB9D5) 替代 2016 版。另核实了现行广西 [DB45/T 1552-2017《地理标志产品 百色芒果》](https://std.samr.gov.cn/db/search/stdDBDetailed?id=91D99E4DAB8B2E24E05397BE0A0A3A10) 的元数据。本轮未取得可核实的完整标准正文及分级表，`official_thresholds` 保持为空。
- [原始扫描和两个 Sketchfab 候选的许可与下载记录](../assets/fruits/mango/SOURCES.md)。
- 真实图像来自 Prabhu、Rani 的 [MangoFruitDefect](https://doi.org/10.17632/jnp9tmyrt6.1)，Iqbal、Hakim 的 [Mango Variety and Grading Dataset](https://doi.org/10.17632/5mc3s86982.1)，以及 Priyanka Barhate、Bhojraj Barhate、Makarand Joshi 的 [MangoDHDS](https://doi.org/10.17632/b4nrw5hyyc.1)。三个发布页均注明 [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)。`data/raw/mango_reference_20261120/` 每个来源有完整发布者署名、下载 URL、文件 SHA-256、原文件名或压缩包成员、发布者标签和来源域。MangoFruitDefect 和 Pakistan grading 子集只记录能从公开 API 确认的文件和文件夹 ID，未补写猜测的逐图标签。

## 分级接口和限制

`classify(rules, appearance_quality, measurement_source, measurement)` 先处理外观，`visible_defect` 进入示范剔除，`uncertain` 进入复检。外观合格时，`vision_size` 采用视觉测得的长径（米，演示阈值 .12/.16）；`weighed_mass` 采用称重（千克，演示阈值 .25/.55）。缺少可信测量或传入仿真质量时进入复检。合成标注中的米制长径是监督真值，附带的演示路由只供离线核验。品种内样本规格与演示路由档位分别记录。同一品种的大样本可以落入全局演示的中果档。当前没有芒果推理模型或称重工位，也没有执行自动路由。病斑样、擦伤和腐烂样标签只表示可见纹理，内部不作判断。

源扫描提供照片纹理，迁移后会出现纹理烘焙、单一扫描轮廓、颜色分布和渲染光照的域差。真实参考图像来自印度和巴基斯坦，包含棚拍或白底，品种和广西输送工位不同，未与合成数据混合训练。合成数据只有一个独立网格来源，所以图像集中在同一个开发训练分区，验证和测试留空。真实小样本只作域差和标签复核，不能用来验证广西产线准确率。

## 复现

在项目根目录运行，使用已有 `fruit_mujoco` 环境（含 MuJoCo 3.3.7、OpenCV 4.12 和 OSMesa）。

```bash
export PYTHONPATH=src
export MUJOCO_GL=osmesa
export LD_LIBRARY_PATH=/home/lyc/anaconda3/envs/fruit_mujoco/lib/osmesa
export LP_NUM_THREADS=4
py=/home/lyc/anaconda3/envs/fruit_mujoco/bin/python
template=outputs/sharpa/fruit_grasp_v2/day4_day5_combined/grasp_trials/orange_03/grasp.xml
out=outputs/sharpa/mango_visual_dataset_repro
python -B scripts/sharpa/mango/acquire_samples.py --output data/raw/mango_reference_repro
"$py" -B scripts/sharpa/mango/generate_dataset.py --template "$template" --output "$out"
"$py" -B scripts/sharpa/mango/preview_workcell.py --output "$out"
"$py" -B scripts/sharpa/mango/verify_mango_scene.py --template "$template" --output "$out"
"$py" -B -m unittest discover -s tests -p 'test_*.py'
"$py" -B -m unittest discover -s scripts/sharpa/fruit_grasp -p 'test_*.py'
"$py" -B -m unittest discover -s scripts/sharpa -p test_panda_sharpa.py
```

模板只读。它提供真实木桌资源和 Panda/Wave 的原模型、执行器、触觉及相机配置。生成目录要求是新的。资产默认放在 `assets/fruits/mango/derived/`，可通过 `--asset-dir` 指定新目录。输出的 `scenes/`、`rgbd/` 和 `annotations/` 按同名帧对应。PNG 掩码的非零值是实例编号，缺陷只统计可见像素；另有全果皮期望缺陷面积近似。深度 NPY 单位为米，标定声明光轴 Z、相机外参和内参。

`inference_inputs/manifest.json`提供匿名帧路径，目录只包含 RGB、深度和相机标定。可用图像像素生成预测，再通过独立的 `dataset.json` 和 `annotations/` 关联并评分。
