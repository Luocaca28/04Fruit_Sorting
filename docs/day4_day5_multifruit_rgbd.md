# Day 4 + Day 5 多水果抓取与 RGB-D 视觉

## 场景和参数

三种水果是自由刚体。苹果和番茄用扁椭球，橙子用球。外观主体与碰撞几何共用同一 MJCF geom，果梗和萼片是质量为零的视觉装饰。物理参数入口为 `configs/fruits/catalog.json`，外观资产在 `assets/fruits/appearance.xml`。惯量按均匀实心椭球推导，密度等于质量除以体积。尺寸、质量、摩擦和力阈值为本仿真实验的工程估计。惯量由公式推导并与编译后模型数值核对，未做实物标定。机械臂 IK 参考、手指协同方向及触觉处理沿用 Day 3 的仿真标定。

固定相机分辨率为 960 × 720，安装位置、视场与方向见 `configs/sensors/workbench_rgbd.json`。每次采集保存 RGB PNG、以米为单位的光轴深度 NPY、16 位毫米深度 PNG、相机内外参和带检测框的 PNG。外参转为 OpenCV 光学坐标。相机几何约定参见 [MuJoCo 相机文档](https://mujoco.readthedocs.io/en/latest/modeling.html#cameras)。

算法对 RGB 做 HSV 和连通域分割，并用深度剔除桌面。轮廓给出像素中心、圆度和边界框。对反投影的表面点拟合底部接触桌面的轴对称椭球，再用色相、直径与高宽比分类。红苹果与红番茄共用红色候选分支，按尺寸和形状区分。质量分数由轮廓圆度和几何残差计算。深度和外参来自仿真，极小定位误差只描述这些无遮挡场景。体型相近的红色品种、严重遮挡、斜放、多个水果贴靠和其他光照条件仍可能误分类或无法拟合。

## 从视觉到手指控制

在 `vision` 模式，规划器接收图像推断的类别、世界中心和尺寸，用独立 MJCF 几何规划腕部接近、悬停和逐指预成形。颜色、尺寸或识别质量不明确时，入口在第一步仿真前停止。实体仿真沿用真实的自由刚体和接触。包覆阶段按五指法向力和对向接触判定稳定，抬升与搬运由腕部位移、指尖载荷和零桌面支撑确认，放置与静止由桌面反力及仿真接触位置计算的压力中心确认。类别估计选择对应工程限值和重量先验。

验收在物理日志上独立验证水果实际高度、移动、相对滑移、碰撞和静止速度。视觉控制使用虚拟指尖配对力、接触法向和桌面压力中心，后续接真实硬件需要相应传感器或独立状态估计。此版本在接近前采集固定相机图像，搬运时依赖机器人状态和触觉，未做持续视觉跟踪。

## 复现

在项目根目录运行。以下命令创建新的目录，既有输出可用于复核。

```bash
export PYTHONPATH=src
export MUJOCO_GL=osmesa
export LD_LIBRARY_PATH=/home/lyc/anaconda3/envs/fruit_mujoco/lib/osmesa
export LP_NUM_THREADS=4
py=/home/lyc/anaconda3/envs/fruit_mujoco/bin/python

# 如环境还没有 OpenCV
"$py" -m pip install 'opencv-python-headless==4.12.0.88'

root=$(mktemp -d outputs/sharpa/fruit_grasp_v2/day4_day5_repro_XXXXXX)
script=scripts/sharpa/fruit_grasp/multifruit_grasp.py
"$py" -B "$script" --fruit apple --output "$root/grasp_trials/apple_06"
"$py" -B "$script" --fruit orange --output "$root/grasp_trials/orange_03"
"$py" -B "$script" --fruit tomato --output "$root/grasp_trials/tomato_03"

"$py" -B scripts/sharpa/fruit_grasp/validate_rgbd.py \
  --template "$root/grasp_trials/orange_03/grasp.xml" --output "$root/perception/rgbd_02"

"$py" -B "$script" --fruit apple --mode vision --output "$root/vision_grasp/apple_clearance"
for fruit in orange tomato; do
  "$py" -B "$script" --fruit "$fruit" --mode vision --output "$root/vision_grasp/${fruit}_verified"
done
"$py" -B "$script" --fruit orange --mode vision --xy .555 .119 \
  --output "$root/vision_grasp/orange_shifted_verified"
# 预期退出码为 1，第一步物理仿真前停止
"$py" -B "$script" --fruit orange --mode vision --xy 1.40 .45 \
  --output "$root/vision_grasp/out_of_view_final"

"$py" -B scripts/sharpa/fruit_grasp/report_multifruit.py --root "$root"
"$py" -B scripts/sharpa/fruit_grasp/workbench_presentation.py --render-only \
  --output "$root/vision_grasp/orange_verified"
mkdir -p "$root/videos"
cp "$root/vision_grasp/orange_verified/panda_sharpa_wood_workbench.mp4" "$root/videos/orange_vision_tactile.mp4"
"$py" -B -m unittest discover -s tests -p 'test_rgbd_grasp.py'
"$py" -B -m unittest discover -s scripts/sharpa/fruit_grasp -p 'test_*.py'
```

官方运行的结果在 `outputs/sharpa/fruit_grasp_v2/day4_day5_combined/`。感知评估的首轮和再验使用历史木桌 XML 作为只读场景模板，并重新生成与物理步进水果；上面的命令也可用本轮独立抓取场景作为模板。

## 文件索引

- 新增目录内容为 `assets/fruits/appearance.xml`、`configs/fruits/catalog.json` 和 `configs/sensors/workbench_rgbd.json`。
- 新增 Python 模块为 `simulation/fruit_models.py`、`simulation/workbench_camera.py`、`perception/rgbd.py`、`planning/grasp_target.py` 及 `control/fruit_grasp.py`，位于 `src/fruit_sorting/`。
- 新增实验入口为 `multifruit_grasp.py`、`validate_rgbd.py` 和 `report_multifruit.py`，位于 `scripts/sharpa/fruit_grasp/`。
- 修改共享抓取代码 `run_grasp.py`、`grasp_roll_v2.py`、`grasp_humanlike.py`、`grasp_approach_scene.py` 和 `day3_hold.py`，增加可覆盖的规划和阶段条件。现有入口使用原默认条件。
- 新增 `tests/test_rgbd_grasp.py`，并在 `pyproject.toml` 增加可选视觉依赖。
