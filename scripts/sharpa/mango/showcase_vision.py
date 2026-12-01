"""Build the competition RGB-D slide from the archived nominal first scan."""

import argparse
from functools import lru_cache
import hashlib
import json
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont, ImageOps

from fruit_sorting.perception.mango_multitarget import detect_mangoes
from fruit_sorting.perception.rgbd import Camera

SIZE = (1920, 1080)
BG = "#111a20"
INK = "#eef5f2"
MUTED = "#a9bec1"
LINE = "#32454b"
PANEL = "#17252b"
MANGO = "#ffc565"
TEAL = "#5ee2cb"
CORAL = "#ff8e9b"
ROUTES = {
    "small": ("小果规格箱", TEAL),
    "reject": ("外观剔除箱", CORAL),
    "review": ("原位待复检", MANGO),
}
ORDER = ("small", "reject", "review")
FONT_DIR = Path("/usr/share/fonts/opentype/noto")
DEPTH_PALETTE = np.array([[31, 46, 57], [58, 94, 104], [95, 219, 197], [255, 199, 104]])


@lru_cache
def font(size, bold=False):
    suffix = "Bold" if bold else "Regular"
    return ImageFont.truetype(str(FONT_DIR / f"NotoSansCJK-{suffix}.ttc"), size, index=2)


def text(draw, at, value, size, fill=INK, bold=False, anchor="lt"):
    draw.text(at, value, fill=fill, font=font(size, bold), anchor=anchor)


def read_scan(run):
    decision_file = run / "vision_decisions.json"
    scan = json.loads(decision_file.read_text(encoding="utf-8"))[0]
    config_file = run / "experiment_config.json"
    config = json.loads(config_file.read_text(encoding="utf-8"))
    scan_dir = run / scan["folder"]
    rgb_file = scan_dir / "rgb.png"
    depth_file = scan_dir / "depth_m.npy"
    calibration_file = scan_dir / "calibration.json"
    calib = json.loads(calibration_file.read_text(encoding="utf-8"))
    optical = np.asarray(calib["optical_to_world"])
    camera = Camera(calib["width"], calib["height"], calib["K"][0][0], optical[:3, :3], optical[:3, 3])
    table_z = -calib["table_plane_world_m"][3]
    with Image.open(rgb_file) as picture:
        rgb = np.asarray(picture.convert("RGB"))
    depth = np.load(depth_file, allow_pickle=False)
    observed, masks = detect_mangoes(rgb, depth, camera, table_z, config["scan_rois_world_xy_m"])
    query = {tuple(row["bbox_xyxy"]): (row, mask) for row, mask in zip(observed, masks)}
    hue, sat, val = cv2.split(cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV))
    violet = (hue >= 128) & (hue <= 155) & (sat >= 98) & (val >= 33) & (val <= 195)
    defect_mask = None
    for row in scan["detections"]:
        rebuilt, mask = query[tuple(row["bbox_xyxy"])]
        for key in ("long_axis_m", "short_axis_m", "thickness_m", "uncertainty_m", "depth_occupancy", "quality"):
            if not np.isclose(row[key], rebuilt[key], atol=1e-10, rtol=0):
                raise ValueError(f"Archived track {row['track_id']} and reproduced measurement differ: {key}")
        region = violet & mask
        if np.count_nonzero(region) != row["violet_marker_pixels"]:
            raise ValueError(f"Archived track {row['track_id']} and reproduced violet pixel count differ")
        if row["appearance"] == "synthetic_defect":
            defect_mask = region
    if defect_mask is None:
        raise ValueError("The competition evidence expects the archived synthetic-defect track")
    v, u = np.indices(depth.shape)
    height = (camera.unproject(u, v, depth)[..., 2] - table_z) * 1000
    side_inputs = (decision_file, config_file, rgb_file, depth_file, calibration_file)
    return scan, config, Image.fromarray(rgb), height, defect_mask, side_inputs


def depth_colors(height_mm):
    height = np.nan_to_num(height_mm, nan=0)
    return np.uint8(np.stack([np.interp(height, [0, 20, 50, 80], colors) for colors in DEPTH_PALETTE.T], axis=-1))


def outline_defect(image, mask):
    tint = Image.new("RGB", image.size, "#ff5daa")
    blend = Image.blend(image, tint, 0.38)
    outline = cv2.dilate(mask.astype(np.uint8), np.ones((3, 3), np.uint8)).astype(bool) & ~mask
    marked = Image.composite(blend, image, Image.fromarray(mask))
    return Image.composite(Image.new("RGB", image.size, "#ff9dca"), marked, Image.fromarray(outline))


def draw_view(canvas, src, crop, at, detections):
    """Render a shared camera crop with archived pixel-space detection boxes."""
    x, y = at
    width, height = 541, 386
    scaled = src.crop(crop).resize((width, height), Image.Resampling.LANCZOS)
    canvas.paste(scaled, (x, y))
    draw = ImageDraw.Draw(canvas)
    sx = width / (crop[2] - crop[0])
    sy = height / (crop[3] - crop[1])
    draw.rectangle((x, y, x + width, y + height), outline=LINE, width=2)
    for det in detections:
        x0, y0, x1, y1 = det["bbox_xyxy"]
        box = (round(x + (x0 - crop[0]) * sx), round(y + (y0 - crop[1]) * sy),
               round(x + (x1 - crop[0]) * sx), round(y + (y1 - crop[1]) * sy))
        color = ROUTES[det["decision"]["bin"]][1]
        draw.rectangle(box, outline=color, width=3)
        tag = f"T{det['track_id']:02d}"
        draw.rounded_rectangle((box[0], box[1] - 27, box[0] + 55, box[1] + 2), radius=4, fill=color)
        text(draw, (box[0] + 27, box[1] - 21), tag, 17, BG, True, anchor="mt")


def draw_card(draw, y, row, config):
    x = 1242
    route = row["decision"]["bin"]
    label, color = ROUTES[route]
    draw.rounded_rectangle((x, y, 1854, y + 202), radius=14, fill=PANEL, outline=LINE, width=2)
    draw.rounded_rectangle((x + 19, y + 23, x + 90, y + 61), radius=5, fill=color)
    text(draw, (x + 54, y + 29), f"T{row['track_id']:02d}", 21, BG, True, anchor="mt")
    text(draw, (x + 105, y + 23), label, 32, color, True)
    authorized = "授权抓取" if row["decision"]["motion_authorized"] else "禁止抓取"
    text(draw, (1832, y + 30), authorized, 24, MUTED, anchor="rt")
    length, width, depth = [row[key] * 1000 for key in ("long_axis_m", "short_axis_m", "thickness_m")]
    text(draw, (x + 22, y + 82), f"{length:.1f} × {width:.1f} × {depth:.1f} mm", 33, bold=True)
    text(draw, (x + 22, y + 126), f"有效深度覆盖 {row['quality']:.2%}", 24, MUTED)
    if route == "review":
        limit = config["max_grasp_short_axis_m"] * 1000
        uncertainty = row["uncertainty_m"] * 1000
        detail = f"短轴 + 不确定度   {width:.1f} + {uncertainty:.1f} > {limit:.1f} mm"
    elif route == "reject":
        detail = f"合成紫斑 · {row['violet_marker_pixels']} 个匹配像素"
    else:
        cutoff = config["long_axis_cutoffs_m"][0] * 1000
        detail = f"长轴低于 {cutoff:.0f} mm 分级线 · 外观筛查通过"
    text(draw, (x + 22, y + 164), detail, 24, color)


def draw_marker_detail(canvas, rgb, marked, det):
    x0, y0, x1, y1 = det["bbox_xyxy"]
    crop = (x0 - 8, y0 - 4, x1 + 8, y1 + 4)
    draw = ImageDraw.Draw(canvas)
    draw.rounded_rectangle((66, 717, 1172, 962), radius=14, fill=PANEL, outline=LINE, width=2)
    for x, thumb, title in [(88, rgb, "原始 RGB"), (266, marked, "规则命中")]:
        detail = ImageOps.contain(thumb.crop(crop), (151, 167), Image.Resampling.LANCZOS)
        canvas.paste(detail, (x + (151 - detail.width) // 2, 743))
        text(draw, (x + 75, 923), title, 20, MUTED, anchor="mt")
    text(draw, (461, 755), "可见合成紫斑", 36, CORAL, True)
    text(draw, (461, 811), "在果体有效深度区域内按 HSV 阈值定位", 26)
    text(draw, (461, 860), "该标记用于验证外观分流逻辑", 24, MUTED)
    text(draw, (461, 905), "真实病害识别尚未验证", 24, MUTED)


def build_vision(run: Path, output: Path) -> Path:
    scan, config, rgb, height, defect_mask, side_inputs = read_scan(run)
    rows = {det["decision"]["bin"]: det for det in scan["detections"]}
    if set(rows) != set(ORDER) or len(rows) != len(scan["detections"]):
        raise ValueError("The competition slide expects one small, reject, and review track")
    x0 = min(row["bbox_xyxy"][0] for row in rows.values()) - 44
    x1 = max(row["bbox_xyxy"][2] for row in rows.values()) + 41
    y0 = min(row["bbox_xyxy"][1] for row in rows.values()) - 64
    y1 = y0 + round((x1 - x0) * 386 / 541)
    crop = (x0, y0, x1, y1)
    annotated_rgb = outline_defect(rgb, defect_mask)
    frame = Image.new("RGB", SIZE, BG)
    draw = ImageDraw.Draw(frame)
    draw.rectangle((66, 69, 109, 74), fill=TEAL)
    text(draw, (127, 60), "视觉感知", 27, TEAL, True)
    text(draw, (1854, 63), f"首次扫描   仿真 {scan['time_s']:.3f} s", 26, MUTED, anchor="rt")
    text(draw, (66, 114), "RGB-D 测量与外观分流", 67, bold=True)
    text(draw, (66, 213), "固定相机采集同一帧 RGB 与深度，估计果体尺寸并决定去向。", 28, MUTED)
    text(draw, (66, 287), "RGB  ·  检测框与轨迹编号", 26, bold=True)
    text(draw, (631, 287), "深度  ·  离台高度（mm）", 26, bold=True)
    text(draw, (1242, 287), "长轴 × 短轴 × 厚度", 26, bold=True)
    depth_bar = depth_colors(np.tile(np.linspace(0, 80, 130), (8, 1)))
    frame.paste(Image.fromarray(depth_bar), (984, 297))
    text(draw, (976, 293), "0", 18, MUTED, anchor="rt")
    text(draw, (1123, 293), "80+", 18, MUTED)
    draw_view(frame, annotated_rgb, crop, (66, 326), scan["detections"])
    draw_view(frame, Image.fromarray(depth_colors(height)), crop, (631, 326), scan["detections"])
    for index, route in enumerate(ORDER):
        draw_card(draw, 326 + index * 215, rows[route], config)
    draw_marker_detail(frame, rgb, annotated_rgb, rows["reject"])
    draw.line((66, 994, 1854, 994), fill=LINE, width=2)
    text(draw, (66, 1013), "MuJoCo 仿真原型  ·  有效深度覆盖表示测量质量", 22, MUTED)
    text(draw, (1854, 1013), f"DAY 9  /  {run.name}", 20, MUTED, anchor="rt")

    output.mkdir(parents=True, exist_ok=True)
    target = output / "rgbd_detection.png"
    frame.save(target)
    review = rows["review"]
    evidence = {
        "scan_time_s": scan["time_s"],
        "input_files_sha256": {str(file.relative_to(run)): hashlib.sha256(file.read_bytes()).hexdigest()
                               for file in side_inputs},
        "source_run": run.name,
        "camera_crop_xyxy": list(crop),
        "depth_preview": {"unit": "mm above calibrated table", "color_scale_mm": [0, 20, 50, 80]},
        "detections": scan["detections"],
        "quality_definition": "Valid-depth points divided by the connected-component area; zero on failed measurement.",
        "highlighted_violet_pixels": int(np.count_nonzero(defect_mask)),
        "synthetic_defect_mask": {
            "definition": "Archived detector valid above-table component intersected with the RGB-to-OpenCV-HSV predicate",
            "opencv_hue": [128, 155], "saturation_min": 98, "value": [33, 195],
            "outline": "One source pixel around the reproduced mask for legibility.",
        },
        "review_guard": {
            "track_id": review["track_id"], "short_axis_m": review["short_axis_m"],
            "uncertainty_m": review["uncertainty_m"], "limit_m": config["max_grasp_short_axis_m"],
            "motion_authorized": review["decision"]["motion_authorized"],
        },
    }
    (output / "rgbd_evidence.json").write_text(json.dumps(evidence, ensure_ascii=False, indent=2) + "\n",
                                               encoding="utf-8")
    return target


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    print(build_vision(args.run, args.output))


if __name__ == "__main__":
    main()
