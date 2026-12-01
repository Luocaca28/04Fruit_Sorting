"""Render and edit the archived Day 9 nominal run for the mango showcase."""

import argparse
import csv
from collections import defaultdict
from contextlib import ExitStack
from dataclasses import dataclass
from functools import lru_cache
import json
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory

import mujoco
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from continuous_replay import ContinuousReplay, projected_pixel, read_rows
from single_scan_replay import DIGITS, PAIR_KEYS, camera, options


PROJECT = Path(__file__).resolve().parents[3]
DAY9 = PROJECT / "outputs/sharpa/mango_system_validation/day9"
RUN = DAY9 / "scenario_runs/nominal_tactile_5975e3716a0f"
OUTPUT = PROJECT / "outputs/sharpa/competition_showcase"
FPS = 30
WIDTH, HEIGHT = 1920, 1080
VIEW = (1420, 870)
ORIGIN = (0, 96)
BG = "#111a20"
PANEL = "#17252c"
INK = "#eef5f2"
MUTED = "#afc5c9"
RULE = "#35494e"
MANGO = "#ffc565"
TEAL = "#5ee2cb"
CORAL = "#ff9388"
DIGIT_COLORS = (MANGO, "#6edcf3", TEAL, "#a5b8ff", "#e0a6e8")
DIGIT_NAMES = ("拇指", "食指", "中指", "无名指", "小指")
ROUTES = dict(small=("小果规格箱", TEAL), reject=("剔除箱", CORAL), review=("原位复检", MANGO))
ORDER = (3, 1, 2)
PHASES = {
    "SCENE_SCAN": "固定相机扫描", "OPEN_APPROACH": "张手接近", "ALIGN_ABOVE": "对准果体",
    "SIZE_ESTIMATE": "尺寸估计", "PRESHAPE_AND_CLOSE": "按尺寸预成形", "PROBE": "小指轻触探测",
    "CONTACT_CONFIRMED": "确认首次接触", "WRAP": "五指包覆", "GRASP_STABLE": "抓持稳定核验",
    "LIFT": "自由抬升", "HOLD": "HOLD · 指力闭环", "TRANSPORT": "搬运至目标箱",
    "PLACE": "下放与承重转移", "RELEASE": "释放", "RETREAT": "撤离抓手",
    "VERIFY": "落区核验", "RETURN_HOME": "回到待机位", "COMPLETE": "标称流程完成",
}
CAPTIONS = {
    "SCENE_SCAN": "静态入料 · 固定 RGB-D 采集与外观筛查",
    "OPEN_APPROACH": "以张开的手形接近，给果体留出空间",
    "ALIGN_ABOVE": "腕部参考点对准 RGB-D 估计的目标",
    "SIZE_ESTIMATE": "由固定相机的深度与标定估计果体尺寸",
    "PRESHAPE_AND_CLOSE": "拇指与其余手指依次弯曲，形成包覆手形",
    "PROBE": "小指缓慢探触，指垫与果皮建立接触",
    "CONTACT_CONFIRMED": "记录首次有效法向接触",
    "WRAP": "逐指协调，建立五指包覆",
    "GRASP_STABLE": "核验指垫载荷与果体稳定性",
    "LIFT": "抬升果体，承重由台面转移至抓手",
    "HOLD": "腕部保持目标位置，五指分别按触觉反馈调节",
    "TRANSPORT": "按已授权分流路径搬运",
    "PLACE": "缓慢下放，观察承重由抓手转向台面",
    "RELEASE": "台面持续承重后张手释放",
    "RETREAT": "抓手张开并撤离托盘",
    "VERIFY": "核验果实静置轮廓与台面承重",
    "RETURN_HOME": "完成落区核验，回位并准备重扫",
    "COMPLETE": "两次落区核验通过，超限果保留在原位复检队列",
}
SHOTS = {"overview": "工位全景", "grasp": "五指跟拍", "hold": "包覆侧视", "place": "落放特写",
         "results": "分流结果"}
TRACK_SHOTS = {
    "ALIGN_ABOVE": "grasp", "SIZE_ESTIMATE": "grasp", "PRESHAPE_AND_CLOSE": "grasp",
    "PROBE": "grasp", "CONTACT_CONFIRMED": "grasp", "WRAP": "grasp",
    "GRASP_STABLE": "grasp", "LIFT": "hold", "HOLD": "hold", "PLACE": "place",
    "RELEASE": "place", "RETREAT": "place",
}
KEYS = {
    "industrial_preview.png": 1.1,
    "open_hand.png": 4.85,
    "fingertip_contact.png": 9.9,
    "grasp_hold.png": 15.5,
    "small_bin_placement.png": 25.1,
    "reject_bin_placement.png": 54.9,
    "sorting_result.png": 63.618,
}


@dataclass(frozen=True)
class Section:
    name: str
    seconds: int
    slide: str | None = None
    first_frame: int | None = None
    stride: int = 1

    def source_frames(self):
        return self.first_frame + self.stride * np.arange(self.seconds * FPS)


EDIT = (
    Section("产业背景与项目目标", 7, slide="opening.png"),
    Section("智能分拣工位", 6, first_frame=0),
    Section("RGB-D 视觉与合成外观缺陷", 10, slide="rgbd_detection.png"),
    Section("五指包覆与触觉闭环", 16, first_frame=180),
    Section("分装与落区核验", 13, first_frame=660),
    Section("缺陷果剔除与原位复检", 14, first_frame=1071, stride=2),
    Section("A/B 对比实验", 13, slide="ab_comparison.png"),
    Section("成果与验证范围", 11, slide="closing.png"),
)


def physical_samples(times):
    elapsed = times[-1] - times[0]
    desired = times[0] + np.arange(int(np.ceil(elapsed * FPS - 1e-9))) / FPS
    exact = np.searchsorted(times, desired + 1e-9, side="right") - 1
    return np.r_[exact, len(times) - 1]


def load(path):
    return json.loads(path.read_text(encoding="utf-8"))


@lru_cache
def font(size, bold=False, mono=False):
    if mono:
        file = "/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf"
        return ImageFont.truetype(file, size)
    weight = "Bold" if bold else "Regular"
    return ImageFont.truetype(f"/usr/share/fonts/opentype/noto/NotoSansCJK-{weight}.ttc", size, index=2)


def label(draw, x, y, text, size=23, color=INK, bold=False, anchor="lt", mono=False):
    draw.text((x, y), text, font=font(size, bold, mono), fill=color, anchor=anchor)


def chip(draw, x, y, text, color=INK, bg=BG, size=21):
    span = int(draw.textlength(text, font=font(size, True))) + 24
    draw.rounded_rectangle((x, y, x + span, y + size + 19), radius=7, fill=bg)
    label(draw, x + 12, y + 8, text, size, color, True)
    return span


def sharp_contacts(replay):
    """Return the strongest recorded positive-force point for each loaded digit and sample."""
    contacts = defaultdict(dict)
    timestamps = {value: index for index, value in enumerate(replay.times)}
    fruit_ids = {int(event["track_id"]): int(event["body_id"]) for event in replay.events
                 if event["phase"] == "TARGET_SELECT"}
    for track, body in fruit_ids.items():
        fruit = replay.base.body(body).name + "_collision"
        pads = {f"wave_left_{digit}_fingertip_collision": i for i, digit in enumerate(DIGITS)}
        path = replay.folder / f"track_{track:02d}/contact_pairs.csv"
        with path.open(newline="") as file:
            for row in csv.DictReader(file):
                geoms = (row["geom_a"], row["geom_b"])
                if fruit not in geoms:
                    continue
                finger = pads.get(geoms[1] if geoms[0] == fruit else geoms[0])
                force = float(row["normal_n"])
                if finger is None or force <= 0:
                    continue
                sample = timestamps[float(row["time_s"])]
                old = contacts[sample].get(finger)
                if old is None or force > old[0]:
                    point = np.array([float(row[f"point_m_{axis}"]) for axis in "xyz"])
                    contacts[sample][finger] = (force, point)
    return dict(contacts)


class Evidence(ContinuousReplay):
    def __init__(self, run):
        super().__init__(run)
        self.base = mujoco.MjModel.from_xml_path(str(run / "scene.xml"))
        self.events = read_rows(run / "events.csv")
        self.verified = {int(row["track_id"]): float(row["time_s"]) for row in self.events
                         if row["phase"] == "VERIFY"}
        self.scans = load(run / "vision_decisions.json")
        self.detections = {row["track_id"]: row for row in self.scans[0]["detections"]}
        self.contacts = sharp_contacts(self)
        self.fruit_bodies = {3: "fruit_01", 1: "fruit_02", 2: "fruit_03"}

    def queue(self, track, sample):
        row, instant = self.telemetry[sample], self.times[sample]
        if instant < self.scans[0]["time_s"] - 1e-9:
            return "待扫描"
        if track == 2:
            return "保留原位"
        if instant >= self.verified[track] - 1e-9:
            return "落区已核验"
        return "执行中" if row["selected_id"] == str(track) else "已授权 · 待处理"


def sample_geometry(model, data, replay, samples):
    """Extract world points once so camera smoothing leaves all physics samples untouched."""
    sites = [model.site("wave_wrist_site").id]
    sites += [model.site(f"wave_left_{digit}_fingertip").id for digit in DIGITS]
    fruit = {key: model.geom(name + "_visual").id for key, name in replay.fruit_bodies.items()}
    hand = np.empty((len(samples), len(sites), 3))
    targets = np.empty((len(samples), len(fruit), 3))
    for index, sample in enumerate(samples):
        data.qpos[:] = replay.positions[sample]
        mujoco.mj_kinematics(model, data)
        hand[index] = data.site_xpos[sites]
        targets[index] = data.geom_xpos[list(fruit.values())]
    return hand, targets


class Views:
    def __init__(self, replay, scene, stack):
        self.replay = replay
        self.model = mujoco.MjModel.from_xml_path(str(scene))
        self.data = mujoco.MjData(self.model)
        self.samples = physical_samples(replay.times)
        self.hand, self.targets = sample_geometry(self.model, self.data, replay, self.samples)
        self.model.vis.global_.offwidth, self.model.vis.global_.offheight = VIEW
        self.renderer = stack.enter_context(mujoco.Renderer(
            self.model, height=VIEW[1], width=VIEW[0], max_geom=2500))
        self.option = options()
        self.scan_tiles = [
            (scan["time_s"], self.scan_thumbnail(scan)) for scan in replay.scans if scan["detections"]]
        self.centers = {}
        for track in (3, 1):
            index = ORDER.index(track)
            fruit = self.targets[:, index]
            lower = np.minimum(self.hand.min(axis=1), fruit - [.049, .045, .037])
            upper = np.maximum(self.hand.max(axis=1), fruit + [.049, .045, .037])
            center = (lower + upper) * .5
            offsets = np.arange(-7, 8)
            kernel = np.exp(-.5 * (offsets / 3)**2)
            kernel /= kernel.sum()
            radius = np.linalg.norm((upper - lower) * .5, axis=1)
            channels = np.column_stack((center, radius))
            self.centers[track] = np.column_stack([np.convolve(
                np.pad(values, 7, mode="edge"), kernel, mode="valid") for values in channels.T])

    def view(self, frame, shot, track):
        if shot == "overview":
            t = frame / FPS
            u = min(max((t - .5) / 3.8, 0), 1)
            approach = u * u * (3 - 2 * u)
            return camera([.66, .10, .91 - .34 * approach], 3.2 - .72 * approach,
                          114 + 3.5 * np.sin(t / 14), -21 - 9 * approach)
        if shot == "results":
            return camera([.70, .145, .722], 1.14, 157, -70)
        x, y, z, radius = self.centers[track][frame]
        if shot == "place":
            return camera([x, y, z - .012], max(.43, 3.8 * radius), 213, -34)
        if shot == "hold":
            return camera([x, y, z], max(.39, 3.5 * radius), 173, -28)
        return camera([x, y, z], max(.39, 3.6 * radius), 221, -31)

    def pixels(self, frame):
        sample = int(self.samples[frame])
        row = self.replay.telemetry[sample]
        phase, track = row["phase"], int(row["selected_id"] or 0)
        shot = TRACK_SHOTS.get(phase, "overview") if track in (1, 3) else "overview"
        if phase == "COMPLETE":
            shot = "results"
        self.data.qpos[:] = self.replay.positions[sample]
        self.data.time = self.replay.times[sample]
        mujoco.mj_kinematics(self.model, self.data)
        mujoco.mj_comPos(self.model, self.data)
        self.renderer.update_scene(self.data, camera=self.view(frame, shot, track), scene_option=self.option)
        if shot not in ("overview", "results"):
            scene = self.renderer.scene
            for finger, (_, point) in self.replay.contacts.get(sample, {}).items():
                color = DIGIT_COLORS[finger]
                rgba = [int(color[i:i+2], 16) / 255 for i in (1, 3, 5)] + [1.]
                geom = scene.geoms[scene.ngeom]
                mujoco.mjv_initGeom(geom, mujoco.mjtGeom.mjGEOM_SPHERE, [.0031] * 3, point,
                                    np.eye(3).ravel(), rgba)
                geom.emission = .30
                geom.category = int(mujoco.mjtCatBit.mjCAT_DECOR)
                scene.ngeom += 1
        pixels = Image.fromarray(self.renderer.render())
        return pixels, sample, shot

    def industrial_preview(self):
        self.data.qpos[:] = self.replay.positions[self.samples[33]]
        mujoco.mj_kinematics(self.model, self.data)
        mujoco.mj_comPos(self.model, self.data)
        prev = (self.model.vis.global_.offwidth, self.model.vis.global_.offheight)
        self.model.vis.global_.offwidth, self.model.vis.global_.offheight = WIDTH, HEIGHT
        with mujoco.Renderer(self.model, height=HEIGHT, width=WIDTH) as renderer:
            view = camera([.62, .10, .86], 3.35, 115, -19)
            renderer.update_scene(self.data, camera=view, scene_option=self.option)
            image = Image.fromarray(renderer.render())
        self.model.vis.global_.offwidth, self.model.vis.global_.offheight = prev
        return image

    def scan_thumbnail(self, scan):
        with Image.open(self.replay.folder / scan["folder"] / "rgb.png") as source:
            tile = source.convert("RGB")
        scale = 428 / tile.width
        tile = tile.resize((428, round(tile.height * scale)), Image.Resampling.LANCZOS)
        draw = ImageDraw.Draw(tile)
        for item in scan["detections"]:
            x0, y0, x1, y1 = [round(value * scale) for value in item["bbox_xyxy"]]
            color = ROUTES[item["decision"]["bin"]][1]
            draw.rectangle((x0, y0, x1, y1), outline=color, width=2)
            chip(draw, x0, max(0, y0 - 30), f"T{item['track_id']:02d}", color, BG, 13)
        return tile

    def world_labels(self, draw, frame, sample, results):
        small = self.model.geom("bin_small_x0").pos.copy()
        reject = self.model.geom("bin_reject_x0").pos.copy()
        for point in (small, reject):
            point[0] = self.model.geom("bin_small_y0").pos[0]
        queue_open = self.replay.times[sample] >= self.replay.scans[0]["time_s"] - 1e-9
        items = [
            ("小果箱", small, TEAL, (-71, 49)),
            ("剔除箱", reject, CORAL, (37, -58)),
            ("复检 · 原位" if queue_open else "入料待检", self.targets[frame, 2], MANGO, (51, 15)),
        ]
        if not results:
            items.insert(0, ("入料 / RGB-D", [.445, .16, .724], TEAL, (-95, -18)))
        for text, point, color, (dx, dy) in items:
            pixel = projected_pixel(self.renderer.scene, np.asarray(point), VIEW)
            if pixel is None:
                continue
            x, y = pixel[0], pixel[1] + ORIGIN[1]
            tx, ty = x + dx, y + dy
            draw.line((x, y, tx + (10 if dx >= 0 else 55), ty + 22), fill=color, width=2)
            draw.ellipse((x - 4, y - 4, x + 4, y + 4), fill=color)
            chip(draw, tx, ty, text, color, "#19282d", 19)

    def frame(self, frame):
        render, sample, shot = self.pixels(frame)
        result = Image.new("RGB", (WIDTH, HEIGHT), BG)
        result.paste(render, ORIGIN)
        draw = ImageDraw.Draw(result)
        label(draw, 36, 21, "广西芒果  /  视觉—触觉智能分拣", 35, bold=True)
        label(draw, 38, 66, "PANDA  +  SHARPA WAVE    /    MUJOCO 仿真原型", 18, MUTED)
        label(draw, 1882, 25, f"SIM  {self.replay.times[sample]:06.3f} s", 30, TEAL, anchor="rt", mono=True)
        label(draw, 1882, 65, "DAY 9 · 标称物理归档回放", 18, MUTED, anchor="rt")
        chip(draw, 25, 116, SHOTS[shot], INK, PANEL)
        if shot in ("overview", "results"):
            self.world_labels(draw, frame, sample, shot == "results")
        else:
            chip(draw, 25, 169, "彩点 · 可见记录触点", TEAL, PANEL, 18)
        self.status_panel(result, draw, sample)
        self.queue_bar(draw, sample)
        return result, sample, shot

    def status_panel(self, image, draw, sample):
        row = self.replay.telemetry[sample]
        phase = row["phase"]
        track = int(row["selected_id"] or 0)
        x = 1450
        draw.rectangle((1420, 96, WIDTH, 966), fill=PANEL)
        draw.line((1420, 96, 1420, 966), fill=RULE, width=2)
        label(draw, x, 128, PHASES.get(phase, phase), 34, bold=True)
        if track:
            route_name, color = ROUTES[row["route"]]
            label(draw, x, 183, f"T{track:02d}  /  {route_name}", 23, color, True)
            label(draw, x, 218, f"长轴 {float(row['long_mm']):.1f} mm    短轴 {float(row['short_mm']):.1f} mm",
                  21, MUTED)
        else:
            label(draw, x, 183, "固定 RGB-D · 静态进料", 23, MUTED)
        draw.line((x, 265, 1878, 265), fill=RULE, width=2)
        instant = self.replay.times[sample]
        for scanned_at, tile in self.scan_tiles:
            if phase == "OPEN_APPROACH" and -1e-9 <= instant - scanned_at < 2.65:
                label(draw, x, 293, "RGB-D 检测框", 29, bold=True)
                label(draw, x, 335, f"原工位实际输入   /   {scanned_at:.3f} s", 20, MUTED)
                image.paste(tile, (x, 382))
                label(draw, x, 798, "青绿 规格   ·   珊瑚 剔除   ·   金色 复检", 19, MUTED)
                return
        label(draw, x, 293, "五指法向力", 29, bold=True)
        label(draw, x, 335, "指垫—果体接触对  /  N", 20, MUTED)
        if track:
            label(draw, 1878, 335, f"活跃 {row['active_count']}/{len(DIGITS)} 指", 20, TEAL, anchor="rt")
        for index, (digit, value, color) in enumerate(zip(DIGIT_NAMES, self.replay.paired[sample], DIGIT_COLORS)):
            y = 390 + 56 * index
            label(draw, x, y, digit, 21, color, True)
            draw.rounded_rectangle((x + 94, y + 7, x + 342, y + 17), radius=5, fill=RULE)
            if value > 0:
                end = x + 94 + max(3, 248 * min(value / 2.40, 1))
                draw.rounded_rectangle((x + 94, y + 7, end, y + 17), radius=5, fill=color)
            label(draw, 1878, y, f"{value:.2f}", 23, anchor="rt", mono=True)
        label(draw, x, 674, "条长标尺  0–2.40 N", 17, MUTED)
        draw.line((x, 707, 1878, 707), fill=RULE, width=2)
        for col, title, text in [
            (x, "果体相对腕部滑移", f"{float(row['slip_mm']):.2f} mm" if row["slip_mm"] else "—"),
            (1681, "目标台面承重", f"{float(row['table_normal_n']):.2f} N" if track else "—"),
        ]:
            label(draw, col, 733, title, 19, MUTED)
            label(draw, col, 767, text, 27, TEAL, True, mono=True)
        caption = CAPTIONS.get(phase, "")
        if len(caption) > 19:
            cut = next((i + 1 for i, char in enumerate(caption) if i >= 10 and char in "，、"), 18)
            caption = caption[:cut] + "\n" + caption[cut:]
        for index, line in enumerate(caption.splitlines()):
            label(draw, x, 858 + 34 * index, line, 23, INK)

    def queue_bar(self, draw, sample):
        draw.line((0, 966, WIDTH, 966), fill=RULE, width=2)
        for number, track in enumerate(ORDER):
            x = 35 + number * 640
            route = self.replay.detections[track]["decision"]["bin"]
            determined = self.replay.times[sample] >= self.replay.scans[0]["time_s"] - 1e-9
            title, color = ROUTES[route] if determined else ("待检目标", MUTED)
            if number:
                draw.line((x - 25, 987, x - 25, 1056), fill=RULE, width=2)
            draw.rounded_rectangle((x, 997, x + 7, 1046), radius=3, fill=color)
            label(draw, x + 23, 989, f"T{track:02d}   {title}" if determined else title, 23, color, True)
            state = self.replay.queue(track, sample)
            if route == "review" and state == "保留原位":
                state += "  ·  短轴加不确定度超过抓取上限"
            label(draw, x + 23, 1029, state, 21, MUTED)


def write_json(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def save_previews(views, output):
    records = {}
    for filename, seconds in KEYS.items():
        frame = min(int(np.ceil(seconds * FPS - 1e-9)), len(views.samples) - 1)
        if filename == "sorting_result.png":
            frame = len(views.samples) - 1
        pixels, sample, shot = views.frame(frame)
        if filename == "industrial_preview.png":
            pixels, shot = views.industrial_preview(), "establishing"
        pixels.save(output / filename)
        records[filename] = dict(frame=frame, sample_index=sample, time_s=float(views.replay.times[sample]),
                                 phase=views.replay.telemetry[sample]["phase"], camera=shot)
    write_json(output / "keyframes.json", records)


FRAME_FIELDS = (
    "frame", "video_pts_s", "sample_index", "sample_time_s", "shot", "contact_digits",
    "state", "phase", "selected_id", "route", "long_mm", "short_mm", "completed_count",
    "review_count", "active_count", "slip_mm", "table_normal_n", *PAIR_KEYS,
)
VIDEO_OPTIONS = ["-an", "-c:v", "libx264", "-preset", "fast", "-crf", "17", "-threads", "5",
                 "-pix_fmt", "yuv420p", "-movflags", "+faststart"]
RAW_OPTIONS = ["-f", "rawvideo", "-pixel_format", "rgb24",
               "-video_size", f"{WIDTH}x{HEIGHT}", "-framerate", str(FPS)]


def write_technical(views, output, ffmpeg):
    video = output / "technical_validation.mp4"
    ledger = video.with_suffix(".frames.csv")
    pending = video.with_suffix(".partial.mp4")
    pending_ledger = ledger.with_suffix(".partial.csv")
    command = [str(ffmpeg), "-hide_banner", "-loglevel", "error", "-y", *RAW_OPTIONS, "-i", "-",
               *VIDEO_OPTIONS, str(pending)]
    try:
        with subprocess.Popen(command, stdin=subprocess.PIPE) as encoder, pending_ledger.open("w", newline="") as file:
            writer = csv.DictWriter(file, FRAME_FIELDS)
            writer.writeheader()
            for frame in range(len(views.samples)):
                image, sample, shot = views.frame(frame)
                row = views.replay.telemetry[sample]
                writer.writerow(dict(frame=frame, video_pts_s=frame / FPS, sample_index=sample,
                                     sample_time_s=views.replay.times[sample], shot=shot,
                                     contact_digits=" ".join(DIGITS[k] for k in sorted(views.replay.contacts.get(sample, {})))
                                     if shot != "overview" else "",
                                     **{key: row[key] for key in FRAME_FIELDS[6:]}))
                encoder.stdin.write(image.tobytes())
                if (frame + 1) % 300 == 0:
                    print(f"MuJoCo rendered {frame + 1}/{len(views.samples)} frames", flush=True)
            encoder.stdin.close()
            if encoder.wait():
                raise RuntimeError("FFmpeg could not encode the technical video")
        pending.replace(video)
        pending_ledger.replace(ledger)
    finally:
        pending.unlink(missing_ok=True)
        pending_ledger.unlink(missing_ok=True)


def title_cards(output, run):
    preview = Image.open(output / "industrial_preview.png").convert("RGB")
    image = Image.new("RGB", (WIDTH, HEIGHT), BG)
    hero = preview.resize((1240, 698), Image.Resampling.LANCZOS)
    image.paste(hero, (680, 146))
    gradient = Image.new("RGBA", (440, HEIGHT))
    fade = np.tile(np.linspace(255, 0, 440, dtype=np.uint8), (HEIGHT, 1))
    gradient.paste(BG, (0, 0, 440, HEIGHT))
    gradient.putalpha(Image.fromarray(fade))
    image.paste(gradient, (680, 0), gradient)
    draw = ImageDraw.Draw(image)
    label(draw, 74, 95, "农业智能装备  /  参赛展示", 26, TEAL, True)
    draw.line((74, 153, 570, 153), fill=RULE, width=2)
    label(draw, 71, 236, "广西芒果", 101, MANGO, True)
    label(draw, 73, 378, "视觉—触觉", 82, INK, True)
    label(draw, 73, 491, "智能分拣系统", 82, INK, True)
    label(draw, 75, 656, "分级一致性 · 外观筛查 · 搬运碰伤风险", 26, MUTED)
    label(draw, 75, 735, "用 RGB-D 估计尺寸，用五指触觉闭环稳定抓持", 27, INK)
    label(draw, 75, 997, "MUJOCO 仿真原型    /    PANDA + SHARPA WAVE", 22, TEAL, True)
    image.save(output / "opening.png")

    result = Image.open(output / "sorting_result.png").convert("RGB")
    image = Image.new("RGB", (WIDTH, HEIGHT), BG)
    image.paste(result.crop((0, 96, 1420, 966)).resize((990, 607), Image.Resampling.LANCZOS), (930, 149))
    draw = ImageDraw.Draw(image)
    summary = load(run / "summary.json")
    num = summary["physical_completed"]
    total = summary["eligible_physical_count"]
    label(draw, 72, 67, "标称运行 · 分流结果", 45, bold=True)
    label(draw, 74, 166, f"{num} / {total}", 104, TEAL, True)
    label(draw, 79, 310, "获授权目标通过落区核验", 28, INK)
    for y, color, name, state in [
        (393, TEAL, "T03   小果规格箱", "落区核验通过"),
        (493, CORAL, "T01   合成缺陷剔除", "落区核验通过"),
        (593, MANGO, "T02   抓取范围超限", "原位复检 · 未授权搬运"),
    ]:
        draw.line((77, y - 13, 847, y - 13), fill=RULE, width=2)
        label(draw, 78, y, name, 27, color, True)
        label(draw, 840, y + 4, state, 23, MUTED, anchor="rt")
    draw.line((77, 810, 1840, 810), fill=RULE, width=2)
    label(draw, 78, 839, "验证范围", 29, MANGO, True)
    label(draw, 282, 839, "MuJoCo 仿真原型 · 正常果与剔除果为同一扫描几何的不同物理实例", 26, INK)
    label(draw, 282, 899, "紫斑为合成外观测试 · 复检为安全决策 · 目前未做实体机器人及真实广西芒果损伤测试", 26, MUTED)
    label(draw, 282, 964, "数据归档  /  Day 9 连续分拣  ·  Day 7–8 触觉对照", 23, TEAL)
    image.save(output / "closing.png")


def assemble_edit(output, run, ffmpeg):
    from showcase_ab import build_ab
    from showcase_vision import build_vision

    build_ab(PROJECT, output)
    build_vision(run, output)
    title_cards(output, run)
    source = output / "technical_validation.mp4"
    technical = read_rows(source.with_suffix(".frames.csv"))
    video = output / "competition_highlight.mp4"
    pending = video.with_suffix(".partial.mp4")
    edit_ledger = []
    frame_ledger = []
    head = [str(ffmpeg), "-hide_banner", "-loglevel", "error", "-y"]
    try:
        with TemporaryDirectory(prefix="mango-showcase-") as temp:
            directory = Path(temp)
            clips = []
            for number, section in enumerate(EDIT):
                count = section.seconds * FPS
                start = len(frame_ledger)
                clip = directory / f"{number:02d}.mp4"
                record = dict(section=section.name, start_s=start / FPS, end_s=(start + count) / FPS)
                if section.slide:
                    media = output / section.slide
                    record["slide"] = section.slide
                    record["scan_time_s"] = 2.0 if section.slide == "rgbd_detection.png" else None
                    command = ["-loop", "1", "-framerate", str(FPS), "-i", str(media)]
                    mappings = [{}] * count
                else:
                    frames = section.source_frames()
                    record.update(source_video=source.name, source_frame_first=int(frames[0]),
                                  source_frame_last=int(frames[-1]), playback_speed=section.stride)
                    command = ["-i", str(source)]
                    filters = [f"trim=start_frame={frames[0]}:end_frame={frames[-1] + 1}"]
                    if section.stride > 1:
                        filters += [f"select=not(mod(n\\,{section.stride}))"]
                    filters += [f"setpts=N/({FPS}*TB)"]
                    if section.stride > 1:
                        filters.append("drawtext=fontfile=/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf:"
                                       "text=2x:fontsize=25:fontcolor=0xffc565:box=1:boxborderw=10:"
                                       "boxcolor=0x17252c:x=1436:y=27")
                    command += ["-vf", ",".join(filters)]
                    mappings = [technical[index] for index in frames]
                for offset, row in enumerate(mappings):
                    frame = start + offset
                    frame_ledger.append(dict(frame=frame, video_pts_s=frame/FPS, section=section.name,
                                             slide=section.slide or "", technical_frame=row.get("frame", ""),
                                             sample_index=row.get("sample_index", ""),
                                             sample_time_s=row.get("sample_time_s", "")))
                subprocess.run([*head, *command, "-frames:v", str(count), *VIDEO_OPTIONS, str(clip)], check=True)
                clips.append(clip)
                edit_ledger.append(record)
            concat = directory / "concat.txt"
            concat.write_text("".join(f"file {clip.name}\n" for clip in clips))
            subprocess.run([*head, "-f", "concat", "-safe", "1", "-i", str(concat), "-c", "copy",
                            "-movflags", "+faststart", str(pending)], check=True)
        pending.replace(video)
        with video.with_suffix(".frames.csv").open("w", newline="") as file:
            writer = csv.DictWriter(file, frame_ledger[0].keys())
            writer.writeheader()
            writer.writerows(frame_ledger)
        write_json(video.with_suffix(".edit.json"), edit_ledger)
    finally:
        pending.unlink(missing_ok=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("all", "previews", "render", "edit"))
    parser.add_argument("--output", type=Path, default=OUTPUT)
    parser.add_argument("--run", type=Path, default=RUN)
    parser.add_argument("--ffmpeg", type=Path, default=Path("/home/lyc/anaconda3/envs/dff/bin/ffmpeg"))
    args = parser.parse_args()
    output, run = args.output.resolve(), args.run.resolve()
    output.mkdir(parents=True, exist_ok=True)
    if args.stage != "edit":
        from showcase_scene import build_scene
        scene = build_scene(run, output)
        replay = Evidence(run)
        with ExitStack() as stack:
            views = Views(replay, scene, stack)
            save_previews(views, output)
            if args.stage in ("all", "render"):
                write_technical(views, output, args.ffmpeg)
    if args.stage in ("all", "edit"):
        assemble_edit(output, run, args.ffmpeg)


if __name__ == "__main__":
    main()
