"""Replay a continuous scanned-mango sorting run from its logged MuJoCo poses."""

import argparse
from contextlib import ExitStack
import csv
import json
from pathlib import Path
import shutil
import subprocess

import mujoco
import numpy as np
from PIL import Image, ImageDraw

from single_scan_replay import (
    BG, DIGITS, HEIGHT, INK, MAIN_SIZE, MUTED, PAIR_KEYS, PIP_ORIGIN, PIP_SIZE,
    RAW_KEYS, WIDTH, ForcePanel, camera, columns, font, options, read_rows, title, wrapped_lines,
)


DEFAULT_FPS = 20
TRACK_COLOR = "#7ee7cf"
OVERVIEW_ORIGIN = (0, 70)
MANIFEST_FIELDS = (
    "state", "phase", "selected_id", "route", "long_mm", "short_mm", "appearance",
    "completed_count", "review_count", "active_count", "table_normal_n", "warning",
    *RAW_KEYS, *PAIR_KEYS,
)


class ContinuousReplay:
    def __init__(self, folder):
        self.folder = folder
        summary_path = folder / "summary.json"
        self.summary = json.loads(summary_path.read_text()) if summary_path.exists() else {}
        self.telemetry = read_rows(folder / "telemetry.csv")
        with np.load(folder / "physics.npz", allow_pickle=False) as physics:
            self.times = physics["times"]
            self.positions = physics["qpos"]
        if self.times.ndim != 1 or not len(self.times):
            raise ValueError("Replay requires at least one physics sample")
        if not np.isfinite(self.times).all() or np.any(np.diff(self.times) <= 0):
            raise ValueError("Physics timestamps must be finite and strictly increasing")
        if self.positions.ndim != 2 or len(self.positions) != len(self.times):
            raise ValueError("Each physics timestamp must have one qpos row")
        if not np.isfinite(self.positions).all():
            raise ValueError("Physics qpos samples must be finite")
        csv_times = columns(self.telemetry, ["time_s"])[:, 0]
        if len(csv_times) != len(self.times) or not np.allclose(csv_times, self.times, rtol=0, atol=1e-9):
            raise ValueError("Force telemetry and physics must have matching timestamps")
        self.raw = columns(self.telemetry, RAW_KEYS)
        self.paired = columns(self.telemetry, PAIR_KEYS)
        if not np.isfinite(self.raw).all() or not np.isfinite(self.paired).all():
            raise ValueError("Recorded fingertip forces must be finite")
        self.soft_force_n = self.summary.get("soft_force_n")
        self.force_ceiling = 1.08 * max(1., self.soft_force_n or 0., float(self.raw.max()), float(self.paired.max()))
        self.error = self.summary.get("error") or ""
        outcomes = {True: "RUN PASSED", False: "RUN FAILED"}
        self.outcome = outcomes.get(self.summary.get("passed"), "PARTIAL RECORDING")
        if self.summary.get("observe_only") and not self.error:
            self.outcome = "OBSERVATION ONLY"

    def video_samples(self, fps):
        if len(self.times) == 1:
            return np.zeros(2 * fps, dtype=int)
        duration = self.times[-1] - self.times[0]
        elapsed = np.arange(int(np.ceil(duration * fps - 1e-9))) / fps
        samples = np.searchsorted(self.times, self.times[0] + elapsed + 1e-9, side="right") - 1
        # Hold a failed or partial endpoint visibly while its recorded clock stays fixed.
        tail_frames = 1 if self.summary.get("passed") is True else fps
        return np.r_[samples, np.repeat(len(self.times) - 1, tail_frames)]


def projected_pixel(scene, point, size):
    """Project a logged world position into a MuJoCo perspective render."""
    left, right = scene.camera
    relative = point - (left.pos + right.pos) / 2
    depth = relative @ left.forward
    if depth <= left.frustum_near:
        return None
    scale = size[1] / (left.frustum_top - left.frustum_bottom)
    projected = relative * left.frustum_near / depth
    center_x = (left.frustum_center + right.frustum_center) / 2
    center_y = (left.frustum_bottom + left.frustum_top) / 2
    x = size[0] / 2 + scale * (projected @ np.cross(left.forward, left.up) - center_x)
    y = size[1] / 2 - scale * (projected @ left.up - center_y)
    return float(x), float(y)


def mark_target(draw, scene, point, track, origin, size, typeface, radius):
    pixel = projected_pixel(scene, point, size)
    if pixel is None:
        return
    x, y = pixel
    if not (radius <= x < size[0] - radius and radius <= y < size[1] - radius):
        return
    x += origin[0]
    y += origin[1]
    bounds = (x - radius, y - radius, x + radius, y + radius)
    draw.ellipse(bounds, outline="#152c28", width=4)
    draw.ellipse(bounds, outline=TRACK_COLOR, width=2)
    label = f"Track {track}"
    text_width = draw.textlength(label, font=typeface)
    label_x = max(origin[0] + 4, min(x - text_width / 2, origin[0] + size[0] - text_width - 8))
    label_y = y - radius - 23 if y - origin[1] > radius + 26 else y + radius + 4
    draw.rounded_rectangle((label_x - 4, label_y - 2, label_x + text_width + 4, label_y + 14),
                           radius=3, fill="#172925")
    draw.text((label_x, label_y), label, font=typeface, fill=TRACK_COLOR)


def measurement(value):
    if value:
        number = float(value)
        if np.isfinite(number):
            return f"{number:.1f} mm"
    return "—"


class ContinuousViews:
    def __init__(self, replay, stack):
        self.replay = replay
        self.model = mujoco.MjModel.from_xml_path(str(replay.folder / "scene.xml"))
        if self.model.nq != replay.positions.shape[1]:
            raise ValueError("Logged qpos width does not match scene.xml")
        self.data = mujoco.MjData(self.model)
        self.model.vis.global_.offwidth, self.model.vis.global_.offheight = MAIN_SIZE
        self.full = stack.enter_context(mujoco.Renderer(self.model, height=MAIN_SIZE[1], width=MAIN_SIZE[0]))
        self.close = stack.enter_context(mujoco.Renderer(self.model, height=PIP_SIZE[1], width=PIP_SIZE[0]))
        self.overview = camera([.80, .12, .53], 2.35, 111, -35)
        self.tracking = camera([0, 0, 0], .40, 150, -54)
        self.options = options()
        self.wrist = self.model.site("wave_wrist_site").id
        self.tips = [self.model.site(f"wave_left_{digit}_fingertip").id for digit in DIGITS]
        self.small, self.label, self.heading = font(13), font(15, True), font(21, True)
        self.panel = ForcePanel(replay)

    def draw(self, sample):
        replay, data = self.replay, self.data
        row = replay.telemetry[sample]
        data.qpos[:] = replay.positions[sample]
        data.time = replay.times[sample]
        mujoco.mj_kinematics(self.model, data)
        mujoco.mj_comPos(self.model, data)

        track = row["selected_id"]
        body = int(row["selected_body_id"] or -1)
        target = data.xpos[body] if track and 0 < body < self.model.nbody else None
        self.full.update_scene(data, camera=self.overview, scene_option=self.options)
        self.full.scene.flags[mujoco.mjtRndFlag.mjRND_SHADOW] = 0
        main = self.full.render()

        hand_points = np.vstack((data.site_xpos[self.wrist], data.site_xpos[self.tips]))
        center = hand_points.mean(axis=0)
        close_target = target is not None and np.linalg.norm(center - target) < .22
        if close_target:
            hand_points = np.vstack((hand_points, target + [.04, 0, -.022], target + [-.04, 0, .026]))
            center = (hand_points.min(axis=0) + hand_points.max(axis=0)) / 2
        self.tracking.lookat[:] = center
        self.tracking.distance = max(.30, 3.8 * np.linalg.norm(hand_points - center, axis=1).max())
        self.close.update_scene(data, camera=self.tracking, scene_option=self.options)
        self.close.scene.flags[mujoco.mjtRndFlag.mjRND_SHADOW] = 0

        image = Image.new("RGB", (WIDTH, HEIGHT), BG)
        image.paste(Image.fromarray(main), OVERVIEW_ORIGIN)
        draw = ImageDraw.Draw(image)
        if target is not None:
            mark_target(draw, self.full.scene, target, track, OVERVIEW_ORIGIN, MAIN_SIZE, self.small, radius=13)
        px, py = PIP_ORIGIN
        pw, ph = PIP_SIZE
        draw.rounded_rectangle((px - 3, py - 26, px + pw + 2, py + ph + 2), radius=5, fill="#638799")
        draw.rectangle((px, py - 23, px + pw - 1, py), fill=BG)
        draw.text((px + 11, py - 22), "TRACKING HAND VIEW", font=self.small, fill=INK)
        image.paste(Image.fromarray(self.close.render()), PIP_ORIGIN)
        if target is not None:
            mark_target(draw, self.close.scene, target, track, PIP_ORIGIN, PIP_SIZE, self.small, radius=18)

        self.draw_status(draw, sample, row)
        self.panel.draw(image, sample)
        return image

    def draw_status(self, draw, sample, row):
        draw.text((18, 10), "CONTINUOUS MANGO SORTING", font=self.heading, fill=INK)
        draw.text((825, 13), f"{self.replay.times[sample]:.3f} s", anchor="ra", font=self.heading, fill=INK)
        draw.text((825, 39), title(row["phase"]), anchor="ra", font=self.small, fill=MUTED)
        state = title(row["state"])
        draw.text((19, 40), f"{state}   ·   Sorted {row['completed_count']}   ·   Review {row['review_count']}",
                  font=self.small, fill=MUTED)

        terminal = sample == len(self.replay.times) - 1
        failed = terminal and self.replay.outcome == "RUN FAILED"
        draw.rectangle((0, 626, MAIN_SIZE[0] - 1, HEIGHT), fill="#5b3036" if failed else "#1a2a37")
        track = row["selected_id"]
        route = title(row["route"]) if row["route"] else "—"
        status = f"VISUAL TRACK  {track}   ·   ROUTE  {route}" if track else "NO ACTIVE VISUAL TRACK"
        if terminal:
            status += f"   ·   {self.replay.outcome}"
        draw.text((19, 634), status, font=self.label, fill=INK)
        if track:
            long_axis, short_axis = measurement(row["long_mm"]), measurement(row["short_mm"])
            appearance = title(row["appearance"]) if row["appearance"] else "—"
            details = f"RGB-D   Long {long_axis}   ·   Short {short_axis}   ·   Appearance {appearance}"
            draw.text((19, 657), details, font=self.small, fill=TRACK_COLOR)
        reason = (self.replay.error if terminal else "") or row["warning"]
        if not reason and terminal and self.replay.outcome != "RUN PASSED":
            reason = "Last recorded physics sample"
        for i, line in enumerate(wrapped_lines(draw, reason, self.small, 806)[:2]):
            draw.text((19, 677 + 17 * i), line, font=self.small, fill=INK)


def write_video(replay, ffmpeg, fps, output=None):
    output = replay.folder if output is None else output
    output.mkdir(parents=True, exist_ok=True)
    target = output / "continuous_sorting.mp4"
    pending = output / "continuous_sorting.tmp.mp4"
    manifest = output / "continuous_sorting_frames.csv"
    pending_manifest = output / "continuous_sorting_frames.tmp.csv"
    command = [str(ffmpeg), "-hide_banner", "-loglevel", "error", "-y", "-f", "rawvideo",
               "-pixel_format", "rgb24", "-video_size", f"{WIDTH}x{HEIGHT}", "-framerate", str(fps),
               "-i", "-", "-an", "-c:v", "libx264", "-threads", "3", "-preset", "fast", "-crf", "18",
               "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(pending)]
    samples = replay.video_samples(fps)
    try:
        with ExitStack() as stack:
            views = ContinuousViews(replay, stack)
            encoder = stack.enter_context(subprocess.Popen(command, stdin=subprocess.PIPE))
            handle = stack.enter_context(pending_manifest.open("w", newline=""))
            keys = ("frame", "video_pts_s", "sample_index", "sample_time_s", "overview_sample_time_s",
                    "pip_sample_time_s", *MANIFEST_FIELDS)
            writer = csv.DictWriter(handle, fieldnames=keys)
            writer.writeheader()
            previous = None
            for frame, sample in enumerate(samples):
                if sample != previous:
                    pixels = views.draw(sample).tobytes()
                    previous = sample
                encoder.stdin.write(pixels)
                time = replay.times[sample]
                row = replay.telemetry[sample]
                writer.writerow(dict(frame=frame, video_pts_s=frame / fps, sample_index=sample, sample_time_s=time,
                                     overview_sample_time_s=time, pip_sample_time_s=time,
                                     **{key: row[key] for key in MANIFEST_FIELDS}))
                if (frame + 1) % (fps * 5) == 0:
                    print(f"Rendered {frame + 1}/{len(samples)} frames", flush=True)
            encoder.stdin.close()
            if encoder.wait():
                raise RuntimeError(f"FFmpeg exited with status {encoder.returncode}")
        pending.replace(target)
        pending_manifest.replace(manifest)
    finally:
        pending.unlink(missing_ok=True)
        pending_manifest.unlink(missing_ok=True)
    return target, manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path, help="run folder with scene.xml, physics.npz, and telemetry.csv")
    parser.add_argument("--output", type=Path, help="write the replay and frame manifest to this directory")
    parser.add_argument("--ffmpeg", default=shutil.which("ffmpeg"), help="FFmpeg executable")
    parser.add_argument("--fps", type=int, default=DEFAULT_FPS, help="video frame rate (default: %(default)s)")
    args = parser.parse_args()
    if not args.ffmpeg:
        parser.error("FFmpeg is required. Pass its executable path with --ffmpeg.")
    if args.fps <= 0:
        parser.error("--fps must be positive")
    for path in write_video(ContinuousReplay(args.run), args.ffmpeg, args.fps, args.output):
        print(path)


if __name__ == "__main__":
    main()
