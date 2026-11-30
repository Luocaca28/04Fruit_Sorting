"""Replay a single scanned-mango trial and export synchronized diagnostics."""

import argparse
from collections import Counter
from contextlib import ExitStack
import csv
import json
from pathlib import Path
import shutil
import subprocess

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import mujoco
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from fruit_sorting.simulation.real_mango_scene import camera, options


DIGITS = ("thumb", "index", "middle", "ring", "pinky")
RAW_KEYS = [f"touch_{digit}_n" for digit in DIGITS]
PAIR_KEYS = [f"normal_{digit}_n" for digit in DIGITS]
COLORS = ("#ffb174", "#ffcf68", "#74dfbc", "#87caff", "#d2adff")
WIDTH, HEIGHT, FPS = 1280, 720, 30
MAIN_SIZE = (844, 552)
PIP_SIZE = (320, 182)
PIP_ORIGIN = (510, 432)
BG, INK, MUTED = "#111b25", "#f1f5f7", "#b4c7d2"
PAIR_COLOR = "#c4d3dd"


def read_rows(path):
    with path.open(newline="") as handle:
        return list(csv.DictReader(handle))


def columns(rows, keys):
    return np.column_stack([np.asarray([row[key] for row in rows], dtype=float) for key in keys])


def derived_signal(rows, key):
    # A guard can end a tick after the physics and force logs are written.
    return np.asarray([row.get(key) or "nan" for row in rows], dtype=float)


def title(text):
    return text.replace("_", " ").upper()


class TrialReplay:
    def __init__(self, folder):
        self.folder = folder
        self.metadata = json.loads((folder / "metrics.json").read_text())
        self.route = self.metadata.get("route") or {}
        self.destination = title(self.route.get("bin", "unassigned"))
        self.error = self.metadata.get("error", "")
        self.trajectory = read_rows(folder / "grasp_trajectory.csv")
        self.telemetry = read_rows(folder / "grasp_contact_force.csv")
        self.events = read_rows(folder / "grasp_events.csv")
        self.times = columns(self.trajectory, ["time_s"])[:, 0]
        if not len(self.times):
            raise ValueError("Trial has no recorded physics samples")
        if not np.array_equal(self.times, columns(self.telemetry, ["time_s"])[:, 0]):
            raise ValueError("Trajectory and force samples must have identical timestamps")
        if not np.isfinite(self.times).all() or np.any(np.diff(self.times) <= 0):
            raise ValueError("Physics sample timestamps must be finite and strictly increasing")
        self.raw = columns(self.telemetry, RAW_KEYS)
        self.paired = columns(self.telemetry, PAIR_KEYS)
        pair_path = folder / "grasp_contact_pairs.csv"
        self.contacts = Counter(float(row["time_s"]) for row in read_rows(pair_path)
                                if float(row["normal_n"]) > 0) if pair_path.exists() else Counter()
        config_path = folder / "trial_config.json"
        config = json.loads(config_path.read_text()).get("controller", {}) if config_path.exists() else {}
        self.soft_force_n = config.get("soft_force_n")
        self.abort_force_n = config.get("abort_force_n")
        self.force_ceiling = max(1., self.abort_force_n or 0., np.nanmax(self.raw), np.nanmax(self.paired)) * 1.08
        self.still = len(self.times) == 1
        self.planned = any(event["event"] == "planned" for event in self.events)
        if self.metadata.get("passed"):
            self.outcome = "PASSED"
        elif self.planned:
            self.outcome = "PLAN ONLY"
        elif self.still and self.route.get("motion_authorized") is False:
            self.outcome = "SAFE STOP BEFORE MOTION"
        else:
            self.outcome = "TRIAL FAILED"
        self.failure_time = next((float(event["time_s"]) for event in self.events
                                  if event["event"] == "failure"), None)
        if self.failure_time is None and self.error:
            self.failure_time = self.times[-1]

    def open_model(self):
        model = mujoco.MjModel.from_xml_path(str(self.folder / "grasp.xml"))
        data = mujoco.MjData(model)
        positions = np.repeat(model.qpos0[None, :], len(self.times), axis=0)
        fruit_body = model.body("test_fruit")
        fruit_joint = int(fruit_body.jntadr[0])
        fruit_address = model.jnt_qposadr[fruit_joint]
        fruit_keys = [f"ball_m_{axis}" for axis in "xyz"] + [f"ball_quat_{axis}" for axis in "wxyz"]
        positions[:, fruit_address:fruit_address + 7] = columns(self.trajectory, fruit_keys)
        for joint_id in range(model.njnt):
            if joint_id == fruit_joint:
                continue
            joint = model.joint(joint_id)
            index = model.jnt_qposadr[joint_id]
            positions[:, index] = columns(self.trajectory, [f"qpos_{joint.name}_rad"])[:, 0]
        return model, data, positions

    def video_samples(self):
        if self.still:
            return np.zeros(2 * FPS, dtype=int)
        timeline = np.arange(0., self.times[-1] - self.times[0], 1 / FPS) + self.times[0]
        samples = np.searchsorted(self.times, timeline + 1e-10, side="right") - 1
        tail_frames = FPS if self.outcome == "TRIAL FAILED" else 1
        return np.r_[samples, np.repeat(len(self.times) - 1, tail_frames)]


def font(size, bold=False):
    name = "DejaVuSans-Bold.ttf" if bold else "DejaVuSans.ttf"
    return ImageFont.truetype(name, size)


def wrapped_lines(draw, message, typeface, width):
    lines, line = [], ""
    for word in message.split():
        candidate = f"{line} {word}".strip()
        if line and draw.textlength(candidate, font=typeface) > width:
            lines.append(line)
            line = word
        else:
            line = candidate
    return lines + [line] if line else lines


class ForcePanel:
    def __init__(self, replay):
        self.replay = replay
        self.small, self.label, self.heading = font(12), font(15, True), font(19, True)
        self.x0, self.x1 = 870, 1258
        self.width = self.x1 - self.x0
        plot_span = replay.times[-1] - replay.times[0]
        self.x = self.x0 + np.round((replay.times - replay.times[0]) / max(plot_span, 1e-9) * self.width)
        self.traces = []
        self.base = Image.new("RGB", (WIDTH - MAIN_SIZE[0], HEIGHT), BG)
        draw = ImageDraw.Draw(self.base)
        x = self.x0 - MAIN_SIZE[0]
        draw.text((x, 18), "FIVE-FINGER FORCE", font=self.heading, fill=INK)
        draw.text((x, 46), "Color  Raw touch     White  Mango-pair normal", font=self.small, fill=MUTED)
        draw.text((x, 67), f"Shared scale  0–{replay.force_ceiling:.1f} N", font=self.small, fill=MUTED)
        for digit_index, digit in enumerate(DIGITS):
            y = 95 + 111 * digit_index
            traces = []
            for values, color, width in ((replay.paired, PAIR_COLOR, 3), (replay.raw, COLORS[digit_index], 1)):
                coordinates = y + 82 - 58 * values[:, digit_index] / replay.force_ceiling
                traces.append((list(zip(self.x, coordinates)), color, width))
            self.traces.append(traces)
            draw.text((x, y), digit.upper(), font=self.label, fill=COLORS[digit_index])
            draw.rectangle((x, y + 24, x + self.width, y + 82), fill="#1b2a38", outline="#405568")
            if replay.soft_force_n is not None:
                limit = y + 82 - 58 * replay.soft_force_n / replay.force_ceiling
                for left in range(x + 1, x + self.width, 10):
                    draw.line((left, limit, min(left + 5, x + self.width), limit), fill="#996762")
        end = f"{replay.times[-1]:.2f} s"
        draw.text((x, 637), f"{replay.times[0]:.2f} s", font=self.small, fill=MUTED)
        draw.text((x + self.width, 637), end, anchor="ra", font=self.small, fill=MUTED)
        if replay.soft_force_n is not None:
            draw.text((x, 659), f"Dashes  {replay.soft_force_n:g} N soft limit", font=self.small, fill=MUTED)

    def draw(self, image, sample):
        image.paste(self.base, (MAIN_SIZE[0], 0))
        draw = ImageDraw.Draw(image)
        row = self.replay.telemetry[sample]
        for digit in range(len(DIGITS)):
            y = 95 + 111 * digit
            draw.line((self.x[sample], y + 24, self.x[sample], y + 82), fill="#6b879b")
            for points, color, line_width in self.traces[digit]:
                if sample:
                    draw.line(points[:sample + 1], fill=color, width=line_width)
                else:
                    x, dot_y = points[sample]
                    draw.ellipse((x - 2, dot_y - 2, x + 2, dot_y + 2), fill=color)
            text = f"Raw {self.replay.raw[sample, digit]:.2f} N    Paired {self.replay.paired[sample, digit]:.2f} N"
            draw.text((self.x0, y + 86), text, fill=MUTED, font=self.small)
        draw.text((self.x0, 685), f"Active pads  {row['active_count']}/5    Table support  {float(row['table_normal_n']):.2f} N",
                  font=self.small, fill=INK)


class ReplayViews:
    def __init__(self, replay, stack):
        self.model, self.data, self.positions = replay.open_model()
        self.replay = replay
        self.model.vis.global_.offwidth = MAIN_SIZE[0]
        self.model.vis.global_.offheight = MAIN_SIZE[1]
        self.model.vis.quality.shadowsize = 1024
        self.full = stack.enter_context(mujoco.Renderer(self.model, height=MAIN_SIZE[1], width=MAIN_SIZE[0]))
        self.close = stack.enter_context(mujoco.Renderer(self.model, height=PIP_SIZE[1], width=PIP_SIZE[0]))
        self.overview = camera([.80, .12, .53], 2.35, 111, -35)
        self.tracking = camera([0, 0, 0], .40, 150, -54)
        self.options = options()
        self.fruit = self.model.body("test_fruit").id
        self.wrist = self.model.site("wave_wrist_site").id
        self.tips = [self.model.site(f"wave_left_{digit}_fingertip").id for digit in DIGITS]
        self.small, self.label, self.heading = font(13), font(15, True), font(21, True)
        self.panel = ForcePanel(replay)

    def draw(self, sample):
        r, d = self.replay, self.data
        d.qpos[:] = self.positions[sample]
        d.time = r.times[sample]
        mujoco.mj_kinematics(self.model, d)
        mujoco.mj_comPos(self.model, d)
        self.full.update_scene(d, camera=self.overview, scene_option=self.options)
        self.full.scene.flags[mujoco.mjtRndFlag.mjRND_SHADOW] = 0
        main = self.full.render()
        wrist, fingertips, mango = d.site_xpos[self.wrist], d.site_xpos[self.tips], d.xpos[self.fruit]
        hand_points = np.vstack((wrist, fingertips))
        center = hand_points.mean(axis=0)
        # Keep the hand in frame throughout. Widen the inset when the mango is close enough to include.
        if np.linalg.norm(center - mango) < .22:
            hand_points = np.vstack((hand_points, mango + [.04, 0, -.022], mango + [-.04, 0, .026]))
            center = (hand_points.min(axis=0) + hand_points.max(axis=0)) / 2
        spread = np.linalg.norm(hand_points - center, axis=1).max()
        self.tracking.lookat[:] = center
        self.tracking.distance = max(.30, spread * 3.8)
        self.close.update_scene(d, camera=self.tracking, scene_option=self.options)
        self.close.scene.flags[mujoco.mjtRndFlag.mjRND_SHADOW] = 0
        inset = self.close.render()
        image = Image.new("RGB", (WIDTH, HEIGHT), BG)
        image.paste(Image.fromarray(main), (0, 70))
        px, py = PIP_ORIGIN
        pw, ph = PIP_SIZE
        draw = ImageDraw.Draw(image)
        draw.rounded_rectangle((px - 3, py - 26, px + pw + 2, py + ph + 2), radius=5, fill="#638799")
        draw.rectangle((px, py - 23, px + pw - 1, py), fill=BG)
        draw.text((px + 11, py - 22), "TRACKING HAND VIEW", font=self.small, fill=INK)
        image.paste(Image.fromarray(inset), (px, py))
        draw.text((18, 10), "SCANNED MANGO  /  PANDA + SHARPA WAVE", font=self.heading, fill=INK)
        marker = "SYNTHETIC DEFECT MARKER" if r.metadata.get("synthetic_defect") else "NO SYNTHETIC MARKER"
        draw.text((19, 39), f"{r.metadata['specimen']}  ·  {r.metadata['run_id']}  ·  {marker}",
                  font=self.small, fill=MUTED)
        state = r.trajectory[sample]["phase"]
        draw.text((825, 13), f"{r.times[sample]:.3f} s", anchor="ra", font=self.heading, fill=INK)
        draw.text((825, 39), title(state), anchor="ra", font=self.small, fill=MUTED)
        terminal = sample == len(r.times) - 1
        stopped = r.failure_time is not None and r.times[sample] >= r.failure_time - 1e-10
        footer_color = "#5b3036" if stopped else "#1a2a37"
        draw.rectangle((0, 626, MAIN_SIZE[0] - 1, HEIGHT), fill=footer_color)
        route_flag = "MOTION BLOCKED" if r.route.get("motion_authorized") is False else "TARGET BIN"
        status = f"{route_flag}  {r.destination}"
        if stopped or terminal:
            status += f"   ·   {r.outcome}"
        draw.text((19, 635), status, font=self.label, fill=INK)
        reason = r.error if stopped else r.telemetry[sample].get("warning") or r.route.get("reason", "")
        if reason:
            for i, line in enumerate(wrapped_lines(draw, reason, self.small, 806)[:2]):
                draw.text((19, 659 + 17 * i), line, font=self.small, fill=INK)
        if r.still:
            draw.text((19, 697), "Still frame · one recorded physics sample", font=self.small, fill=MUTED)
        elif stopped and terminal:
            draw.text((19, 697), "Last recorded physics sample", font=self.small, fill=MUTED)
        self.panel.draw(image, sample)
        return image


def write_video(replay, ffmpeg):
    folder = replay.folder
    target = folder / "grasp_replay.mp4"
    pending = folder / "grasp_replay.tmp.mp4"
    command = [str(ffmpeg), "-hide_banner", "-loglevel", "error", "-y", "-f", "rawvideo",
               "-pixel_format", "rgb24", "-video_size", f"{WIDTH}x{HEIGHT}", "-framerate", str(FPS),
               "-i", "-", "-an", "-c:v", "libx264", "-threads", "3", "-preset", "fast", "-crf", "18",
               "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(pending)]
    samples = replay.video_samples()
    records = []
    try:
        with ExitStack() as stack:
            views = ReplayViews(replay, stack)
            encoder = stack.enter_context(subprocess.Popen(command, stdin=subprocess.PIPE))
            previous = None
            for frame, sample in enumerate(samples):
                if sample != previous:
                    pixels = views.draw(sample).tobytes()
                    previous = sample
                encoder.stdin.write(pixels)
                row = replay.telemetry[sample]
                time = replay.times[sample]
                records.append(dict(frame=frame, video_pts_s=frame / FPS, sample_time_s=time,
                                    sample_index=sample, phase=replay.trajectory[sample]["phase"],
                                    active_pads=row["active_count"], table_support_n=row["table_normal_n"],
                                    terminal_outcome=replay.outcome if sample == len(replay.times) - 1 else "",
                                    positive_logged_contact_pairs=replay.contacts[time],
                                    **{key: row[key] for key in RAW_KEYS + PAIR_KEYS}))
            encoder.stdin.close()
            if encoder.wait():
                raise RuntimeError(f"FFmpeg exited with status {encoder.returncode}")
        pending.replace(target)
    finally:
        pending.unlink(missing_ok=True)
    with (folder / "grasp_replay_frames.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=records[0].keys())
        writer.writeheader()
        writer.writerows(records)
    return target


def plot_header(replay, figure, caption):
    figure.suptitle(f"{caption}  |  {replay.metadata['run_id']}", fontsize=16, fontweight="bold")
    subtitle = f"{replay.metadata['specimen']}  ·  Target {replay.destination}  ·  {replay.outcome}"
    if replay.still:
        subtitle += "  ·  One recorded physics sample"
    figure.text(.5, .94, subtitle, ha="center", fontsize=9, color="#3a4d5b")


def decorate_plot(replay, axes):
    # The trajectory records the effective phase when zero-time events overlap.
    previous = replay.trajectory[0]["phase"]
    changes = []
    for i, row in enumerate(replay.trajectory[1:], 1):
        if row["phase"] != previous:
            previous = row["phase"]
            changes.append((replay.times[i], previous))
    for axis in axes:
        axis.grid(axis="y", color="#e1e9ef", linewidth=.8)
        axis.spines[["top", "right"]].set_visible(False)
        for time, _ in changes:
            axis.axvline(time, color="#9eafbb", linestyle=":", linewidth=.8, alpha=.7)
        if replay.failure_time is not None:
            axis.axvline(replay.failure_time, color="#c84952", linewidth=1., alpha=.85)
    for i, (time, phase) in enumerate(changes):
        axes[0].annotate(title(phase).title(), (time, 1.), xycoords=("data", "axes fraction"),
                         xytext=(2, -4 - 11 * (i % 2)), textcoords="offset points", va="top", fontsize=6,
                         bbox={"facecolor": "white", "edgecolor": "none", "alpha": .8, "pad": 1})
    if replay.still:
        axes[-1].set_xlim(replay.times[0] - .5, replay.times[0] + .5)
        axes[-1].set_xticks(replay.times)
    if replay.failure_time is not None:
        axes[-1].annotate("Recorded stop", (replay.failure_time, .03), xycoords=("data", "axes fraction"),
                          xytext=(-3, 1), textcoords="offset points", ha="right", fontsize=8, color="#a22d37")
    axes[-1].set_xlabel("Recorded simulation time (s)")


def write_plots(replay):
    marker = "o" if replay.still else None
    force_path = replay.folder / "grasp_force.png"
    diagnostic_path = replay.folder / "grasp_slip_posture_support.png"
    figure, axes = plt.subplots(5, 1, figsize=(11., 8.1), sharex=True)
    figure.subplots_adjust(left=.105, right=.965, top=.875, bottom=.08, hspace=.20)
    plot_header(replay, figure, "Five-finger force")
    for digit, axis in enumerate(axes):
        axis.plot(replay.times, replay.raw[:, digit], color="#be633b", label="Raw touch", marker=marker, linewidth=1.3)
        axis.plot(replay.times, replay.paired[:, digit], color="#146c94", linestyle="--", label="Mango-pair normal",
                  marker="x" if replay.still else None, linewidth=1.3)
        if replay.soft_force_n is not None:
            axis.axhline(replay.soft_force_n, color="#7c5374", linewidth=.8, linestyle=":", label="Soft force limit")
        axis.set_ylabel(f"{DIGITS[digit].title()}\n(N)")
        axis.set_ylim(-.04 * replay.force_ceiling, replay.force_ceiling)
    decorate_plot(replay, axes)
    axes[0].legend(loc="lower right", bbox_to_anchor=(1., 1.02), ncol=3, fontsize=8, frameon=False)
    figure.savefig(force_path, dpi=145)
    plt.close(figure)

    figure, axes = plt.subplots(4, 1, figsize=(11., 8.), sharex=True)
    figure.subplots_adjust(left=.105, right=.965, top=.88, bottom=.085, hspace=.34)
    plot_header(replay, figure, "Slip, fruit posture and support")
    slip_phase = np.array([row["phase"] in {"LIFT", "HOLD", "TRANSPORT", "PLACE"} for row in replay.trajectory])
    if slip_phase.any():
        slip = np.where(slip_phase, derived_signal(replay.telemetry, "relative_slip_mm"), np.nan)
        axes[0].plot(replay.times, slip, label="Wrist-relative slip", color="#256c93", marker=marker)
    xy_shift = derived_signal(replay.telemetry, "ball_xy_shift_mm")
    axes[0].plot(replay.times, xy_shift, label="World XY shift", color="#b56846", marker=marker)
    axes[0].set_ylabel("Distance (mm)")
    axes[1].plot(replay.times, derived_signal(replay.telemetry, "ball_rotation_deg"),
                 label="Rotation from initial orientation", color="#156d73", marker=marker)
    axes[1].set_ylabel("Rotation (°)")
    axes[2].plot(replay.times, columns(replay.telemetry, ["ball_clearance_mm"])[:, 0],
                 label="Mango clearance over table", color="#463e91", marker=marker)
    axes[2].set_ylabel("Clearance (mm)")
    axes[3].plot(replay.times, columns(replay.telemetry, ["table_normal_n"])[:, 0],
                 label="Mango–table normal", color="#34547c", marker=marker)
    axes[3].set_ylabel("Support (N)")
    decorate_plot(replay, axes)
    for axis in axes:
        axis.legend(loc="lower right", bbox_to_anchor=(1., 1.02), ncol=2, fontsize=8, frameon=False)
    figure.savefig(diagnostic_path, dpi=145)
    plt.close(figure)
    return force_path, diagnostic_path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("trial", type=Path, help="completed trial folder containing grasp.xml and the physics logs")
    parser.add_argument("--ffmpeg", default=shutil.which("ffmpeg"), help="FFmpeg executable")
    args = parser.parse_args()
    if not args.ffmpeg:
        parser.error("FFmpeg is required. Pass its executable path with --ffmpeg.")
    replay = TrialReplay(args.trial)
    for path in (*write_plots(replay), write_video(replay, args.ffmpeg)):
        print(path)


if __name__ == "__main__":
    main()
