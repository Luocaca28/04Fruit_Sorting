"""Off-screen replay with synchronized force peaks and contact diagnostics."""

from contextlib import ExitStack
from pathlib import Path
import shutil
import subprocess

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from grasp_roll_v2 import DIGITS, FPS, HEIGHT, WIDTH, Replay, VideoViews, columns, write_rows

PALETTE = ("#ffb667", "#f8d671", "#79dfb9", "#78beef", "#c1a7f7")


def font(size, bold=False):
    family = "DejaVuSans-Bold.ttf" if bold else "DejaVuSans.ttf"
    return ImageFont.truetype(str(Path("/usr/share/fonts/truetype/dejavu")/family), size)


def trace_points(times, values, now, x0, x1, y0, y1, ceiling):
    count = int(np.searchsorted(times, now+1e-10, side="right"))
    if count == 0:
        return []
    stride = max(1, count//350)
    ids = np.r_[np.arange(0, count, stride), count-1]
    ids = np.unique(ids)
    return [(int(x0+(x1-x0)*times[i]/times[-1]),
             int(y1-(y1-y0)*min(ceiling, max(0., values[i]))/ceiling)) for i in ids]


def render_video(folder, cfg, ffmpeg=None):
    ffmpeg = ffmpeg or shutil.which("ffmpeg") or "/home/lyc/anaconda3/envs/dff/bin/ffmpeg"
    replay = Replay(folder)
    times = np.arange(int(np.floor(replay.times[-1]*FPS))+1)/FPS
    raw = columns(replay.rows, [f"touch_{digit}_n" for digit in DIGITS])
    filtered = columns(replay.rows, [f"filtered_{digit}_n" for digit in DIGITS])
    rates = np.vstack((np.zeros((1, 5)), np.diff(raw, axis=0)/replay.model.opt.timestep))
    peaks = np.maximum.accumulate(raw, axis=0)
    table = columns(replay.rows, ["table_normal_n"])[:, 0]
    place_mask = np.array([row["state"] == "PLACE" for row in replay.rows])
    place_table_peak = np.maximum.accumulate(np.where(place_mask, table, 0.))
    grasp_mask = np.array([row["state"] in ("PROBE", "CONTACT_CONFIRMED", "WRAP", "GRASP_STABLE")
                           for row in replay.rows])
    grasp_shift = columns(replay.rows, ["ball_xy_shift_mm"])[:, 0]
    prelift_peak = np.maximum.accumulate(np.where(grasp_mask, grasp_shift, 0.))
    ceiling = max(cfg["abort_force_n"]*1.12, float(raw.max())*1.08)
    path = folder/"grasp_humanlike_five_finger.mp4"
    pending = folder/"grasp_humanlike_five_finger.tmp.mp4"
    command = [ffmpeg, "-hide_banner", "-loglevel", "error", "-y", "-f", "rawvideo",
               "-pix_fmt", "rgb24", "-s", f"{WIDTH}x{HEIGHT}", "-framerate", str(FPS),
               "-i", "-", "-an", "-c:v", "libx264", "-threads", "3", "-preset", "fast",
               "-crf", "19", "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(pending)]
    manifest = []
    fonts = [font(11), font(13), font(16), font(22, True)]
    with ExitStack() as stack:
        views = VideoViews(replay, stack)
        encoder = subprocess.Popen(command, stdin=subprocess.PIPE)
        try:
            for frame, time in enumerate(times):
                index, state = replay.seek(time)
                row = replay.rows[index]
                full, dual, bounds = views.draw(time, state, row)
                image = Image.new("RGB", (WIDTH, HEIGHT), "#0b141d")
                image.paste(full.crop((0, 0, 840, 720)), (0, 0))
                image.paste(dual.crop((851, 457, 1259, 687)), (421, 470))
                draw = ImageDraw.Draw(image)
                draw.rounded_rectangle((12, 14, 385, 85), radius=8, fill="#101b24", outline="#49636c")
                draw.text((25, 22), "PANDA + SHARPA WAVE", font=fonts[2], fill="#e4f3f5")
                draw.text((25, 48), f"{time:05.2f} s   {state.replace('_', ' ')}", font=fonts[1], fill="#aee9de")
                draw.rounded_rectangle((854, 10, 1270, 708), radius=10, fill="#101b24", outline="#49636c")
                draw.text((871, 22), "FIVE-FINGER TACTILE FEEDBACK", font=fonts[2], fill="#f3f7f8")
                draw.text((871, 49), "solid: touch raw   faint: filtered paired normal", font=fonts[0], fill="#a8c5cf")
                draw.text((871, 67), f"Soft limit {cfg['soft_force_n']:.2f} N | Abort {cfg['abort_force_n']:.2f} N",
                          font=fonts[1], fill="#eea8a8")
                draw.text((871, 88), f"{state.replace('_', ' ')}  |  XY now {float(row['ball_xy_shift_mm']):.1f} mm",
                          font=fonts[1], fill="#aee9de")
                x0, x1 = 876, 1249
                for i, digit in enumerate(DIGITS):
                    top = 116+i*107
                    sensor = replay.model.sensor(i).name
                    draw.text((876, top), f"{digit.title()}  {sensor}", font=fonts[0], fill=PALETTE[i])
                    y0, y1 = top+23, top+72
                    draw.rectangle((x0, y0, x1, y1), fill="#172530", outline="#36505b")
                    limit_y = y1-(y1-y0)*cfg["soft_force_n"]/ceiling
                    for x in range(x0, x1, 9):
                        draw.line((x, limit_y, min(x+5, x1), limit_y), fill="#d96d75", width=1)
                    current_x = int(x0+(x1-x0)*time/replay.times[-1])
                    draw.line((current_x, y0, current_x, y1), fill="#6d9bab", width=1)
                    pts_raw = trace_points(replay.times, raw[:, i], time, x0, x1, y0, y1, ceiling)
                    pts_filt = trace_points(replay.times, filtered[:, i], time, x0, x1, y0, y1, ceiling)
                    if len(pts_filt) > 1:
                        draw.line(pts_filt, fill="#718c96", width=2)
                    if len(pts_raw) > 1:
                        draw.line(pts_raw, fill=PALETTE[i], width=2)
                    peak_index = int(np.argmax(raw[:index+1, i]))
                    peak_x = int(x0+(x1-x0)*replay.times[peak_index]/replay.times[-1])
                    peak_y = int(y1-(y1-y0)*raw[peak_index, i]/ceiling)
                    if raw[peak_index, i] > .02:
                        draw.ellipse((peak_x-3, peak_y-3, peak_x+3, peak_y+3), fill="#ff6370")
                    normal = float(row[f"normal_{digit}_n"])
                    touch = float(row[f"touch_{digit}_n"])
                    tangent = float(row.get(f"pad_tangent_{digit}_n", 0.))
                    rate = float(rates[index, i])
                    rate_alert = abs(rate) >= cfg["force_rate_alert_n_s"]
                    if rate_alert:
                        draw.polygon(((current_x, y0+2), (current_x-5, y0+11),
                                      (current_x+5, y0+11)), fill="#ff9a86")
                    draw.text((876, top+76), f"raw touch {touch:.2f}  filtered {float(row[f'filtered_{digit}_n']):.2f}  peak {peaks[index, i]:.2f} N",
                              font=fonts[0], fill="#d9e8ed")
                    draw.text((876, top+90), f"paired normal {normal:.2f}  |t| sum {tangent:.2f}  dF/dt {rate:+.0f} N/s",
                              font=fonts[0], fill="#ff9a86" if rate_alert else "#a8c5cf")
                shift = float(row.get("ball_xy_shift_mm", 0.))
                wrench = float(row.get("pad_net_force_n", 0.))
                torque = float(row.get("pad_net_torque_nm", 0.))
                slip = float(row.get("relative_slip_mm", 0.))
                draw.text((873, 656), f"Grasp XY max {prelift_peak[index]:.2f} mm  slip {slip:.2f} mm  table peak {place_table_peak[index]:.2f} N",
                          font=fonts[0], fill="#d9e8ed")
                rate_warnings = [digit for i, digit in enumerate(DIGITS)
                                 if abs(rates[index, i]) >= cfg["force_rate_alert_n_s"]]
                warning = row.get("warning", "")
                if rate_warnings:
                    warning = (warning+" | " if warning else "") + "force-rate: "+",".join(rate_warnings)
                if warning:
                    draw.rounded_rectangle((867, 676, 1256, 701), radius=5, fill="#822c36")
                    draw.text((875, 680), "WARNING: "+warning[:46], font=fonts[0], fill="#fff3e9")
                else:
                    draw.text((873, 681), f"Net pad {wrench:.2f} N / {torque:.3f} Nm; rate alert {cfg['force_rate_alert_n_s']:.0f} N/s",
                              font=fonts[0], fill="#9dbbc5")
                encoder.stdin.write(image.tobytes())
                manifest_row = dict(frame=frame, video_pts_s=float(time),
                                    sample_time_s=float(replay.times[index]), state=state,
                                    ball_xy_shift_mm=shift, relative_slip_mm=slip,
                                    grasp_xy_peak_mm=float(prelift_peak[index]),
                                    place_table_peak_n=float(place_table_peak[index]), warning=warning,
                                    xmin_px=float(bounds[0]), ymin_px=float(bounds[1]),
                                    xmax_px=float(bounds[2]), ymax_px=float(bounds[3]))
                for digit in DIGITS:
                    for prefix in ("touch", "normal", "filtered"):
                        manifest_row[f"{prefix}_{digit}_n"] = row[f"{prefix}_{digit}_n"]
                    finger = DIGITS.index(digit)
                    manifest_row[f"peak_{digit}_n"] = float(peaks[index, finger])
                    manifest_row[f"force_rate_{digit}_n_s"] = float(rates[index, finger])
                manifest.append(manifest_row)
                if frame % 90 == 0:
                    print(f"Rendered {frame+1}/{len(times)} tactile frames", flush=True)
        finally:
            encoder.stdin.close()
            code = encoder.wait()
        if code:
            raise RuntimeError(f"FFmpeg exited with code {code}")
    pending.replace(path)
    write_rows(folder/"grasp_video_frames.csv", manifest)
    return path
