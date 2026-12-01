"""Replay the workbench and the hand in separate views with sampled tactile data."""

from contextlib import ExitStack

import numpy as np
from PIL import Image, ImageDraw

from grasp_roll_v2 import (
    DIGITS, FPS, HEIGHT, WIDTH, Replay, columns, encoder, frame_bounds, mujoco, write_rows,
)
from humanlike_video import PALETTE, font, trace_points
from render_utils import orbit_camera

VIDEO = "grasp_humanlike_five_finger.mp4"


def render(folder, cfg, ffmpeg):
    replay = Replay(folder)
    model, data = replay.model, replay.data
    model.vis.global_.offwidth = WIDTH
    model.vis.global_.offheight = HEIGHT
    opts = mujoco.MjvOption()
    opts.geomgroup[3:] = 0
    opts.sitegroup[:] = 0
    full_camera = orbit_camera(model, [.52, .09, .51], [1., -.95, .75], 2.45)
    close_camera = orbit_camera(model, data.xpos[replay.fruit], [1., .62, .72], .47)
    raw = columns(replay.rows, [f"touch_{d}_n" for d in DIGITS])
    filtered = columns(replay.rows, [f"filtered_{d}_n" for d in DIGITS])
    ceiling = max(cfg["abort_force_n"]*1.08, 1.05*raw.max())
    pending = folder/"grasp_open_approach.tmp.mp4"
    manifest = []
    small, medium, title = font(13), font(16), font(21, True)
    try:
        with ExitStack() as stack:
            full = stack.enter_context(mujoco.Renderer(model, width=768, height=432))
            close = stack.enter_context(mujoco.Renderer(model, width=768, height=272))
            process = stack.enter_context(encoder(ffmpeg, pending))
            for frame in range(int(np.floor(replay.times[-1]*FPS))+1):
                time = frame/FPS
                i, _ = replay.seek(time)
                row = replay.rows[i]
                state = row["state"]
                full.update_scene(data, camera=full_camera, scene_option=opts)
                bounds = frame_bounds(model, data, full.scene)
                if not (0 <= bounds[0] < bounds[2] <= WIDTH and 0 <= bounds[1] < bounds[3] <= HEIGHT):
                    raise RuntimeError(f"Workbench overview clipped at {time:.3f} s: {bounds}")
                full.scene.flags[mujoco.mjtRndFlag.mjRND_SHADOW] = 0
                wrist = data.site_xpos[replay.wrist]
                center = data.xpos[replay.fruit]
                close_camera.lookat[:] = .43*wrist + .57*center
                close.update_scene(data, camera=close_camera, scene_option=opts)
                close.scene.flags[mujoco.mjtRndFlag.mjRND_SHADOW] = 0
                image = Image.new("RGB", (WIDTH, HEIGHT), "#0c1721")
                image.paste(Image.fromarray(full.render()), (8, 8))
                image.paste(Image.fromarray(close.render()), (8, 440))
                draw = ImageDraw.Draw(image)
                draw.rectangle((12, 12, 355, 40), fill="#111e29")
                draw.text((19, 16), "WORKBENCH  |  PANDA + SHARPA WAVE", font=small, fill="#e0ebf2")
                draw.rectangle((12, 444, 143, 469), fill="#111e29")
                draw.text((19, 449), "HAND CLOSE-UP", font=small, fill="#e0ebf2")
                draw.text((796, 13), f"{time:05.2f} s   {state.replace('_', ' ')}", font=title, fill="#e6f1fb")
                diameter = float(row["diameter_mm"])
                if diameter:
                    draw.text((798, 43), f"Fruit diameter {diameter:.1f} mm  |  MuJoCo sphere geometry",
                              font=small, fill="#9dd9c6")
                else:
                    draw.text((798, 43), "Hand open  |  Size estimate pending", font=small, fill="#9dd9c6")
                draw.text((798, 69), "Fingertip force in N   |   Solid: raw touch   Gray: filtered pair",
                          font=small, fill="#bbcbd9")
                draw.text((798, 89), f"Paired-normal soft limit {cfg['soft_force_n']:.2f} N   |   Abort {cfg['abort_force_n']:.2f} N",
                          font=small, fill="#f7aaab")
                manifest_row = dict(frame=frame, video_pts_s=time, sample_time_s=replay.times[i],
                                    state=state, diameter_mm=diameter, palm_gap_mm=row["palm_gap_mm"],
                                    xmin_px=bounds[0], ymin_px=bounds[1], xmax_px=bounds[2], ymax_px=bounds[3])
                for digit_index, digit in enumerate(DIGITS):
                    y = 116+107*digit_index
                    x0, x1, y0, y1 = 799, 1258, y+27, y+76
                    color = PALETTE[digit_index]
                    sensor = model.sensor(digit_index).name
                    draw.text((x0, y), f"{digit.title()}  ·  {sensor}", font=medium, fill=color)
                    draw.text((1119, y+2), f"{raw[i, digit_index]:.2f} N raw", font=small, fill=color)
                    draw.rectangle((x0, y0, x1, y1), outline="#334e65", fill="#142230")
                    threshold = y1-(y1-y0)*cfg["soft_force_n"]/ceiling
                    for x in range(x0, x1, 10):
                        draw.line((x, threshold, min(x+5, x1), threshold), fill="#b96770")
                    x_now = int(x0+(x1-x0)*time/replay.times[-1])
                    draw.line((x_now, y0, x_now, y1), fill="#5a778b")
                    for values, line_color in ((filtered, "#8295a5"), (raw, color)):
                        points = trace_points(replay.times, values[:, digit_index], time, x0, x1, y0, y1, ceiling)
                        if len(points) > 1:
                            draw.line(points, fill=line_color, width=2)
                    draw.text((x0, y+79), f"Paired normal {float(row[f'normal_{digit}_n']):.2f}  |  "
                              f"Filtered pair {filtered[i, digit_index]:.2f}  |  "
                              f"Sum tangent magnitudes {float(row[f'pad_tangent_{digit}_n']):.2f}",
                              font=small, fill="#b8cbd8")
                    for signal in ("touch", "normal", "filtered"):
                        key = f"{signal}_{digit}_n"
                        manifest_row[key] = row[key]
                draw.text((798, 655), f"Palm gap {float(row['palm_gap_mm']):.1f} mm   |   "
                          f"Fruit height above table {float(row['ball_clearance_mm']):.1f} mm",
                          font=small, fill="#e0ebf2")
                draw.text((798, 680), row["warning"] or "Raw touch and fruit-paired force are logged separately",
                          font=small, fill="#ff9d91" if row["warning"] else "#a6b9c8")
                process.stdin.write(image.tobytes())
                manifest.append(manifest_row)
                if frame % 120 == 0:
                    print(f"Rendered {frame+1} frames", flush=True)
            process.stdin.close()
            if process.wait():
                raise RuntimeError("FFmpeg did not encode the workbench replay")
        pending.replace(folder/VIDEO)
        write_rows(folder/"grasp_video_frames.csv", manifest)
    finally:
        pending.unlink(missing_ok=True)
