"""Full-arm replay, close-up contact view and synchronized fingertip telemetry."""

from collections import defaultdict
from contextlib import ExitStack
import json
import subprocess

import numpy as np
from PIL import Image, ImageDraw

from grasp_roll_v2 import ACTIVE_N, DIGITS, FPS, Replay, columns, ease, mujoco, read_rows, write_rows
from humanlike_video import PALETTE, font, trace_points
from render_utils import orbit_camera

WIDTH, HEIGHT, MAIN_W = 1920, 1080, 1420
PIP = (536, 510, 866, 552)
VIDEO = "panda_sharpa_wood_workbench.mp4"
PROBE_DIRECTION = (-1., .10, .31)
CARRY_DIRECTION = (1., .64, .13)


def project(scene, points, width, height):
    """Project world coordinates using the same perspective as the RGB/depth pass."""
    left, right = scene.camera
    eye = (left.pos+right.pos)/2
    rel = np.atleast_2d(points)-eye
    depth = rel @ left.forward
    near = left.frustum_near
    center = (left.frustum_center+right.frustum_center)/2
    half_y = (left.frustum_top-left.frustum_bottom)/2
    x = width/2+(rel @ np.cross(left.forward, left.up)*near/depth-center)*height/(2*half_y)
    y = height/2-(rel @ left.up*near/depth-(left.frustum_top+left.frustum_bottom)/2)*height/(2*half_y)
    return np.column_stack((x, y, depth))


def pad_contacts(folder, replay):
    names = {f"wave_left_{digit}_fingertip_collision": digit for digit in DIGITS}
    by_time = defaultdict(dict)
    for row in read_rows(folder/"grasp_contact_pairs.csv"):
        pair = (row["geom_a"], row["geom_b"])
        if "fruit_collision" not in pair:
            continue
        digit = names.get(pair[1] if pair[0] == "fruit_collision" else pair[0])
        if digit is None or float(row["normal_n"]) <= 0:
            continue
        time = float(row["time_s"])
        point = np.array([float(row[f"point_m_{axis}"]) for axis in "xyz"])
        by_time[time].setdefault(digit, []).append((float(row["normal_n"]), point))
    first = next((row for row in replay.rows if int(row["active_count"]) > 0), None)
    return by_time, first


def stamp_close(image, scene, z_buffer, pads, row):
    """Mark measured contact points only when the close-up surface is visible."""
    draw = ImageDraw.Draw(image)
    width, height = image.size
    marked = []
    for digit, samples in pads.items():
        if float(row[f"normal_{digit}_n"]) <= ACTIVE_N:
            continue
        _, point = max(samples, key=lambda sample: sample[0])
        x, y, depth = project(scene, point, width, height)[0]
        ix, iy = round(x), round(y)
        # At a silhouette, rounding the projection by one pixel can select the
        # front shell instead of the contact edge. Test its immediate neighbors.
        if (10 <= ix < width-10 and 10 <= iy < height-10
                and depth <= np.max(z_buffer[iy-2:iy+3, ix-2:ix+3])+.004):
            color = PALETTE[DIGITS.index(digit)]
            draw.ellipse((x-9, y-9, x+9, y+9), outline="#111820", width=5)
            draw.ellipse((x-8, y-8, x+8, y+8), outline=color, width=3)
            marked.append(digit)
    return marked


def force_panel(draw, replay, row, t, i, raw, filtered, limit, first, fonts):
    small, medium, bold, title = fonts
    x0, x1 = MAIN_W+29, WIDTH-26
    draw.text((x0, 27), "FINGERTIP FORCES", font=title, fill="#f5f3ed")
    draw.text((x0, 69), "Raw touch (color) · Filtered fruit-pair force (gray)", font=small, fill="#bdcbd1")
    draw.text((x0, 98), f"Dashed line · {limit:.2f} N paired-force soft limit", font=small, fill="#e5a5a8")
    if first is not None and float(first["time_s"]) <= replay.times[i]:
        digits = first["active_fingers"].title().replace(" ", ", ")
        first_text = f"First pad contact  {digits}  •  {float(first['time_s']):.3f} s"
    else:
        first_text = "Waiting for fingertip contact"
    draw.rounded_rectangle((x0, 134, x1, 178), radius=8, fill="#253340")
    draw.text((x0+11, 145), first_text, font=medium, fill="#f5f3ed")
    ceiling = max(3.0, float(raw.max())*1.05)
    for k, digit in enumerate(DIGITS):
        y = 202+154*k
        color = PALETTE[k]
        normal = float(row[f"normal_{digit}_n"])
        draw.text((x0, y), digit.upper(), font=bold, fill=color)
        draw.text((x0+124, y+3), replay.model.sensor(k).name, font=small, fill="#a6bac4")
        draw.text((x1-108, y), f"{raw[i, k]:.2f} N", font=bold, fill=color)
        y0, y1 = y+37, y+107
        draw.rectangle((x0, y0, x1, y1), fill="#192735", outline="#314651")
        threshold = y1-(y1-y0)*limit/ceiling
        for x in range(x0, x1, 12):
            draw.line((x, threshold, min(x+6, x1), threshold), fill="#b9787b")
        cursor = x0+(x1-x0)*t/replay.times[-1]
        draw.line((cursor, y0, cursor, y1), fill="#6b8595")
        for values, line_color in ((filtered, "#91a1ad"), (raw, color)):
            pts = trace_points(replay.times, values[:, k], t, x0, x1, y0, y1, ceiling)
            if len(pts) > 1:
                draw.line(pts, fill=line_color, width=2)
        draw.text((x0, y+113), f"Fruit-pair normal {normal:.2f} N   ·   Filtered {filtered[i, k]:.2f} N",
                  font=small, fill="#c8d2d8")
    draw.text((x0, 986), f"Table support {float(row['table_normal_n']):.2f} N", font=medium, fill="#e3e7e7")
    draw.text((x0, 1020), row["warning"] or f"Fruit clearance {float(row['ball_clearance_mm']):.1f} mm",
              font=medium, fill="#f8a4a4" if row["warning"] else "#aebfc8")


def render(folder, cfg, ffmpeg, preview=False):
    replay = Replay(folder)
    model, data = replay.model, replay.data
    model.vis.global_.offwidth = MAIN_W
    model.vis.global_.offheight = HEIGHT
    model.vis.quality.shadowsize = 2048
    options = mujoco.MjvOption()
    options.geomgroup[3:] = 0
    options.sitegroup[:] = 0
    overview = orbit_camera(model, [.73, .12, .15], [.37, -1., .58], 2.90)
    close_camera = orbit_camera(model, data.xpos[replay.fruit], PROBE_DIRECTION, .31)
    carry_camera = orbit_camera(model, data.xpos[replay.fruit], CARRY_DIRECTION, .31)
    azimuth_change = (carry_camera.azimuth-close_camera.azimuth+180.) % 360.-180.
    probe_azimuth, probe_elevation = close_camera.azimuth, close_camera.elevation
    raw = columns(replay.rows, [f"touch_{d}_n" for d in DIGITS])
    filtered = columns(replay.rows, [f"filtered_{d}_n" for d in DIGITS])
    contacts, first = pad_contacts(folder, replay)
    px, py, pw, ph = PIP
    pending = folder/"presentation.tmp.mp4"
    fonts = (font(16), font(20), font(23, True), font(29, True))
    small, medium, bold, title = fonts
    times = (np.array([3.10, 6.00, 7.80, 9.20, 11.45, 15.42]) if preview
             else np.arange(int(np.floor(replay.times[-1]*FPS))+1)/FPS)
    manifest = []
    command = [str(ffmpeg), "-v", "error", "-y", "-f", "rawvideo", "-pixel_format", "rgb24",
               "-video_size", f"{WIDTH}x{HEIGHT}", "-framerate", str(FPS), "-i", "-", "-an",
               "-c:v", "libx264", "-threads", "4", "-preset", "fast", "-crf", "17",
               "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(pending)]
    try:
        with ExitStack() as stack:
            full = stack.enter_context(mujoco.Renderer(model, width=MAIN_W, height=HEIGHT))
            close = stack.enter_context(mujoco.Renderer(model, width=pw, height=ph))
            process = None if preview else stack.enter_context(subprocess.Popen(command, stdin=subprocess.PIPE))
            for frame, t in enumerate(times):
                i, _ = replay.seek(t)
                # Both cameras and overlays use the identical physics sample.
                data.qpos[:] = replay.positions[i]
                data.time = replay.times[i]
                mujoco.mj_kinematics(model, data)
                mujoco.mj_comPos(model, data)
                row = replay.rows[i]
                full.update_scene(data, camera=overview, scene_option=options)
                center = data.xpos[replay.fruit]
                wrist = data.site_xpos[replay.wrist]
                spread = np.clip((wrist[2]-center[2]-.075)/.115, 0., 1.)
                close_camera.lookat[:] = (1.-.26*spread)*center+.26*spread*wrist + [0., 0., .026]
                close_camera.distance = .305+.15*spread
                turn = ease((t-9.30)/1.55)
                close_camera.azimuth = probe_azimuth + turn*azimuth_change
                close_camera.elevation = probe_elevation + turn*(carry_camera.elevation-probe_elevation)
                close.update_scene(data, camera=close_camera, scene_option=options)
                close.scene.flags[mujoco.mjtRndFlag.mjRND_SHADOW] = 0
                main = Image.fromarray(full.render())
                inset = Image.fromarray(close.render())
                radius = model.geom("fruit_collision").size[0]
                view = project(close.scene, np.array([center, center+radius*close.scene.camera[0].up]), pw, ph)
                fruit_diameter_px = 2*abs(view[1, 1]-view[0, 1])
                close.enable_depth_rendering()
                depth = close.render()
                close.disable_depth_rendering()
                marked = stamp_close(inset, close.scene, depth, contacts.get(replay.times[i], {}), row)
                image = Image.new("RGB", (WIDTH, HEIGHT), "#111c27")
                image.paste(main)
                draw = ImageDraw.Draw(image)
                draw.rounded_rectangle((px-4, py-4, px+pw+3, py+ph+3), radius=5, fill="#a9bec7")
                image.paste(inset, (px, py))
                draw.rectangle((0, 0, MAIN_W, 83), fill="#111c27")
                draw.text((26, 16), "PANDA  /  SHARPA WAVE", font=title, fill="#f1f3f2")
                draw.text((26, 52), "WOOD WORKBENCH   ·   SYNCHRONIZED MUJOCO REPLAY", font=small, fill="#bac6c9")
                draw.text((790, 28), f"{t:05.2f} s   {row['state'].replace('_', ' ')}", font=bold, fill="#fbf4e7")
                draw.rectangle((px, py, px+pw, py+43), fill="#111c27")
                draw.text((px+14, py+10), "FINGERTIP CONTACT VIEW", font=medium, fill="#f2f5f2")
                draw.text((px+pw-227, py+10), f"PAIRED CONTACTS  {row['active_count']}/5", font=medium, fill="#c6d4d7")
                draw.rectangle((px, py+ph-45, px+pw, py+ph), fill="#111c27")
                active = row["active_fingers"].split()
                for k, digit in enumerate(DIGITS):
                    draw.text((px+14+k*165, py+ph-34), f"{digit.title()} {float(row[f'normal_{digit}_n']):.2f} N",
                              font=small, fill=PALETTE[k] if digit in active else "#8496a3")
                force_panel(draw, replay, row, t, i, raw, filtered, cfg["soft_force_n"], first, fonts)
                if preview:
                    image.resize((1440, 810)).save(folder/f"preview_{t:.2f}.png")
                else:
                    process.stdin.write(image.tobytes())
                record = dict(frame=frame, video_pts_s=t, sample_time_s=replay.times[i],
                              overview_sample_time_s=replay.times[i], pip_sample_time_s=replay.times[i],
                              state=row["state"], active_fingers=row["active_fingers"],
                              visible_contact_markers=" ".join(marked),
                              close_fruit_x_px=float(view[0, 0]), close_fruit_y_px=float(view[0, 1]),
                              close_fruit_diameter_px=float(fruit_diameter_px))
                for digit in DIGITS:
                    for signal in ("touch", "normal", "filtered"):
                        key = f"{signal}_{digit}_n"
                        record[key] = row[key]
                manifest.append(record)
                if not preview and frame % 100 == 0:
                    print(f"Rendered {frame+1}/{len(times)} frames", flush=True)
            if process is not None:
                process.stdin.close()
                if process.wait():
                    raise RuntimeError("FFmpeg could not encode the presentation")
        if not preview:
            pending.replace(folder/VIDEO)
            write_rows(folder/"video_frames.csv", manifest)
        if preview:
            print(json.dumps([{k: row[k] for k in ("video_pts_s", "active_fingers", "visible_contact_markers",
                                                  "close_fruit_diameter_px")} for row in manifest], indent=2))
    finally:
        if not preview:
            pending.unlink(missing_ok=True)
