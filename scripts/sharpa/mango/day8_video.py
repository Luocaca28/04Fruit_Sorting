"""Render Day 8 contact and load-proxy evidence without deforming the visual mesh."""

import argparse
from contextlib import ExitStack
import csv
from pathlib import Path
import subprocess

import numpy as np
from PIL import Image, ImageDraw

from continuous_replay import (ContinuousReplay, ContinuousViews, PIP_ORIGIN, PIP_SIZE, WIDTH, HEIGHT,
                               projected_pixel, font)
from day7_analysis import DIGITS, load
from day8_risk import contact_geometry

STRIP = 66
CONTACT_ALERT_N = 1.4
BACKGROUND = "#111922"


def render(run, proxies, output, fps, ffmpeg, alert_n):
    replay = ContinuousReplay(run)
    with np.load(proxies,allow_pickle=False) as data:
        time = data["time_s"]
        force = data["normal_n"]
        phase = data["phase"]
        proxy = data["elastic_proxy_mm"]
    track = next(run.glob("track_*/"))
    _, contacts, _, _ = contact_geometry(track/"contact_pairs.csv",time,"fruit_01_collision")
    manifest_data = load(run/"manifest.json")
    stiffness = manifest_data["tier"]["target_stiffness_n_m"]
    t0 = time[np.flatnonzero(phase=="PROBE")[0]]-.5
    t1 = min(time[-1],time[np.flatnonzero(phase=="RELEASE")[-1]]+1.0) if np.any(phase=="RELEASE") else time[-1]
    if fps<=0:
        raise ValueError("FPS must be positive")
    times = np.arange(t0,t1,1/fps)
    samples = np.searchsorted(replay.times,times,side="right")-1
    data_rows = {value:i for i,value in enumerate(time)}
    output.parent.mkdir(parents=True,exist_ok=True)
    if output.exists():
        raise FileExistsError(output)
    pending = output.with_suffix(".partial.mp4")
    pending_manifest = output.with_suffix(".frames.partial.csv")
    video_manifest = output.with_suffix(".frames.csv")
    command = [str(ffmpeg),"-hide_banner","-loglevel","error","-n","-f","rawvideo","-pixel_format","rgb24",
               "-video_size",f"{WIDTH}x{HEIGHT+STRIP}","-framerate",str(fps),"-i","-","-an","-c:v","libx264",
               "-threads","3","-preset","fast","-crf","19","-pix_fmt","yuv420p","-movflags","+faststart",str(pending)]
    keys = ("frame","video_time_s","time_s","phase","hold_slip_mm","max_elastic_proxy_mm","high_force_digits",
            *[f"{d}_normal_n" for d in DIGITS], *[f"{d}_elastic_proxy_mm" for d in DIGITS])
    try:
        with ExitStack() as stack:
            views=ContinuousViews(replay,stack)
            player=stack.enter_context(subprocess.Popen(command,stdin=subprocess.PIPE))
            file=stack.enter_context(pending_manifest.open("w",newline=""))
            writer=csv.DictWriter(file,fieldnames=keys)
            writer.writeheader()
            big,small,mark_font=font(17,True),font(13),font(12,True)
            for index,sample in enumerate(samples):
                instant=replay.times[sample]
                i=data_rows[instant]
                image=Image.new("RGB",(WIDTH,HEIGHT+STRIP),BACKGROUND)
                image.paste(views.draw(sample),(0,0))
                draw=ImageDraw.Draw(image)
                high=[digit for j,digit in enumerate(DIGITS) if force[i,j]>alert_n]
                at=phase[i]
                slip=replay.telemetry[sample]["slip_mm"] if at=="HOLD" else ""
                for j,digit in enumerate(DIGITS):
                    if force[i,j]<.15:
                        continue
                    pixel=projected_pixel(views.close.scene,contacts[i,j],PIP_SIZE)
                    if pixel is None:
                        continue
                    px,py=pixel
                    if not (6<px<PIP_SIZE[0]-6 and 6<py<PIP_SIZE[1]-6):
                        continue
                    x,y=px+PIP_ORIGIN[0],py+PIP_ORIGIN[1]
                    color="#ffd39a" if digit in high else "#97eee6"
                    draw.ellipse((x-5,y-5,x+5,y+5),fill="#173130",outline=color,width=2)
                    draw.text((x+7,y-4),digit[0].upper(),font=mark_font,fill=color,stroke_width=2,stroke_fill="#173130")
                slip_label=f"  |  HOLD slip {float(slip):.2f} mm" if slip else ""
                draw.line((0,HEIGHT,WIDTH,HEIGHT),fill="#4e676f",width=1)
                draw.text((16,HEIGHT+8),f"ELASTIC DISPLACEMENT PROXY  {proxy[i].max():.3f} mm{slip_label}",
                          font=big,fill="#dff7f4")
                alert=", ".join(high) if high else "none"
                draw.text((16,HEIGHT+34),
                          f"Recorded contact points  |  Exploratory >{alert_n:.2f} N: {alert}  |  Assumed {stiffness:.0f} N/m",
                          font=small,fill="#efb67a" if high else "#afc4ca")
                writer.writerow(dict(frame=index,video_time_s=index/fps,time_s=float(instant),phase=at,
                    hold_slip_mm=slip,max_elastic_proxy_mm=float(proxy[i].max()),high_force_digits=" ".join(high),
                    **{f"{d}_normal_n":float(force[i,k]) for k,d in enumerate(DIGITS)},
                    **{f"{d}_elastic_proxy_mm":float(proxy[i,k]) for k,d in enumerate(DIGITS)}))
                player.stdin.write(image.tobytes())
                if (index+1)%(fps*5)==0:
                    print(f"Rendered {index+1}/{len(samples)} frame records",flush=True)
            player.stdin.close()
            if player.wait()!=0:
                raise RuntimeError("FFmpeg could not produce Day 8 video")
        pending.replace(output)
        pending_manifest.replace(video_manifest)
    finally:
        pending.unlink(missing_ok=True)
        pending_manifest.unlink(missing_ok=True)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run",type=Path,required=True)
    p.add_argument("--proxies",type=Path,required=True)
    p.add_argument("--output",type=Path,required=True)
    p.add_argument("--ffmpeg",type=Path,default=Path("/home/lyc/anaconda3/envs/dff/bin/ffmpeg"))
    p.add_argument("--fps",type=int,default=15)
    p.add_argument("--alert-n",type=float,default=CONTACT_ALERT_N)
    args=p.parse_args()
    render(args.run,args.proxies,args.output,args.fps,args.ffmpeg,args.alert_n)


if __name__=="__main__":
    main()
