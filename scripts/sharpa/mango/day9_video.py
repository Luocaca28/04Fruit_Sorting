"""Add the logged vision queue and verify milestones to the nominal replay."""

import argparse
from pathlib import Path
import subprocess

from day7_analysis import digest, load, rows, save_json

FONT = "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"


def add_queue(run,output,ffmpeg):
    scan=load(run/"vision_decisions.json")[0]
    frames=rows(run/"continuous_sorting_frames.csv")
    events=rows(run/"events.csv")
    t0=scan["time_s"]
    first_frame=next(r for r in frames if float(r["sample_time_s"])>=t0-1e-9)
    start=float(first_frame["video_pts_s"])
    verified={int(r["track_id"]):float(r["time_s"]) for r in events if r["state"]=="VERIFY"}
    detections=sorted(scan["detections"],key=lambda d:(
        {"small":0,"reject":1,"review":2}.get(d["decision"]["bin"],3),d["track_id"]))
    if len(detections)!=3:
        raise ValueError("The nominal queue overlay is designed for three archived targets")
    graph=["pad=iw:ih+66:0:0:color=0x15212a"]
    def label(text,x,y,size,color,begin,until=None):
        condition=f"gte(t,{begin:.6f})"
        if until is not None:
            condition+=f"*lt(t,{until:.6f})"
        graph.append(f"drawtext=fontfile={FONT}:text='{text}':x={x}:y={y}:fontsize={size}:"
                     f"fontcolor={color}:enable='{condition}'")
    metadata=[]
    for i,d in enumerate(detections):
        x=(16,415,840)[i]
        route=d["decision"]["bin"]
        track=d["track_id"]
        header=f"TRACK {track:02d}   {route.upper()}"
        detail=("Synthetic purple marker" if route=="reject" else
                f"Width {d['short_axis_m']*1000:.1f} + {d['uncertainty_m']*1000:.1f} mm > 72.0 mm" if route=="review"
                else f"RGB-D long axis {d['long_axis_m']*1000:.1f} mm")
        label(header,x,"h-56",17,"0xeaf6f3",start)
        check=verified.get(track)
        end=float(next(r for r in frames if float(r["sample_time_s"])>=check-1e-9)["video_pts_s"]) if check is not None else None
        label(detail,x,"h-28",14,"0xffc487" if route=="review" else "0xbcd7d2",start,end)
        if end is not None:
            label("Physical placement verified",x,"h-28",14,"0x9de9bb",end)
        metadata.append(dict(track=track,route=route,decision=d["decision"],queue_visible_at_video_s=start,
                             verify_event_sim_s=check,verify_label_video_s=end))
    command=[str(ffmpeg),"-hide_banner","-loglevel","error","-n","-i",str(run/"continuous_sorting.mp4"),
             "-vf",",".join(graph),"-an","-c:v","libx264","-preset","fast","-crf","19","-threads","4",
             "-pix_fmt","yuv420p","-movflags","+faststart",str(output)]
    subprocess.run(command,check=True)
    save_json(output.with_suffix(".timeline.json"),dict(
        source_run=run.name,input_movie_sha256=digest(run/"continuous_sorting.mp4"),
        source_frames_sha256=digest(run/"continuous_sorting_frames.csv"),frames=len(frames),queue=metadata))


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run",type=Path,required=True)
    p.add_argument("--output",type=Path,required=True)
    p.add_argument("--ffmpeg",type=Path,default=Path("/home/lyc/anaconda3/envs/dff/bin/ffmpeg"))
    args=p.parse_args()
    add_queue(args.run,args.output,args.ffmpeg)


if __name__=="__main__":
    main()
