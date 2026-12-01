"""Create close appearance comparisons and a perspective workcell preview."""
import argparse
import json
from pathlib import Path

import mujoco
import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont

from fruit_sorting.simulation.mango_scene import open_scene


def close_comparison(root):
    files=["guiqi_medium_clear","guiqi_medium_light","guiqi_medium_spot",
           "guiqi_medium_abrasion","guiqi_medium_decay_like","occlusion"]
    labels=["Clear skin","Minor / review","Spot / reject","Abrasion / reject",
            "Decay-like exterior / reject","Occluded spot"]
    ratio=1.5
    w,h=260,205
    board=Image.new("RGB",(3*w,2*h),"#172220")
    d=ImageDraw.Draw(board)
    font=ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",16)
    for i,(name,label) in enumerate(zip(files,labels,strict=True)):
        annotation=root/"annotations"/name
        x,y,a,b=json.loads((annotation/"labels.json").read_text())["records"][0]["bbox_xywh"]
        cx,cy=x+a/2,y+b/2
        mw,mh=w/ratio,(h-29)/ratio
        raw=Image.open(root/"rgbd"/name/"rgb.png")
        mask=np.asarray(Image.open(annotation/"visible_defects.png"))==1
        mask_image=Image.fromarray(mask.astype(np.uint8)*255)
        edge=(np.asarray(mask_image.filter(ImageFilter.MaxFilter(3)))>0)&~mask
        raw.paste("#ffcf62", (0,0,raw.width,raw.height),Image.fromarray(edge.astype(np.uint8)*255))
        crop=raw.crop((cx-mw/2,cy-mh/2,cx+mw/2,cy+mh/2))
        x0,y0=w*(i%3),h*(i//3)
        board.paste(crop.resize((w,h-29),Image.Resampling.LANCZOS),(x0,y0))
        d.text((x0+8,y0+h-25),label,font=font,fill="white")
    board.save(root/"defect_preview/guiqi_close.png")


def workcell_view(root):
    m,d=open_scene(root/"scenes/sorting_station/scene.xml")
    camera=mujoco.MjvCamera()
    mujoco.mjv_defaultFreeCamera(m,camera)
    camera.lookat[:]=[.61,.10,.52]
    camera.azimuth=134
    camera.elevation=-32
    camera.distance=2.18
    opt=mujoco.MjvOption()
    opt.geomgroup[3:]=0
    opt.sitegroup[:]=0
    with mujoco.Renderer(m,width=960,height=720) as renderer:
        renderer.update_scene(d,camera=camera,scene_option=opt)
        Image.fromarray(renderer.render()).save(root/"scene_preview/panda_workcell.png")


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output",type=Path,required=True)
    args=parser.parse_args()
    close_comparison(args.output)
    workcell_view(args.output)
