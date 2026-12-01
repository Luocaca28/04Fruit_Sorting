"""Render a small OSMesa RGB-D mango dataset and registered visible-surface labels."""
import argparse
import json
from pathlib import Path
import shutil
import xml.etree.ElementTree as ET

import mujoco
import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont

from fruit_sorting.simulation.mango_assets import ASSETS, build_asset, classify, load_config
from fruit_sorting.simulation.mango_scene import compose, open_scene, workcell

SIZE=(960,720)
SHAPES={
    "clear":("none",[],[.1,.1,.1],"clear"),
    "light":("spot",[[.13,.06,.47],[.21,.18,.45]],[.095,.10,.14],"uncertain"),
    "spot":("spot",[[.02,-.03,.48],[-.11,.04,.46],[.18,.20,.43]],[.16,.19,.19],"visible_defect"),
    "abrasion":("abrasion",[[.10,-.13,.46],[.30,-.15,.40]],[.24,.07,.16],"visible_defect"),
    "decay_like":("decay_like",[[-.25,-.12,.42],[-.33,.13,.38]],[.23,.25,.22],"visible_defect"),
}


def dump(path, value):
    path.parent.mkdir(parents=True,exist_ok=True)
    path.write_text(json.dumps(value,ensure_ascii=False,allow_nan=False,indent=2)+"\n")


def save_mask(path, pixels):
    path.parent.mkdir(parents=True,exist_ok=True)
    Image.fromarray(pixels.astype(np.uint8)).save(path)


def recipes():
    combinations=[
        ("guiqi","small","clear"),("guiqi","medium","clear"),("guiqi","large","clear"),
        ("guiqi","medium","light"),("guiqi","medium","spot"),
        ("guiqi","medium","abrasion"),("guiqi","medium","decay_like"),
        ("tainong1","small","clear"),("tainong1","medium","abrasion"),("tainong1","large","clear"),
        ("jinhuang","small","clear"),("jinhuang","medium","decay_like"),("jinhuang","large","clear")]
    for i,(cultivar,size,state) in enumerate(combinations):
        kind,centers,radii,quality=SHAPES[state]
        ripe={"guiqi":.14,"tainong1":.68,"jinhuang":.87}[cultivar]
        yield cultivar,size,dict(id=state,kind=kind,centers_xyz_normalized=centers,radii_xyz_normalized=radii,
                                 appearance_quality=quality,seed=20261120+i,
                                 ripeness=min(1.,ripe+.08*((i%3)-1)),
                                 blush=.83 if cultivar=="tainong1" else .28)


def frame(model,data,instances,rgb_dir,ann_dir,scene):
    rgb_dir.mkdir(parents=True)
    ann_dir.mkdir(parents=True)
    opt=mujoco.MjvOption()
    opt.geomgroup[3:]=0
    opt.sitegroup[:]=0
    camera="workbench_rgbd"
    w,h=SIZE
    with mujoco.Renderer(model,width=w,height=h) as renderer:
        renderer.update_scene(data,camera=camera,scene_option=opt)
        rgb=renderer.render().copy()
        renderer.enable_depth_rendering()
        depth=renderer.render().copy()
        renderer.enable_segmentation_rendering()
        seg=renderer.render().copy()
        renderer.disable_segmentation_rendering()

    # The renderer caches uploaded material state. A separately compiled,
    # pose-matched material pass preserves exact UVs and occlusion geometry.
    mask_tree=ET.parse(scene)
    for item in instances:
        name=item["name"]
        mat=mask_tree.find(f"./asset/material[@name='{name}_skin']")
        mat.set("texture",f"{name}_mask")
        mat.set("specular","0")
    mask_path=scene.with_name("mask_scene.xml")
    mask_tree.write(mask_path,encoding="utf-8",xml_declaration=True)
    mask_model=mujoco.MjModel.from_xml_path(str(mask_path))
    mask_data=mujoco.MjData(mask_model)
    mask_data.qpos[:]=data.qpos
    mujoco.mj_forward(mask_model,mask_data)
    mask_model.light_active[:]=0
    mask_model.vis.headlight.active=1
    mask_model.vis.headlight.ambient[:]=1
    mask_model.vis.headlight.diffuse[:]=0
    mask_model.vis.headlight.specular[:]=0
    with mujoco.Renderer(mask_model,width=w,height=h) as renderer:
        renderer.update_scene(mask_data,camera=camera,scene_option=opt)
        uv_pass=renderer.render().copy()
    Image.fromarray(rgb).save(rgb_dir/"rgb.png")
    np.save(rgb_dir/"depth_m.npy",depth)
    if not np.isfinite(depth).all() or np.min(depth)<=0:
        raise RuntimeError("Invalid RGB-D depth")
    depth_mm=np.uint16(np.clip(np.round(depth*1000),0,65535))
    Image.fromarray(depth_mm).save(rgb_dir/"depth_mm.png")
    camera_id=model.cam(camera).id
    R=data.cam_xmat[camera_id].reshape(3,3)@np.diag([1,-1,-1])
    T=np.eye(4)
    T[:3,:3]=R
    T[:3,3]=data.cam_xpos[camera_id]
    focal=h/2/np.tan(np.deg2rad(model.cam_fovy[camera_id])/2)
    dump(rgb_dir/"calibration.json",dict(K=[[focal,0,(w-1)/2],[0,focal,(h-1)/2],[0,0,1]],
              image_shape=[h,w],optical_to_world=T.tolist(),world_to_optical=np.linalg.inv(T).tolist(),
              depth_units="meters",depth_axis="optical z"))
    ids=np.zeros((h,w),np.uint8)
    labels=np.zeros_like(ids)
    annotated=Image.fromarray(rgb)
    font=ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",15)
    records=[]
    for item in instances:
        name=item["name"]
        idx=item["index"]
        g=model.geom(f"{name}_visual").id
        valid=(seg[...,0]==g)&(seg[...,1]==mujoco.mjtObj.mjOBJ_GEOM)
        ys,xs=np.nonzero(valid)
        if not len(xs):
            raise RuntimeError(f"No visible pixels for {item['asset_id']}")
        dmask=valid&(uv_pass.min(axis=-1)>130)
        kind=item["appearance"]["kind"]
        if kind=="none" and dmask.any():
            raise RuntimeError(f"Normal fruit has defect pixels: {name}")
        ids[valid]=idx
        labels[dmask]=idx
        bbox=[int(xs.min()),int(ys.min()),int(np.ptp(xs)+1),int(np.ptp(ys)+1)]
        xmin,ymin,bw,bh=bbox
        defect_image=Image.fromarray(dmask.astype(np.uint8)*255)
        edge=np.asarray(defect_image.filter(ImageFilter.MaxFilter(3)))>0
        contour=edge & ~dmask & valid
        annotated.paste("#ffcf62", (0,0,w,h), Image.fromarray(contour.astype(np.uint8)*255))
        draw=ImageDraw.Draw(annotated)
        draw.rectangle((xmin,ymin,xmin+bw-1,ymin+bh-1),outline="#40eddf",width=2)
        draw.text((xmin,max(2,ymin-20)),item["asset_id"],fill="white",font=font,stroke_width=2,stroke_fill="#18231c")
        body=data.body(name)
        quality=item["appearance"]["appearance_quality"]
        records.append({**item,"bbox_xywh":bbox,"visible_pixels":int(valid.sum()),
                        "visible_defect_pixels":int(dmask.sum()),"visible_defect_fraction":float(dmask.sum()/valid.sum()),
                        "pose_world_m":body.xpos.tolist(),"pose_quat_wxyz":body.xquat.tolist(),
                        "engineering_route_from_truth":classify(load_config()["grading"],quality,"vision_size",item["long_axis_m"])})
    save_mask(ann_dir/"instance.png",ids)
    save_mask(ann_dir/"visible_defects.png",labels)
    annotated.save(ann_dir/"preview.png")
    dump(ann_dir/"labels.json",dict(provenance="synthetic",labels_are_offline_truth=True,
                                   instance_and_defect_pixels="values index the records; 0 is background or no defect",
                                   records=records))
    return records


def montage(files,path,labels):
    tile=(480,360)
    sheet=Image.new("RGB",(tile[0]*3,(tile[1]+30)*((len(files)+2)//3)),"#182421")
    draw=ImageDraw.Draw(sheet)
    font=ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",17)
    for i,(source,label) in enumerate(zip(files,labels,strict=True)):
        x,y=tile[0]*(i%3),(tile[1]+30)*(i//3)
        sheet.paste(Image.open(source).resize(tile,Image.Resampling.LANCZOS),(x,y))
        draw.text((x+8,y+tile[1]+4),label,fill="white",font=font)
    path.parent.mkdir(parents=True,exist_ok=True)
    sheet.save(path)


def publish_inference_inputs(output, rows):
    """Export anonymous camera inputs, keeping ground truth out of this tree."""
    base=output/"inference_inputs"
    base.mkdir(exist_ok=False)
    manifest=[]
    for index,row in enumerate(rows,1):
        frame=f"frame_{index:04d}"
        directory=base/frame
        directory.mkdir()
        for filename in ("rgb.png","depth_m.npy","calibration.json"):
            source=output/"rgbd"/row["frame"]/filename
            destination=directory/filename
            try:
                destination.hardlink_to(source)
            except OSError:
                shutil.copyfile(source,destination)
        manifest.append(dict(frame=frame,rgb=f"{frame}/rgb.png",depth=f"{frame}/depth_m.npy",
                             calibration=f"{frame}/calibration.json"))
    dump(base/"manifest.json",manifest)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--template",type=Path,required=True)
    parser.add_argument("--output",type=Path,required=True)
    parser.add_argument("--asset-dir",type=Path,default=ASSETS/"derived")
    args=parser.parse_args()
    args.output.mkdir(parents=True,exist_ok=False)
    assets={}
    for cultivar,size,recipe in recipes():
        uid=f"{cultivar}_{size}_{recipe['id']}"
        path=args.asset_dir/uid
        if (path/"asset.json").exists():
            meta=json.loads((path/"asset.json").read_text())
            if meta["appearance"]!=recipe:
                raise ValueError(f"Use a fresh generated asset directory for changed recipes: {uid}")
            assets[uid]=(path,meta)
        else:
            assets[uid]=build_asset(cultivar,size,recipe,args.asset_dir)
    rows=[]
    cases={}
    for i,name in enumerate(assets):
        cases[name]=([(name,[.64+.07*(i%2),.11+.09*(i%3)],(-22+13*(i%5)))],False,.80+.16*(i%4),False)
    cases["mixed_shifted"]=([("guiqi_small_clear",[.56,-.04],-15),
                           ("tainong1_medium_abrasion",[.75,.18],30),
                           ("jinhuang_large_clear",[.98,.23],-20)],False,.93,False)
    cases["occlusion"]=([("guiqi_medium_spot",[.62,.086],12),
                         ("tainong1_small_clear",[.87,.11],-8)],False,1.05,True)
    cases["sorting_station"]=([("guiqi_medium_light",workcell()["infeed_center_m"],-11)],True,1.0,False)
    for name,(selection,bins,light,occ) in cases.items():
        scene=args.output/"scenes"/name/"scene.xml"
        placed=[(*assets[uid],xy,yaw) for uid,xy,yaw in selection]
        records,top=compose(args.template,scene,placed,bins=bins,light=light,occluder=occ)
        model,data=open_scene(scene)
        instances=frame(model,data,records,args.output/"rgbd"/name,args.output/"annotations"/name,scene)
        rows.append(dict(frame=name,split="train",source_asset_family=records[0]["asset_family"],
                         scene=str(scene.relative_to(args.output)),rgb=f"rgbd/{name}/rgb.png",
                         labels=f"annotations/{name}/labels.json",instance_count=len(instances),
                         defect_pixels=sum(i["visible_defect_pixels"] for i in instances),
                         light_scale=light,occlusion_fixture=occ))
        print(name,len(instances),rows[-1]["defect_pixels"],flush=True)
    publish_inference_inputs(args.output,rows)
    dump(args.output/"dataset.json",dict(split_policy="One photogrammetry family: all synthetic images train only. Independent synthetic validation and test are empty.",
                                        train=rows,validation=[],test=[]))
    def files(ids): return [args.output/"annotations"/name/"preview.png" for name in ids]
    ids=["guiqi_small_clear","guiqi_medium_clear","guiqi_large_clear",
         "tainong1_small_clear","tainong1_medium_abrasion","tainong1_large_clear",
         "jinhuang_small_clear","jinhuang_medium_decay_like","jinhuang_large_clear"]
    montage(files(ids),args.output/"assets_preview/sizes_and_cultivars.png",ids)
    ids=["guiqi_medium_clear","guiqi_medium_light","guiqi_medium_spot",
         "guiqi_medium_abrasion","guiqi_medium_decay_like","occlusion"]
    montage(files(ids),args.output/"defect_preview/guiqi_appearance.png",ids)
    # Project the physical bin centers through the calibrated optical frame.
    path=args.output/"scene_preview/sorting_station.png"
    path.parent.mkdir()
    im=Image.open(args.output/"annotations/sorting_station/preview.png")
    d=ImageDraw.Draw(im)
    calibration=json.loads((args.output/"rgbd/sorting_station/calibration.json").read_text())
    K=np.array(calibration["K"])
    W=np.array(calibration["world_to_optical"])
    for label,bin_ in workcell()["bins"].items():
        optic=W@[*bin_["xy"],.74,1.]
        px=K@optic[:3]
        d.text(tuple(px[:2]/px[2]-[25,0]),label.upper(),fill="white",stroke_width=2,stroke_fill="black")
    im.save(path)


if __name__=="__main__":
    main()
