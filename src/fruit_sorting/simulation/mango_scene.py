"""Compose free mango instances and physical bins into the existing workbench."""
import json
import math
import os
from pathlib import Path
import xml.etree.ElementTree as ET

import mujoco
import numpy as np

from fruit_sorting.simulation.mango_assets import ROOT
from fruit_sorting.simulation.fruit_models import vector
from fruit_sorting.simulation.workbench_camera import add_camera

WORKCELL = ROOT/"configs/fruits/mango/workcell.json"


def workcell():
    return json.loads(WORKCELL.read_text())


def add_bins(world, top):
    cfg=workcell()
    h=cfg["bin_wall_height_m"]
    for name, tray in cfg["bins"].items():
        x,y=tray["xy"]
        a,b=np.array(tray["inner_xy"])/2
        t=.005
        tray_body=ET.SubElement(world,"body",name=f"bin_{name}",pos=vector([x,y,top]))
        entries=[("floor",[0,0,t],[a+t,b+t,t])]
        for sign in (-1,1):
            entries.append((f"x_{sign}",[sign*(a+t),0,h/2],[t,b+2*t,h/2]))
            entries.append((f"y_{sign}",[0,sign*(b+t),h/2],[a,t,h/2]))
        for part,pos,size in entries:
            ET.SubElement(tray_body,"geom",name=f"bin_{name}_{part}",type="box",
                          pos=vector(pos),size=vector(size),rgba=vector(tray["rgba"]),
                          friction=".65 .005 .0003")


def add_rigid_body(world, contacts, name, meta, pos, quat):
    """Physics creation seam for future soft-body adapters."""
    body=ET.SubElement(world,"body",name=name,pos=vector(pos),quat=vector(quat))
    ET.SubElement(body,"freejoint",name=f"{name}_free")
    ET.SubElement(body,"inertial",pos="0 0 0",mass=str(meta["mass_kg"]),
                  diaginertia=vector(meta["principal_inertia_kg_m2"]))
    ET.SubElement(body,"geom",name=f"{name}_visual",type="mesh",mesh=f"{name}_mesh",
                  material=f"{name}_skin",mass="0",group="2",contype="0",conaffinity="0")
    collision=f"{name}_collision"
    ET.SubElement(body,"geom",name=collision,type="mesh",mesh=f"{name}_mesh",
                  rgba=".6 .8 .2 0",mass="0",group="3",priority="1",
                  condim="6",friction=vector(meta["physics"]["pad_friction"]),
                  solref=".009 1",solimp=".95 .99 .001")
    ET.SubElement(contacts,"pair",geom1=collision,geom2="grasp_table",condim="6",
                  friction=vector(meta["physics"]["table_friction"]),
                  solref=".009 1",solimp=".95 .99 .001")
    return pos+quat


def compose(template, path, placements, *, bins=False, light=1.0, occluder=False,
            body_factory=add_rigid_body):
    """placements contains (asset directory, metadata, XY, yaw degrees)."""
    path.parent.mkdir(parents=True,exist_ok=True)
    tree=ET.parse(template)
    assets=tree.find("asset")
    for element in assets:
        for key,value in list(element.attrib.items()):
            if key.startswith("file") and value:
                element.set(key,os.path.relpath((template.parent/value).resolve(strict=True),path.parent))
    world=tree.find("worldbody")
    world.remove(world.find("body[@name='test_fruit']"))
    contacts=tree.find("contact")
    contacts.remove(contacts.find("pair[@geom1='fruit_collision']"))
    camera=world.find("camera[@name='workbench_rgbd']")
    if camera is None:
        add_camera(tree)
        camera=world.find("camera[@name='workbench_rgbd']")
    if bins:
        camera.set("pos",".76 .08 1.82")
    table=world.find("geom[@name='grasp_table']")
    top=float(table.get("pos").split()[2])+float(table.get("size").split()[2])
    home=tree.find("./keyframe/key[@name='home']")
    qpos=list(map(float,home.get("qpos").split()[:29]))
    if bins:
        add_bins(world,top)
    if occluder:
        # A fixed inspection fixture blocks only part of the overhead view.
        ET.SubElement(world,"geom",name="scanner_fixture",type="box",pos=".61 .085 .825",
                      size=".15 .012 .02",rgba=".29 .32 .34 1")
    for lamp in world.findall("light"):
        for key in ("ambient","diffuse","specular"):
            if key in lamp.attrib:
                lamp.set(key,vector(light*np.fromstring(lamp.get(key),sep=" ")))
    instances=[]
    for index,(folder,meta,xy,yaw) in enumerate(placements,1):
        name=f"mango_{index:02d}"
        for key,filename in (("skin","skin.png"),("mask","defect_atlas.png")):
            ET.SubElement(assets,"texture",name=f"{name}_{key}",type="2d",
                          file=os.path.relpath(folder/filename,path.parent))
        ET.SubElement(assets,"material",name=f"{name}_skin",texture=f"{name}_skin",
                      shininess=".18",specular=".22")
        ET.SubElement(assets,"mesh",name=f"{name}_mesh",
                      file=os.path.relpath(folder/"fruit.obj",path.parent))
        z=top-meta["mesh_bounds_m"][0][2]+.0004
        angle=math.radians(yaw/2)
        quat=[math.cos(angle),0.,0.,math.sin(angle)]
        pos=[*xy,z]
        qpos.extend(body_factory(world,contacts,name,meta,pos,quat))
        instances.append(dict(index=index,name=name,asset_path=str(folder),**meta))
    home.set("qpos",vector(qpos))
    ET.indent(tree)
    tree.write(path,encoding="utf-8",xml_declaration=True)
    return instances,top


def open_scene(path, settle_seconds=.75):
    model=mujoco.MjModel.from_xml_path(str(path))
    data=mujoco.MjData(model)
    mujoco.mj_resetDataKeyframe(model,data,model.key("home").id)
    for _ in range(round(settle_seconds/model.opt.timestep)):
        mujoco.mj_step(model,data)
    mujoco.mj_forward(model,data)
    if np.any(data.warning.number):
        raise RuntimeError(f"MuJoCo warning while settling {path}")
    return model,data
