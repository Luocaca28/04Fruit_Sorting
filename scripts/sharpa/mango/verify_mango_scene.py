"""Check physical settling, reach assumptions and low-force fingertip contact."""
import argparse
import csv
from itertools import combinations
import json
from pathlib import Path
import sys

import mujoco
import numpy as np
from PIL import Image

from fruit_sorting.simulation.mango_assets import ASSETS, load_config
from fruit_sorting.simulation.mango_scene import compose, open_scene, workcell

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"fruit_grasp"))
from grasp_roll_v2 import DIGITS, WristIK
from run_grasp import APPROACH_PROGRESS

PLAN=Path(__file__).resolve().parents[1]/"fruit_grasp/grasp_plan.json"


def save(path, payload):
    path.write_text(json.dumps(payload,ensure_ascii=False,allow_nan=False,indent=2)+"\n")


def surface_points(path):
    vertices,faces=[],[]
    for line in path.read_text().splitlines():
        if line.startswith("v "):
            vertices.append(list(map(float,line.split()[1:])))
        if line.startswith("f "):
            faces.append([int(x.split("/")[0])-1 for x in line.split()[1:]])
    return np.asarray(vertices),np.asarray(faces)


def point_to_mesh(point, triangles):
    """Euclidean distance to triangle interiors or to their three edges."""
    a,b,c=triangles.transpose(1,0,2)
    u=b-a
    v=c-a
    normal=np.cross(u,v)
    normal/=np.linalg.norm(normal,axis=1)[:,None]
    d=np.sum((point-a)*normal,axis=1)
    projection=point-d[:,None]*normal
    signs=np.stack([np.sum(np.cross(q-p,projection-p)*normal,axis=1)
                    for p,q in ((a,b),(b,c),(c,a))])
    distances=[np.min(abs(d[np.all(signs>=-1e-12,axis=0)]),initial=np.inf)]
    for p,q in ((a,b),(b,c),(c,a)):
        edge=q-p
        t=np.clip(np.sum((point-p)*edge,axis=1)/np.sum(edge**2,axis=1),0,1)
        distances.append(np.linalg.norm(p+edge*t[:,None]-point,axis=1).min())
    return float(min(distances))


def paired(model,data,geom,other_geom=None):
    for j,c in enumerate(data.contact):
        ids=set(map(int,c.geom))
        if geom in ids and (other_geom is None or other_geom in ids):
            f=np.zeros(6)
            mujoco.mj_contactForce(model,data,j,f)
            yield next(iter(ids-{geom})),float(f[0]),c


def reach_screen(model,data,plan,meta):
    cfg=workcell()
    wrist=model.site("wave_wrist_site").id
    ik=WristIK(model,wrist,plan["arm"])
    reference=plan["center"]
    base_mount_z=.32
    locations={"infeed":cfg["infeed_center_m"],"inspection":cfg["inspection_center_m"],
               **{k:v["xy"] for k,v in cfg["bins"].items()}}
    results={}
    for name,xy in locations.items():
        delta=np.array([*xy,.72+meta["dimensions_m"][2]+.09])-reference-[0,0,base_mount_z]
        try:
            q=ik.solve(delta,plan["arm"])
            results[name]=dict(ik=True,wrist_world_m=(ik.origin+delta).tolist(),
                               min_joint_margin_rad=float(np.min(np.minimum(q-ik.lo,ik.hi-q))))
        except RuntimeError as exc:
            results[name]=dict(ik=False,reason=str(exc))
    width=meta["dimensions_m"][1]
    weight=9.81*meta["mass_kg"]
    fmax=meta["physics"]["reference_force_soft_N"]
    ideal_capacity=5*fmax*meta["physics"]["pad_friction"][0]
    # CG-neutral, optimistic static friction-only screening. It deliberately
    # ignores unequal loading, moment arm, acceleration and contact stability.
    return dict(wrist_targets=results, fruit_width_m=width,
                reference_tested_width_m=cfg["reach_screen"]["reference_tested_grip_width_m"],
                within_tested_width=width<=cfg["reach_screen"]["reference_tested_grip_width_m"],
                weight_N=weight, ideal_equal_normal_needed_per_pad_N=weight/(5*meta["physics"]["pad_friction"][0]),
                ideal_friction_capacity_N=ideal_capacity,
                nominal_arm_payload_kg=3., nominal_hand_mass_kg=1.3,
                nominal_combined_mass_without_adapter_kg=1.3+meta["mass_kg"],
                model_hand_and_adapter_kg=1.31511+.02638,
                model_combined_mass_kg=1.31511+.02638+meta["mass_kg"],
                friction_only_margin_N=ideal_capacity-weight,
                handling_status="unvalidated / do not enable automatic grasp")


def settle_check(output,template,assets,plan):
    evidence=[]
    for folder in sorted(assets.glob("*")):
        meta_path=folder/"asset.json"
        if not meta_path.exists():
            continue
        meta=json.loads(meta_path.read_text())
        if meta["appearance"]["id"] not in ("clear","abrasion","decay_like"):
            continue
        if meta["cultivar"]=="guiqi" and meta["appearance"]["id"]!="clear":
            continue
        path=output/"physics"/meta["asset_id"]/"scene.xml"
        instances,top=compose(template,path,[(folder,meta,workcell()["infeed_center_m"],0)])
        m,d=open_scene(path,4.0)
        geom=m.geom("mango_01_collision").id
        vis=m.geom("mango_01_visual").id
        assert m.nu==29 and m.nsensor==5 and m.neq==0
        assert m.joint("mango_01_free").type[0]==mujoco.mjtJoint.mjJNT_FREE
        assert m.geom_contype[vis]==0 and m.geom_conaffinity[vis]==0
        assert m.geom_dataid[vis]==m.geom_dataid[geom]
        assert np.isclose(d.body("mango_01").subtree_com[2],d.body("mango_01").xpos[2])
        np.testing.assert_allclose(m.body("mango_01").inertia,meta["principal_inertia_kg_m2"])
        contacts=list(paired(m,d,geom,m.geom("grasp_table").id))
        support=sum(x[1] for x in contacts)
        depth=max((-float(c.dist) for _,_,c in contacts),default=0.)
        pos=d.body("mango_01")
        verts,tri=surface_points(folder/"fruit.obj")
        lowest=float((verts@pos.xmat.reshape(3,3).T+pos.xpos)[:,2].min())
        roll_speed=float(np.linalg.norm(d.qvel[-6:][:3]))
        other_contacts=[m.geom(other).name for other,f,c in paired(m,d,geom)
                        if f>.005 and other!=m.geom("grasp_table").id]
        result=dict(asset=meta["asset_id"],settle_seconds=4.0,mass_kg=meta["mass_kg"],support_N=support,
                    body_weight_N=meta["mass_kg"]*9.81,visual_bottom_gap_mm=1000*(lowest-top),
                    penetration_mm=1000*depth,linear_speed_m_s=roll_speed,
                    unexpected_contacts=other_contacts,reach=reach_screen(m,d,plan,meta),
                    same_mesh_visual_and_collision=True)
        result["settled_ok"]=bool(.9*result["body_weight_N"]<support<1.1*result["body_weight_N"]
                                  and -.002<lowest-top<.002 and roll_speed<.008 and not other_contacts)
        evidence.append(result)
        print(meta["asset_id"],"settling",result["settled_ok"],flush=True)
    return evidence


def fingertip_test(output,template,assets,plan,asset_id):
    folder=assets/asset_id
    meta=json.loads((folder/"asset.json").read_text())
    path=output/"physics"/f"{asset_id}_probe"/"scene.xml"
    _,top=compose(template,path,[(folder,meta,workcell()["infeed_center_m"],0.)])
    m,d=open_scene(path)
    geom=m.geom("mango_01_collision").id
    pads={m.geom(f"wave_left_{digit}_fingertip_collision").id:digit for digit in DIGITS}
    sensor={digit:m.sensor(f"touch_{digit}").adr[0] for digit in DIGITS}
    hand=plan["qf"]+APPROACH_PROGRESS@plan["dirs"]
    lo=np.maximum(m.jnt_range[7:29,0],m.actuator_ctrlrange[7:,0])
    hi=np.minimum(m.jnt_range[7:29,1],m.actuator_ctrlrange[7:,1])
    hand=np.clip(hand,lo+1e-5,hi-1e-5)
    ik=WristIK(m,m.site("wave_wrist_site").id,plan["arm"])
    scratch=mujoco.MjData(m)
    scratch.qpos[:]=d.qpos
    root_delta=d.body("mango_01").xpos-plan["center"]-[0.,0.,.32]
    seed=ik.solve(root_delta+[0,0,.10],plan["arm"])
    hit=None
    for rise in np.arange(.09,-.015,-.001):
        q=ik.solve(root_delta+[0,0,rise],seed)
        scratch.qpos[:29]=np.r_[q,hand]
        mujoco.mj_forward(m,scratch)
        gap=min(mujoco.mj_geomDistance(m,scratch,g,geom,.20,None) for g in pads)
        if gap<.0015:
            hit=float(rise)
            break
    if hit is None:
        return dict(asset=asset_id,pass_contact=False,reason="No fingertip hover target")
    start=hit+.017
    qstart=ik.solve(root_delta+[0,0,start],seed)
    d.qpos[:29]=np.r_[qstart,hand]
    d.qvel[:]=0
    d.ctrl[:]=d.qpos[:29]
    mujoco.mj_forward(m,d)
    vertices,faces=surface_points(folder/"fruit.obj")
    observed=[]
    failure=""
    trace=[]
    for step in range(3000):
        if step>=120 and step%5==0:
            rise=start-.009*((step-120)*m.opt.timestep)
            d.ctrl[:7]=ik.solve(root_delta+[0,0,rise],d.ctrl[:7])
        mujoco.mj_step(m,d)
        mujoco.mj_forward(m,d)
        if np.any(d.warning.number):
            failure="MuJoCo warning during probe"
            break
        pairs=[(other,f,c) for other,f,c in paired(m,d,geom) if other!=m.geom("grasp_table").id]
        touch={digit:float(d.sensordata[adr]) for digit,adr in sensor.items()}
        trace.append(dict(step=step,time_s=float(d.time),
                          contact_force_peak_N=max((f for _,f,_ in pairs),default=0.),**touch))
        for other,f,c in pairs:
            if f<=.02:
                continue
            if other not in pads:
                failure=f"Non-pad contacted fruit: {m.geom(other).name}"
                break
            name=pads[other]
            if f>=meta["physics"]["reference_force_soft_N"]:
                failure="Applied force reached the soft engineering limit"
                break
            if touch[name]<.02:
                continue
            target=d.body("mango_01")
            check=(c.pos-target.xpos)@target.xmat.reshape(3,3)
            observed.append(dict(digit=name,paired_normal_N=f,raw_touch_N=touch[name],
                                 point_world_m=c.pos.tolist(),visual_gap_mm=1000*point_to_mesh(check,vertices[faces]),
                                 signed_gap_mm=float(c.dist*1000),sim_time_s=float(d.time)))
        if failure or observed:
            break
    with (path.parent/"probe_trace.csv").open("w",newline="") as f:
        if trace:
            writer=csv.DictWriter(f,fieldnames=list(trace[0]))
            writer.writeheader()
            writer.writerows(trace)
    return dict(asset=asset_id,pass_contact=bool(observed and not failure and
                all(x["visual_gap_mm"]<2 and x["signed_gap_mm"]>-.8 for x in observed)),
                peak_paired_normal_N=max((row["contact_force_peak_N"] for row in trace),default=0.),
                contacts=observed,reason=failure or ("" if observed else "No validated touch in allotted probe"))


def verify_layout(output):
    model,data=open_scene(output/"scenes/sorting_station/scene.xml")
    cfg=workcell()
    table_center=model.geom("grasp_table").pos[:2]
    table_extent=model.geom("grasp_table").size[:2]
    outlines={}
    for name,bin_ in cfg["bins"].items():
        box=np.asarray(bin_["xy"])
        extent=np.asarray(bin_["inner_xy"])/2+.010
        assert np.all(abs(box-table_center)+extent<table_extent)
        assert model.geom(f"bin_{name}_floor").id>=0
        outlines[name]=(box,extent)
    for (_, (xy1,half1)), (_, (xy2,half2)) in combinations(outlines.items(),2):
        assert np.any(abs(xy1-xy2)>=half1+half2)
    mango=model.geom("mango_01_collision").id
    bench=model.geom("grasp_table").id
    active=[model.geom(other).name for other,force,_ in paired(model,data,mango)
            if force>.005]
    assert active and set(active)=={model.geom(bench).name}
    unexpected=[]
    for contact in data.contact:
        names=[model.body(int(model.geom_bodyid[int(g)])).name for g in contact.geom]
        if any(name.startswith(("link","wave_")) for name in names):
            unexpected.append(names)
    assert not unexpected
    return dict(bins=list(outlines),nonoverlapping_on_bench=True,fruit_support_geoms=active,
                robot_contacts=unexpected)


def verify_masks(output):
    rows=json.loads((output/"dataset.json").read_text())["train"]
    total=visible_defects=0
    for row in rows:
        name=row["frame"]
        path=output/"annotations"/name
        mask=np.asarray(Image.open(path/"instance.png"))
        defect=np.asarray(Image.open(path/"visible_defects.png"))
        rgb=np.asarray(Image.open(output/row["rgb"]))
        depth=np.load(output/"rgbd"/name/"depth_m.npy")
        records=json.loads((path/"labels.json").read_text())["records"]
        assert mask.shape==defect.shape==depth.shape==rgb.shape[:2]==(720,960)
        assert np.all((defect==0)|(defect==mask))
        assert np.isfinite(depth).all() and depth.min()>0
        for item in records:
            i=item["index"]
            ys,xs=np.nonzero(mask==i)
            assert item["bbox_xywh"]==[int(xs.min()),int(ys.min()),int(np.ptp(xs)+1),int(np.ptp(ys)+1)]
            assert len(xs)==item["visible_pixels"] and int(np.count_nonzero(defect==i))==item["visible_defect_pixels"]
            if item["appearance"]["kind"]=="none":
                assert item["visible_defect_pixels"]==0
            visible_defects+=item["visible_defect_pixels"]>0
            total+=1
    assert visible_defects>=5
    return dict(frames=len(rows),instances=total,instances_with_visible_defects=visible_defects)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--template",required=True,type=Path)
    parser.add_argument("--output",required=True,type=Path)
    parser.add_argument("--assets",default=ASSETS/"derived",type=Path)
    args=parser.parse_args()
    (args.output/"reports").mkdir(exist_ok=True)
    plan={k:np.asarray(v) for k,v in json.loads(PLAN.read_text()).items()}
    report=dict(dataset=verify_masks(args.output),layout=verify_layout(args.output),
                settling=settle_check(args.output,args.template,args.assets,plan),
                contact_tests=[fingertip_test(args.output,args.template,args.assets,plan,x)
                               for x in ("guiqi_small_clear","tainong1_small_clear","jinhuang_small_clear")])
    save(args.output/"reports/verification.json",report)
    if (len(report["settling"]) != 9 or not all(r["settled_ok"] for r in report["settling"])
            or not all(r["pass_contact"] for r in report["contact_tests"][:2])):
        raise SystemExit("Physical verification gate failed; see verification.json")
    print(json.dumps(report["dataset"]),flush=True)
    for test in report["contact_tests"]:
        print(test,flush=True)
