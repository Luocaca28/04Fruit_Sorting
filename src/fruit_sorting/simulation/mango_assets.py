"""Normalize the CC0 mango scan and bake registered appearance/defect atlases."""
import json
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[3]
CATALOG = ROOT/"configs/fruits/mango/catalog.json"
ASSETS = ROOT/"assets/fruits/mango"
SCAN = ASSETS/"source/3DMango001_LQ-1K-JPG.obj"
COLOR = ASSETS/"source/3DMango001_LQ-1K-JPG_Color.jpg"


def load_config():
    return json.loads(CATALOG.read_text())


def classify(rules, appearance_quality, measurement_source, measurement):
    """Illustrative routing based on human/vision quality and one documented measurement."""
    if appearance_quality == "visible_defect":
        return "reject"
    fields = {"vision_size":"long_axis_m_cutoffs", "weighed_mass":"weighed_mass_kg_cutoffs"}
    if (appearance_quality != "clear" or measurement_source not in fields or
            measurement is None or not np.isfinite(measurement) or measurement <= 0):
        return "review"
    low, high = rules[fields[measurement_source]]
    return "small" if measurement < low else "medium" if measurement < high else "large"


def read_scan():
    points, uv, triangles = [], [], []
    for line in SCAN.read_text().splitlines():
        if not line.strip():
            continue
        key, *fields = line.split()
        if key == "v":
            points.append(tuple(map(float,fields[:3])))
        elif key == "vt":
            uv.append(tuple(map(float,fields[:2])))
        elif key == "f":
            triangles.append([tuple(int(i)-1 for i in f.split("/")[:2]) for f in fields])
    points=np.asarray(points)
    centered=points-points.mean(axis=0)
    _, _, basis=np.linalg.svd(centered,full_matrices=False)
    if np.linalg.det(basis)<0:
        basis[2]*=-1
    normalized=centered@basis.T
    normalized-=.5*(normalized.min(axis=0)+normalized.max(axis=0))
    normalized/=np.ptp(normalized,axis=0)
    return normalized,np.asarray(uv),np.asarray(triangles)


def geometry(base, cultivar, dimensions):
    result=base.copy()
    x=2*base[:,0]
    result[:,1]*=1-cultivar["taper"]*x
    result[:,1]+=cultivar["curve"]*(x*x-.3)
    result[:,2]*=1-.07*x
    result-=.5*(result.min(axis=0)+result.max(axis=0))
    return result/np.ptp(result,axis=0)*dimensions


def atlas_coordinates(points, uv, triangles, shape):
    height,width=shape
    positions=np.zeros((height,width,3),np.float32)
    area=np.zeros((height,width),np.float32)
    pixel_uv=uv*np.array([width-1,-(height-1)])+[0,height-1]
    for tri in triangles:
        vertices=points[tri[:,0]]
        a,b,c=pixel_uv[tri[:,1]]
        lo=np.maximum(np.floor(np.min([a,b,c],axis=0)).astype(int),0)
        hi=np.minimum(np.ceil(np.max([a,b,c],axis=0)).astype(int),[width-1,height-1])
        u,v=np.meshgrid(np.arange(lo[0],hi[0]+1),np.arange(lo[1],hi[1]+1))
        orientation=np.column_stack((b-a,c-a))
        det=np.linalg.det(orientation)
        if abs(det)<1e-10:
            continue
        t=(np.stack((u-a[0],v-a[1]),axis=-1)@np.linalg.inv(orientation).T)
        valid=(t[...,0]>=-1e-6)&(t[...,1]>=-1e-6)&(t.sum(axis=-1)<=1+1e-6)
        i,j=v[valid],u[valid]
        positions[i,j]=vertices[0]+t[valid]@(vertices[1:]-vertices[0])
        area[i,j]=np.linalg.norm(np.cross(vertices[1]-vertices[0],vertices[2]-vertices[0]))/abs(det)
    return positions,area


def texture(scan_color, xyz, valid, cultivar, recipe):
    seed=recipe["seed"]
    rng=np.random.default_rng(seed)
    x,y,z=xyz.transpose(2,0,1)
    bands=np.sin(13*x+4*z)*np.sin(5*y-3*z)
    source=scan_color.astype(float)
    luma=source@np.array([.213,.715,.072])
    detail=(luma-np.median(luma[valid]))[...,None]
    base=np.asarray(cultivar["green"])*(1-recipe["ripeness"])+np.asarray(cultivar["ripe"])*recipe["ripeness"]
    blush=np.clip(.8*(z+.22)+.18*bands,0,.65)*recipe["blush"]
    skin=base+(np.asarray(cultivar["blush"])-base)*blush[...,None]
    skin+=.64*detail+.22*(source-source.mean(axis=-1,keepdims=True))
    skin+=2.0*np.sin(55*x+34*y+12*z)[...,None]
    defect=np.zeros(valid.shape,bool)
    kind=recipe["kind"]
    if kind!="none":
        centers=np.asarray(recipe["centers_xyz_normalized"])
        scale=np.asarray(recipe["radii_xyz_normalized"])
        noise=(.10*np.sin(85*x+49*z)+.06*np.sin(126*y-35*x)+.07*np.sin(76*y+84*z))
        responses=[np.sqrt(np.sum(((xyz-center)/(scale*rng.uniform(.87,1.13)))**2,axis=2))
                   for center in centers]
        radius=np.min(responses,axis=0)+noise
        ring=np.clip((1.35-radius)/.54,0,1)
        main=np.clip((1.10-radius)/.42,0,1)
        palette={"spot":([134,108,58],[52,35,24]), "abrasion":([175,130,73],[109,72,43]),
                 "decay_like":([140,103,56],[61,50,30])}
        edge, core=map(np.asarray,palette[kind])
        skin=skin*(1-.74*ring[...,None])+edge*.74*ring[...,None]
        coarse=(8*np.sin(130*x+42*y)*np.cos(101*z+43*x)+.2*detail[...,0])[...,None]
        skin=skin*(1-.88*main[...,None])+(core+coarse)*.88*main[...,None]
        defect=(radius<1.03)&valid
    # Extend the warped/recolored UV islands a few pixels to prevent seam halo.
    import cv2
    empty=(~valid).astype(np.uint8)
    skin=np.uint8(np.clip(skin,0,255))
    skin=cv2.inpaint(skin,empty,3,cv2.INPAINT_NS) if np.any(empty) else skin
    return skin,defect


def build_asset(cultivar_id, size, recipe, root=ASSETS/"derived"):
    cfg=load_config()
    cultivar=cfg["cultivars"][cultivar_id]
    *dims_mm,mass=cultivar["sizes"][size]
    dimensions=np.asarray(dims_mm)*.001
    base,uv,triangles=read_scan()
    points=geometry(base,cultivar,dimensions)
    asset_id=f"{cultivar_id}_{size}_{recipe['id']}"
    folder=root/asset_id
    folder.mkdir(parents=True,exist_ok=False)
    with (folder/"fruit.obj").open("w") as f:
        f.write("# Retargeted ambientCG 3DMango001, meters, CC0\n")
        for point in points:
            f.write("v "+" ".join(map(str,point))+"\n")
        for coord in uv:
            f.write("vt "+" ".join(map(str,coord))+"\n")
        for tri in triangles:
            f.write("f "+" ".join(f"{i+1}/{j+1}" for i,j in tri)+"\n")
    original=np.asarray(Image.open(COLOR).convert("RGB").resize((512,512),Image.Resampling.LANCZOS))
    xyz,areas=atlas_coordinates(points,uv,triangles,original.shape[:2])
    valid=areas>0
    skin,defect=texture(original,xyz/dimensions,valid,cultivar,recipe)
    Image.fromarray(skin).save(folder/"skin.png")
    Image.fromarray(defect.astype(np.uint8)*255).convert("RGB").save(folder/"defect_atlas.png")
    axes=dimensions*.5
    inertia=mass*(np.sum(axes**2)-axes**2)/5
    meta=dict(asset_id=asset_id,asset_family=cfg["asset_family"],model_label=cfg["model_label"],
              cultivar=cultivar_id,cultivar_name=cultivar["name"],configured_size=size,dimensions_m=dimensions.tolist(),
              long_axis_m=dimensions[0],short_axis_m=dimensions[1],shape_index=dimensions[0]/dimensions[1],
              mass_kg=mass,ellipsoid_density_proxy_kg_m3=mass/(4*np.pi*np.prod(axes)/3),
              principal_inertia_kg_m2=inertia.tolist(),physics=cfg["physics"],appearance=recipe,
              defect_surface_area_m2=float(areas[defect].sum()),
              defect_surface_fraction=float(areas[defect].sum()/areas.sum()),
              mesh_bounds_m=[points.min(axis=0).tolist(),points.max(axis=0).tolist()])
    (folder/"asset.json").write_text(json.dumps(meta,ensure_ascii=False,indent=2)+"\n")
    return folder,meta
