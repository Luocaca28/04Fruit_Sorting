"""Render and check independent scanned mangoes in the existing Panda workbench."""
import math
import os
import xml.etree.ElementTree as ET

import mujoco
import numpy as np
from PIL import Image, ImageDraw, ImageFont
import trimesh

from fruit_sorting.simulation.fruit_models import vector
from fruit_sorting.simulation.mango_scene import open_scene
from fruit_sorting.simulation.workbench_camera import capture
from fruit_sorting.simulation.real_mango_scans import stats


def register_visual(assets, body, mesh_prefix, folder, scene_dir):
    for tag, name, path in (
        ("texture", "skin", folder / "base_color.png"),
        ("mesh", "visual", folder / "visual.obj"),
    ):
        props = {"type": "2d"} if tag == "texture" else {}
        ET.SubElement(assets, tag, name=f"{mesh_prefix}_{name}",
                      file=os.path.relpath(path, scene_dir), **props)
    ET.SubElement(assets, "material", name=f"{mesh_prefix}_paint", texture=f"{mesh_prefix}_skin",
                  specular=".12", shininess=".15")
    ET.SubElement(body, "geom", name=f"{mesh_prefix}_visual_geom", type="mesh",
                  mesh=f"{mesh_prefix}_visual", material=f"{mesh_prefix}_paint",
                  group="2", contype="0", conaffinity="0", mass="0")


def write_tree(tree, target):
    target.parent.mkdir(parents=True, exist_ok=True)
    ET.indent(tree)
    tree.write(target, encoding="utf-8", xml_declaration=True)


def compose(template, target, assets_root, entries):
    if not 1 <= len(entries) <= 4:
        raise ValueError("Workbench layout supports one to four independent specimens")
    tree = ET.parse(template)
    assets, world, contacts = (tree.find(key) for key in ("asset", "worldbody", "contact"))
    for element in assets:
        for key, value in list(element.attrib.items()):
            if key.startswith("file") and value:
                source = (template.parent / value).resolve(strict=True)
                element.set(key, os.path.relpath(source, target.parent))
    world.remove(world.find("body[@name='test_fruit']"))
    table_pair = contacts.find("pair[@geom1='fruit_collision']")
    pair_props = {k: v for k, v in table_pair.attrib.items() if k != "geom1"}
    contacts.remove(table_pair)
    tree.find("./visual/global").attrib.update(offwidth="1920", offheight="1200")
    table = world.find("geom[@name='grasp_table']")
    top = float(table.get("pos").split()[2]) + float(table.get("size").split()[2])
    key = tree.find("./keyframe/key[@name='home']")
    qpos = np.fromstring(key.get("qpos"), sep=" ")[:29].tolist()
    slots = [(.69, .03, 12), (.90, .03, -10), (.69, .24, -8), (.90, .24, 14)]
    for meta, (x, y, yaw) in zip(entries, slots):
        name = meta["id"]
        angle = math.radians(yaw) / 2
        quat = [math.cos(angle), 0, 0, math.sin(angle)]
        pos = [x, y, top - meta["mesh_bounds_m"][0][2] + .0004]
        body = ET.SubElement(world, "body", name=name, pos=vector(pos), quat=vector(quat))
        ET.SubElement(body, "freejoint", name=f"{name}_free")
        inertia = np.array(meta["estimated_inertia_kg_m2"])
        fullinertia = inertia[[0, 1, 2, 0, 0, 1], [0, 1, 2, 1, 2, 2]]
        ET.SubElement(body, "inertial", mass=str(meta["estimated_mass_kg"]),
                      pos=vector(meta["estimated_center_of_mass_m"]), fullinertia=vector(fullinertia))
        mesh_dir = assets_root / name / "mujoco"
        register_visual(assets, body, name, mesh_dir, target.parent)
        for index, filename in enumerate(meta["collision_files"]):
            collision = f"{name}_collision_{index}"
            ET.SubElement(assets, "mesh", name=collision, file=os.path.relpath(mesh_dir / filename, target.parent))
            ET.SubElement(body, "geom", name=collision, type="mesh",
                          mesh=collision, mass="0", group="3", rgba="0 0 0 0",
                          priority="1", condim="6", friction="1.0 .006 .0004",
                          solref=".009 1", solimp=".95 .99 .001")
            ET.SubElement(contacts, "pair", geom1=collision, **pair_props)
        qpos.extend(pos + quat)
    key.set("qpos", vector(qpos))
    write_tree(tree, target)


def options():
    opt = mujoco.MjvOption()
    opt.geomgroup[3:] = 0
    opt.sitegroup[:] = 0
    return opt


def camera(lookat, distance, azimuth, elevation, orthographic=False):
    view = mujoco.MjvCamera()
    view.type = mujoco.mjtCamera.mjCAMERA_FREE
    view.lookat[:] = lookat
    view.distance = distance
    view.azimuth = azimuth
    view.elevation = elevation
    view.orthographic = orthographic
    return view


def render(renderer, data, view):
    renderer.update_scene(data, camera=view, scene_option=options())
    return Image.fromarray(renderer.render().copy())


def table_observations(model, data, entries):
    table = model.geom("grasp_table").id
    results = []
    for meta in entries:
        name = meta["id"]
        collision_ids = {model.geom(f"{name}_collision_{index}").id
                         for index in range(len(meta["collision_files"]))}
        force = 0.
        gaps = []
        other = []
        for index, contact in enumerate(data.contact):
            ids = set(contact.geom)
            if ids.isdisjoint(collision_ids):
                continue
            paired = int((ids - collision_ids).pop())
            if paired == table:
                wrench = np.zeros(6)
                mujoco.mj_contactForce(model, data, index, wrench)
                force += wrench[0]
                gaps.append(float(contact.dist * 1000))
            else:
                other.append(model.geom(paired).name)
        joint = data.joint(f"{name}_free")
        results.append(dict(
            time_s=float(data.time), specimen=name, table_contacts=len(gaps),
            table_contact_distances_mm=gaps, table_normal_N=force,
            x_m=float(joint.qpos[0]), y_m=float(joint.qpos[1]), z_m=float(joint.qpos[2]),
            linear_speed_m_s=float(np.linalg.norm(joint.qvel[:3])), other_contacts=other,
        ))
    return results


def workbench(path, output, entries):
    warmup, window = 8., 2.
    model, data = open_scene(path, settle_seconds=warmup)
    names = [meta["id"] for meta in entries]
    touch = [model.sensor(i).name for i, kind in enumerate(model.sensor_type)
             if kind == mujoco.mjtSensor.mjSENS_TOUCH]
    if model.nu != 29 or len(touch) != 5:
        raise RuntimeError("The template must carry Panda + Wave and its five touch sensors")
    stride = max(1, round(.02 / model.opt.timestep))
    steps = round(window / model.opt.timestep)
    samples = []
    for step in range(steps + 1):
        if step % stride == 0 or step == steps:
            mujoco.mj_forward(model, data)
            samples.append(table_observations(model, data, entries))
        if step < steps:
            mujoco.mj_step(model, data)
    if np.any(data.warning.number):
        raise RuntimeError("MuJoCo warning while observing table contact")

    results = []
    for meta, *observations in zip(entries, *samples, strict=True):
        final = observations[-1]
        weight = meta["estimated_mass_kg"] * abs(model.opt.gravity[2])
        xyz = np.array([[obs["x_m"], obs["y_m"], obs["z_m"]] for obs in observations])
        displacement = float(1000 * np.linalg.norm(xyz - xyz[0], axis=1).max())
        fraction = float(np.mean([obs["table_contacts"] > 0 for obs in observations]))
        force_ratio = float(np.mean([obs["table_normal_N"] for obs in observations]) / weight)
        other = sorted({name for obs in observations for name in obs["other_contacts"]})
        results.append(dict(
            **final, estimated_weight_N=float(weight),
            max_body_origin_displacement_mm=displacement, table_contact_fraction=fraction,
            mean_table_force_to_weight=force_ratio, unexpected_contacts_in_window=other,
            pass_table_support=bool(fraction >= .99 and .95 < force_ratio < 1.05 and displacement <= .25 and not other),
        ))
    with mujoco.Renderer(model, width=1920, height=1080) as renderer:
        render(renderer, data, camera([.63, .08, .60], 1.68, 133, -28)).save(
            output / "workbench_1920x1080.png")
        render(renderer, data, camera([.803, .120, .718], .51, 132, -50)).save(
            output / "workbench_close_1920x1080.png")

    _, depth, _ = capture(model, data, output / "rgbd")
    with mujoco.Renderer(model, width=depth.shape[1], height=depth.shape[0]) as renderer:
        renderer.enable_segmentation_rendering()
        renderer.update_scene(data, camera="workbench_rgbd", scene_option=options())
        segmentation = renderer.render().copy()
    instance_ids = np.zeros(depth.shape, dtype=np.uint8)
    for index, (result, name) in enumerate(zip(results, names, strict=True), start=1):
        gid = model.geom(f"{name}_visual_geom").id
        mask = ((segmentation[:, :, 0] == gid) &
                (segmentation[:, :, 1] == mujoco.mjtObj.mjOBJ_GEOM))
        instance_ids[mask] = index
        count = int(mask.sum())
        values = depth[mask]
        result["rgbd_visible_pixels"] = count
        result["rgbd_depth_m"] = stats(values) if count else None
        result["pass_rgbd"] = bool(count >= 500 and np.all(np.isfinite(values))
                                   and np.all((values > 0) & (values < 1.1)))
    near = np.clip((1.04 - depth) / .27, 0, 1)
    Image.fromarray(instance_ids).save(output / "rgbd" / "visible_instance_ids.png")
    Image.fromarray(np.uint8(255 * near)).save(output / "rgbd" / "depth_display.png")
    return (dict(actuators=model.nu, touch_sensors=touch, warmup_s=warmup,
                 observation_window_s=window, observation_count=len(samples),
                 table_acceptance={"min_contact_fraction": .99, "mean_force_to_weight_open_interval": [.95, 1.05],
                                   "max_displacement_mm": .25, "unexpected_contacts_allowed": 0},
                 specimens=results),
            [record for sample in samples for record in sample])


def inspect_hull(path, mesh_dir, visual, meta):
    """Probe actual compiled mesh collision on both sides at three grip stations."""
    specimen = meta["id"]
    root = ET.Element("mujoco", model=f"{specimen}_calibration")
    ET.SubElement(root, "option", gravity="0 0 0")
    assets = ET.SubElement(root, "asset")
    world = ET.SubElement(root, "worldbody")
    names = []
    for i, name in enumerate(meta["collision_files"]):
        hull = f"hull_{i}"
        names.append(hull)
        ET.SubElement(assets, "mesh", name=hull, file=os.path.relpath(mesh_dir / name, path.parent))
        ET.SubElement(world, "geom", name=hull, type="mesh", mesh=hull)
    probe = ET.SubElement(world, "body", name="probe", mocap="true")
    ET.SubElement(probe, "geom", name="pad", type="sphere", size=".008")
    write_tree(ET.ElementTree(root), path)
    model = mujoco.MjModel.from_xml_path(str(path))
    data = mujoco.MjData(model)
    hull_ids = [model.geom(hull).id for hull in names]
    pad_id = model.geom("pad").id
    rows = []
    for x in (-.24, 0, .24):
        for degrees in (-35, 0, 35, 145, 180, 215):
            theta = math.radians(degrees)
            direction = np.array([0, math.cos(theta), math.sin(theta)])
            origin = np.array([visual.extents[0] * x, 0., 0.])

            def distance(radius, closest=None):
                data.mocap_pos[0] = origin + radius * direction
                mujoco.mj_forward(model, data)
                point = np.zeros(6) if closest is not None else None
                best = .3
                for hull in hull_ids:
                    gap = mujoco.mj_geomDistance(model, data, hull, pad_id, .3, point)
                    if gap < best:
                        best = gap
                        if closest is not None:
                            closest[:] = point
                return best

            lo, hi = 0., .16
            if distance(lo) >= 0 or distance(hi) <= 0:
                raise RuntimeError(f"No surface crossing for {specimen} at {x}, {degrees}")
            for _ in range(24):
                midpoint = (hi + lo) / 2
                if distance(midpoint) <= 0:
                    lo = midpoint
                else:
                    hi = midpoint
            closest = np.zeros(6)
            distance(hi, closest)
            visual_gap = trimesh.proximity.closest_point(visual, closest[:3][None, :])[1][0]
            rows.append(dict(specimen=specimen, longitudinal_fraction=x, azimuth_deg=degrees,
                             contact_x_m=closest[0], contact_y_m=closest[1], contact_z_m=closest[2],
                             sphere_center_distance_m=hi, visual_gap_mm=1000 * visual_gap))
    return rows


def portrait_xml(path, mesh, texture):
    root = ET.Element("mujoco", model=path.stem)
    vis = ET.SubElement(root, "visual")
    ET.SubElement(vis, "global", offwidth="960", offheight="720", fovy="35")
    ET.SubElement(vis, "rgba", haze=".10 .12 .12 1")
    ET.SubElement(vis, "headlight", ambient=".49 .49 .49", diffuse=".53 .53 .53",
                  specular=".13 .13 .13")
    assets = ET.SubElement(root, "asset")
    world = ET.SubElement(root, "worldbody")
    ET.SubElement(assets, "texture", name="skin", type="2d", file=os.path.relpath(texture, path.parent))
    ET.SubElement(assets, "material", name="skin", texture="skin", specular=".10", shininess=".17")
    ET.SubElement(assets, "mesh", name="mango", file=os.path.relpath(mesh, path.parent))
    ET.SubElement(world, "geom", type="mesh", mesh="mango", material="skin",
                  contype="0", conaffinity="0")
    ET.SubElement(world, "light", pos="0 -.3 .35", diffuse=".34 .34 .34",
                  specular=".05 .05 .05", castshadow="false")
    write_tree(ET.ElementTree(root), path)


def portraits(output, scan_assets, historical_assets, entries, controls):
    path = output / "portraits"
    views = [("top", 90, -90), ("side", 90, 0), ("end", 0, 0), ("oblique", 69, -35)]
    real = {}
    historical = {}
    items = [(e["id"], scan_assets / e["id"] / "mujoco" / "visual.obj",
              scan_assets / e["id"] / "mujoco" / "base_color.png", True) for e in entries]
    items.extend((name, historical_assets / name / "fruit.obj",
                  historical_assets / name / "skin.png", False) for name in controls)
    for name, mesh, texture, independent in items:
        xml = path / name / "scene.xml"
        portrait_xml(xml, mesh, texture)
        model = mujoco.MjModel.from_xml_path(str(xml))
        data = mujoco.MjData(model)
        mujoco.mj_forward(model, data)
        with mujoco.Renderer(model, width=960, height=720) as renderer:
            for view, azimuth, elevation in views if independent else views[-1:]:
                image = render(renderer, data, camera([0, 0, 0], .27, azimuth, elevation, True))
                image.save(xml.parent / f"{view}.png")
                if view == "oblique":
                    (real if independent else historical)[name] = image
    comparison(output / "independent_scans.png", [(name, real[name]) for name in real],
               "Independent physical mango scans | original skin textures")
    comparison(output / "historical_vs_real.png",
               [(f"Historical {name}", image) for name, image in historical.items()]
               + [("", Image.new("RGB", (1, 1), "#161c1f"))]
               + [(name, image) for name, image in real.items()],
               "Historical single-source variants and independent mango scans")
    for entry in entries:
        name = entry["id"]
        comparison(path / name / "three_views.png",
                   [(view, Image.open(path / name / f"{view}.png")) for view, _, _ in views[:3]], name)


def comparison(path, items, header):
    columns = 3 if len(items) == 3 else 4
    width, height = 640, 480
    rows = (len(items) + columns - 1) // columns
    canvas = Image.new("RGB", (width * columns, 78 + (height + 46) * rows), "#161c1f")
    draw = ImageDraw.Draw(canvas)
    font = "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"
    draw.text((24, 18), header, font=ImageFont.truetype(font, 32), fill="#f7f1e6")
    label = ImageFont.truetype(font, 21)
    for index, (name, image) in enumerate(items):
        row, col = divmod(index, columns)
        x, y = col * width, 78 + row * (height + 46)
        canvas.paste(image.resize((width, height), Image.Resampling.LANCZOS), (x, y))
        draw.text((x + 17, y + height + 8), name, font=label, fill="#f7f1e6")
    canvas.save(path)
