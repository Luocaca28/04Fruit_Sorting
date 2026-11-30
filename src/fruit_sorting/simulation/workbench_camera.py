"""Fixed, calibrated MuJoCo RGB-D camera and evidence export."""
import json
from pathlib import Path
import xml.etree.ElementTree as ET

import mujoco
import numpy as np

from fruit_sorting.simulation.fruit_models import ROOT, vector

CONFIG = ROOT/"configs/sensors/workbench_rgbd.json"


def add_camera(tree):
    cfg = json.loads(CONFIG.read_text())
    eye = np.asarray(cfg["position_m"])
    back = eye - cfg["look_at_m"]
    back /= np.linalg.norm(back)
    right = np.cross([0., 1., 0.], back)
    right /= np.linalg.norm(right)
    up = np.cross(back, right)
    ET.SubElement(tree.find("worldbody"), "camera", name=cfg["name"], mode="fixed",
                  pos=vector(eye), xyaxes=vector(np.r_[right, up]),
                  fovy=str(cfg["vertical_fov_deg"]))


def capture(model, data, folder):
    import cv2

    from fruit_sorting.perception.rgbd import Camera
    cfg = json.loads(CONFIG.read_text())
    name = cfg["name"]
    width, height = cfg["width"], cfg["height"]
    camera_id = model.camera(name).id
    rotation = data.cam_xmat[camera_id].reshape(3, 3) @ np.diag([1., -1., -1.])
    camera = Camera(width, height, height/(2*np.tan(np.deg2rad(model.cam_fovy[camera_id])/2)),
                    rotation, data.cam_xpos[camera_id].copy())
    options = mujoco.MjvOption()
    options.geomgroup[3:] = 0
    options.sitegroup[:] = 0
    with mujoco.Renderer(model, width=width, height=height) as renderer:
        renderer.update_scene(data, camera=name, scene_option=options)
        rgb = renderer.render().copy()
        renderer.enable_depth_rendering()
        depth = renderer.render().copy()
    folder.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(folder/"rgb.png"), cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))
    np.save(folder/"depth_m.npy", depth)
    cv2.imwrite(str(folder/"depth_mm.png"), np.clip(depth*1000, 0, 65535).astype(np.uint16))
    extrinsics = np.eye(4)
    extrinsics[:3, :3] = rotation
    extrinsics[:3, 3] = camera.position_m
    (folder/"calibration.json").write_text(json.dumps(dict(
        width=width, height=height, K=camera.intrinsics.tolist(),
        optical_to_world=extrinsics.tolist(), world_to_optical=np.linalg.inv(extrinsics).tolist(),
        optical_axes="right, down, forward", depth="optical z in meters", distortion=[0]*5,
        table_plane_world_m=[0, 0, 1, -float(model.geom("grasp_table").pos[2]
                                                +model.geom("grasp_table").size[2])]), indent=2)+"\n")
    return rgb, depth, camera


def annotate(rgb, detections, path: Path):
    import cv2

    image = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
    for det in detections:
        x, y, w, h = det["bbox_xywh"]
        u, v = map(round, det["center_pixel"])
        cv2.rectangle(image, (x, y), (x+w, y+h), (240, 230, 100), 2)
        cv2.drawMarker(image, (u, v), (240, 230, 100), cv2.MARKER_CROSS, 14, 2)
        label = f"{det['label']}  {det['diameter_m']*1000:.1f} mm  Q {det['quality']:.2f}"
        cv2.putText(image, label, (x, max(18, y-8)), cv2.FONT_HERSHEY_SIMPLEX,
                    .53, (20, 20, 20), 3, cv2.LINE_AA)
        cv2.putText(image, label, (x, max(18, y-8)), cv2.FONT_HERSHEY_SIMPLEX,
                    .53, (255, 255, 255), 1, cv2.LINE_AA)
    cv2.imwrite(str(path), image)
