"""OSMesa rendering helpers for the Panda and Sharpa Wave combination."""

import os
from pathlib import Path

os.environ["MUJOCO_GL"] = "osmesa"
os.environ["PYOPENGL_PLATFORM"] = "osmesa"

import mujoco
import numpy as np
from PIL import Image


ROOT = Path(__file__).resolve().parents[2]
OUTPUT = ROOT / "outputs" / "sharpa"
WIDTH, HEIGHT = 960, 720


def orbit_camera(model, center, direction, distance):
    """The direction points from the target to the camera, in world axes."""
    x, y, z = direction
    camera = mujoco.MjvCamera()
    mujoco.mjv_defaultFreeCamera(model, camera)
    camera.lookat[:] = center
    camera.azimuth = np.degrees(np.arctan2(y, x)) + 180
    camera.elevation = -np.degrees(np.arctan2(z, np.hypot(x, y)))
    camera.distance = distance
    return camera


def wrist_view(model, data, wrist_name, direction, distance=.39):
    wrist = data.site(wrist_name)
    basis = wrist.xmat.reshape(3, 3)
    target = wrist.xpos + basis @ np.array([0, 0, .100])
    return orbit_camera(model, target, basis @ np.asarray(direction), distance)


def save_views(model, data, views):
    model.vis.global_.offwidth = WIDTH
    model.vis.global_.offheight = HEIGHT
    options = mujoco.MjvOption()
    options.geomgroup[3:] = 0
    options.sitegroup[:] = 0
    OUTPUT.mkdir(parents=True, exist_ok=True)
    with mujoco.Renderer(model, height=HEIGHT, width=WIDTH) as renderer:
        for name, camera in views.items():
            renderer.update_scene(data, camera=camera, scene_option=options)
            renderer.scene.flags[mujoco.mjtRndFlag.mjRND_SHADOW] = 0
            path = OUTPUT / name
            Image.fromarray(renderer.render()).save(path)
            print(path)
