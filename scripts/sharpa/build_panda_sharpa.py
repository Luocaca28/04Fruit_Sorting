"""Attach the official Wave wrist to the official Panda flange with MjSpec."""

from pathlib import Path
import os
import xml.etree.ElementTree as ET

import mujoco
import numpy as np


ROOT = Path(__file__).resolve().parents[2]
MENAGERIE = ROOT / "mujoco_menagerie"
PANDA = MENAGERIE / "franka_emika_panda" / "panda_nohand.xml"
WAVE = MENAGERIE / "sharpa_wave" / "left_hand.xml"
MODEL_XML = ROOT / "outputs" / "sharpa" / "panda_sharpa.xml"
PREFIX = "wave_"
WRIST_OFFSET = .008


def load_spec(path):
    spec = mujoco.MjSpec.from_file(str(path))
    # The two source mesh directories are relative to different XML files.
    mesh_dir = path.parent / spec.compiler.meshdir
    for mesh in spec.meshes:
        mesh.file = str((mesh_dir / mesh.file).resolve(strict=True))
    spec.compiler.meshdir = ""
    return spec


def match_panda_palette(panda, hand):
    """Give the attached Wave shell and pads the Panda material finish."""
    for wave_name, panda_name in (("silver", "white"), ("green", "dark_grey")):
        wave_material = hand.material(wave_name)
        panda_material = panda.material(panda_name)
        wave_material.rgba = panda_material.rgba
        wave_material.specular = panda_material.specular
        wave_material.shininess = panda_material.shininess


def combined_spec():
    panda = load_spec(PANDA)
    hand = load_spec(WAVE)
    match_panda_palette(panda, hand)
    flange = panda.site("attachment_site")
    hand.body("left_hand_C_MC").pos = [0, 0, WRIST_OFFSET]
    # Both mount frames use +Z away from the flange and share the XY axes.
    panda.attach(hand, prefix=PREFIX, site=flange)
    panda.option.cone = hand.option.cone

    # Fit a 4.6 mm aluminium plate between the flange and Wave's rear mesh.
    rotation = np.zeros(9)
    mujoco.mju_quat2Mat(rotation, flange.quat)
    position = flange.pos + rotation.reshape(3, 3) @ [0, 0, .002]
    panda.body("attachment").add_geom(
        name="sharpa_adapter", type=mujoco.mjtGeom.mjGEOM_CYLINDER,
        pos=position, quat=flange.quat, size=[.026, .0023, 0],
        density=2700, material="white",
    )

    panda.modelname = "Panda with left Sharpa Wave"
    panda.visual.global_.offwidth = 960
    panda.visual.global_.offheight = 720
    panda.visual.headlight.ambient = [.34, .34, .34]
    panda.visual.headlight.diffuse = [.66, .66, .66]
    panda.visual.headlight.specular = [.15, .15, .15]
    panda.add_texture(name="sharpa_sky", type=mujoco.mjtTexture.mjTEXTURE_SKYBOX,
                      builtin=mujoco.mjtBuiltin.mjBUILTIN_GRADIENT,
                      rgb1=[.27, .38, .49], rgb2=[.04, .06, .08], width=256, height=256)
    panda.add_texture(name="sharpa_floor", type=mujoco.mjtTexture.mjTEXTURE_2D,
                      builtin=mujoco.mjtBuiltin.mjBUILTIN_CHECKER, width=128, height=128,
                      rgb1=[.28, .35, .42], rgb2=[.20, .27, .34])
    ground = panda.add_material(name="sharpa_floor", texrepeat=[2, 2], texuniform=True)
    ground.textures[mujoco.mjtTextureRole.mjTEXROLE_RGB] = "sharpa_floor"
    panda.worldbody.add_geom(name="floor", type=mujoco.mjtGeom.mjGEOM_PLANE,
                            size=[0, 0, .05], material="sharpa_floor")
    return panda


def home_data(model):
    data = mujoco.MjData(model)
    mujoco.mj_resetDataKeyframe(model, data, model.key("home").id)
    mujoco.mj_forward(model, data)
    return data


def assert_dimensions(model):
    counts = model.njnt, model.nq, model.nv, model.nu
    if counts != (29, 29, 29, 29):
        raise RuntimeError(f"Incorrect combined model dimensions: {counts}")


def main():
    spec = combined_spec()
    model = spec.compile()
    assert_dimensions(model)
    scene = ET.fromstring(spec.to_xml())
    for mesh in scene.findall("./asset/mesh"):
        mesh.set("file", os.path.relpath(mesh.get("file"), MODEL_XML.parent))
    ET.indent(scene, space="  ")
    MODEL_XML.parent.mkdir(parents=True, exist_ok=True)
    temporary = MODEL_XML.with_suffix(".tmp.xml")
    try:
        temporary.write_text(ET.tostring(scene, encoding="unicode") + "\n", encoding="utf-8")
        assert_dimensions(mujoco.MjModel.from_xml_path(str(temporary)))
        temporary.replace(MODEL_XML)
    finally:
        temporary.unlink(missing_ok=True)
    print(f"MuJoCo {mujoco.__version__}: 7 arm + 22 hand joints, {model.nu} actuators")
    print(MODEL_XML)


if __name__ == "__main__":
    main()
