"""Build isolated tactile scenes from the validated Panda–Wave combination."""

from dataclasses import dataclass
import os
from pathlib import Path
import sys
import xml.etree.ElementTree as ET

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from render_utils import OUTPUT, mujoco, np
from build_panda_sharpa import MODEL_XML, home_data
from motion_test import PINCH_THUMB, SINGLE, pose


OUT = OUTPUT / "tactile_test"
DIGITS = ("thumb", "index", "middle", "ring", "pinky")
RADIUS = .010
DENSITY = 1000
SITE_PAD = .0008
DYNAMIC_FLEX = .55
DYNAMIC_LIFT = .007


def fmt(values):
    return " ".join(format(float(value), ".12g") for value in values)


def find_by_suffix(count, getter, suffix):
    found = [getter(i) for i in range(count) if getter(i).name.endswith(suffix)]
    if len(found) != 1:
        raise ValueError(f"Expected exactly one compiled item ending with {suffix}")
    return found[0]


@dataclass
class Tip:
    digit: str
    body: str
    collider: str
    reference_site: str
    visual_mesh: str
    geom_id: int
    visual_id: int
    center: np.ndarray
    quat: np.ndarray
    size: np.ndarray

    @property
    def zone(self):
        return f"tactile_{self.digit}_zone"

    @property
    def sensor(self):
        return f"touch_{self.digit}"


class SceneBuilder:
    def __init__(self):
        self.base = mujoco.MjModel.from_xml_path(str(MODEL_XML))
        self.home = home_data(self.base)
        if (self.base.njnt, self.base.nu, self.base.nsensor) != (29, 29, 0):
            raise ValueError("Unexpected source model dimensions")
        m = self.base
        self.tips = {}
        for digit in DIGITS:
            collider = find_by_suffix(m.ngeom, m.geom, f"left_{digit}_fingertip_collision")
            site = find_by_suffix(m.nsite, m.site, f"left_{digit}_fingertip")
            gid = collider.id
            bid = int(collider.bodyid[0])
            if (int(site.bodyid[0]) != bid or m.geom_type[gid] != mujoco.mjtGeom.mjGEOM_CAPSULE
                    or not (m.geom_contype[gid] and m.geom_conaffinity[gid])):
                raise ValueError(f"Invalid {digit} fingertip collision structure")
            local = np.flatnonzero(m.geom_bodyid == bid)
            if [int(g) for g in local if m.geom_contype[g] or m.geom_conaffinity[g]] != [gid]:
                raise ValueError(f"More than one collidable geom on {digit} sensor body")
            visual, = [int(g) for g in local if m.geom_type[g] == mujoco.mjtGeom.mjGEOM_MESH
                       and "elastomer" in m.mesh(int(m.geom_dataid[g])).name.lower()]
            self.tips[digit] = Tip(digit, m.body(bid).name, collider.name, site.name,
                                   m.mesh(int(m.geom_dataid[visual])).name, gid, visual,
                                   m.geom_pos[gid].copy(), m.geom_quat[gid].copy(),
                                   m.geom_size[gid, :2].copy())
        self.closure = {}
        for digit, angles in {"thumb": PINCH_THUMB, **SINGLE}.items():
            target = pose(m, self.home.ctrl, {digit: angles}, pinky_cmc=.07 if digit == "pinky" else None)
            self.closure[digit] = target - self.home.ctrl

    def probe_center(self, digit):
        # Place the sphere tangent to the palmar side at a sampled approach pose.
        tip = self.tips[digit]
        d = home_data(self.base)
        d.qpos[self.base.jnt_qposadr[self.base.actuator_trnid[:, 0]]] += .52 * self.closure[digit]
        mujoco.mj_forward(self.base, d)
        axis = d.geom_xmat[tip.geom_id].reshape(3, 3)[:, 2]
        center = d.geom_xpos[tip.geom_id].copy()
        side = d.geom_xpos[tip.visual_id] - center
        side -= axis * (axis @ side)
        if digit == "thumb":
            # Move the thumb probe 5 mm toward the capsule tip to clear the proximal link.
            tip_direction = d.site(tip.reference_site).xpos - center
            center += np.sign(axis @ tip_direction) * axis * .005
        return center + side / np.linalg.norm(side) * (RADIUS + tip.size[0])

    def build(self, name, digits, *, dynamic=False):
        path = OUT / f"{name}.xml"
        root = ET.parse(MODEL_XML).getroot()
        root.set("model", f"Panda Wave {name}")
        compiler = root.find("compiler")
        mesh_root = MODEL_XML.parent / compiler.attrib.pop("meshdir", "")
        for mesh in root.findall("./asset/mesh[@file]"):
            source = (mesh_root / mesh.get("file")).resolve(strict=True)
            mesh.set("file", os.path.relpath(source, path.parent))
        sensor = ET.SubElement(root, "sensor")
        for tip in self.tips.values():
            body = root.find(f".//body[@name='{tip.body}']")
            ET.SubElement(body, "site", name=tip.zone, type="capsule", pos=fmt(tip.center),
                          quat=fmt(tip.quat), size=fmt(tip.size + SITE_PAD), group="4", rgba="0 0 0 0")
            ET.SubElement(sensor, "touch", name=tip.sensor, site=tip.zone)

        world = root.find("worldbody")
        centers = {digit: self.probe_center(digit) for digit in digits}
        for digit, center in centers.items():
            if dynamic:
                center[2] += DYNAMIC_LIFT
            body = ET.SubElement(world, "body", name=f"probe_{digit}", pos=fmt(center))
            if dynamic:
                ET.SubElement(body, "freejoint", name=f"probe_{digit}_free")
            geom = ET.SubElement(body, "geom", name=f"sphere_{digit}", type="sphere", size=str(RADIUS),
                                 density=str(DENSITY), rgba=".91 .32 .10 1", friction=".4 .004 .0001",
                                 solref=".018 1")
            if dynamic:
                # The rigid moving probe needs a shorter contact time constant
                # than the fixed calibration probe to limit impact penetration.
                geom.set("priority", "1")
                geom.set("solref", ".009 1")
        if dynamic:
            if tuple(digits) != ("index",):
                raise ValueError("The drop fixture is calibrated for one index probe")
            key = root.find("./keyframe/key[@name='home']")
            ctrl = self.home.ctrl + DYNAMIC_FLEX * self.closure["index"]
            qpos = self.home.qpos.copy()
            qpos[self.base.jnt_qposadr[self.base.actuator_trnid[:, 0]]] = ctrl
            key.set("qpos", fmt(np.r_[qpos, centers["index"], 1, 0, 0, 0]))
            key.set("ctrl", fmt(ctrl))
        ET.indent(root, space="  ")
        ET.ElementTree(root).write(path, encoding="utf-8", xml_declaration=True)
        return path, mujoco.MjModel.from_xml_path(str(path))

    def tip_inventory(self):
        result = {}
        for digit, tip in self.tips.items():
            site = self.base.site(tip.reference_site)
            result[digit] = {
                "body": tip.body, "collider": tip.collider, "visual_mesh": tip.visual_mesh,
                "original_site": tip.reference_site, "original_site_size_m": site.size.tolist(),
                "original_site_type": mujoco.mjtGeom(int(site.type[0])).name,
                "sensor_zone": tip.zone, "sensor": tip.sensor,
                "sensor_capsule_radius_and_half_length_m": (tip.size + SITE_PAD).tolist(),
            }
        return result
