"""Re-run the existing grasp on a larger textured workbench."""

import argparse
import json
from pathlib import Path
import xml.etree.ElementTree as ET

import numpy as np
from PIL import Image

from grasp_approach_scene import ApproachScene, HERE, OUT, fmt
from grasp_humanlike import metrics
from grasp_roll_v2 import WristIK, home_data, mujoco, write_rows

ROOT = OUT/"presentation_scene_optimization"
TABLE_SIZE = [1.24, .88]
TABLE_CENTER = [.87, .10]
THICKNESS = .060


def wood_png(path, seed, boards, rgb, vertical=False):
    """Bake a square grain texture from continuous fibres, bands and knots."""
    size = 1024
    rng = np.random.default_rng(seed)
    coord = np.linspace(0., 1., size)
    x, y = np.meshgrid(coord, coord)
    row = np.minimum(boards-1, (y*boards).astype(int))
    board_shade = rng.uniform(-11, 12, boards)[row]
    warp = .004*np.sin(9*x+19*y)+.002*np.sin(24*x-12*y)
    for knot_x, knot_y in ((.23, .30), (.72, .62), (.47, .84)):
        dx, dy = x-knot_x, y-knot_y
        warp += .024*np.tanh(dy/.012)*np.exp(-(dx/.105)**2-(dy/.052)**2)
        board_shade -= 19*np.exp(-(dx/.038)**2-(dy/.012)**2)
    u = np.clip(y+warp, 0., 1.)
    fine = np.interp(u, coord, rng.normal(0, 6, size))
    coarse = np.interp(u, np.linspace(0., 1., 90), rng.normal(0, 10, 90))
    bands = 4*np.sin(2*np.pi*(u*95+1.4*np.sin(x*6+y*9)))
    seam = 12*np.exp(-(np.sin(np.pi*y*boards)/.025)**2) if boards > 1 else 0.
    shade = board_shade + fine + coarse + bands - seam + rng.normal(0, .9, x.shape)
    image = np.clip(np.asarray(rgb)+shade[..., None]*[1., .84, .65], 0, 255).astype(np.uint8)
    if vertical:
        image = np.rot90(image)
    Image.fromarray(image).save(path)


class WorkbenchScene(ApproachScene):
    def configure_scene(self, plan):
        super().configure_scene(plan)
        path = self.folder/"grasp.xml"
        pad_names = [self.model.geom(i).name for i in self.pad_ids]
        tree = ET.parse(path)
        assets = tree.find("asset")
        world = tree.find("worldbody")
        wood_png(self.folder/"wood_planks.png", 19, 6, [148, 94, 53])
        wood_png(self.folder/"wood_long_grain.png", 24, 1, [125, 76, 43])
        wood_png(self.folder/"wood_upright_grain.png", 29, 1, [116, 70, 39], vertical=True)
        ET.SubElement(assets, "texture", name="bench_top_grain", type="cube",
                      filefront="wood_planks.png", fileback="wood_planks.png",
                      fileleft="wood_long_grain.png", fileright="wood_long_grain.png",
                      fileup="wood_long_grain.png", filedown="wood_long_grain.png")
        for name, file in (("bench_leg_grain", "wood_upright_grain.png"),
                           ("bench_rail_grain", "wood_long_grain.png")):
            ET.SubElement(assets, "texture", name=name, type="cube", file=file)
        for name in ("top", "leg", "rail"):
            ET.SubElement(assets, "material", name=f"bench_{name}", texture=f"bench_{name}_grain",
                          rgba="1 1 1 1", specular=".13", shininess=".22", reflectance="0")
        tabletop = world.find("geom[@name='grasp_table']")
        tabletop.attrib.pop("rgba", None)
        tabletop.set("material", "bench_top")
        for leg in world.findall("geom"):
            if leg.get("name", "").startswith("table_leg_"):
                leg.attrib.pop("rgba", None)
                leg.set("material", "bench_leg")
                leg_z = float(leg.get("size").split()[-1])
                leg.set("size", fmt([.040, .040, leg_z]))
        cx, cy = TABLE_CENTER
        x, y = np.asarray(TABLE_SIZE)/2-.055
        apron_z = self.top-THICKNESS-.045
        for i, side in enumerate((-1, 1), 1):
            ET.SubElement(world, "geom", name=f"bench_long_apron_{i}", type="box",
                          pos=fmt([cx, cy+side*y, apron_z]), size=fmt([x-.04, .018, .045]),
                          material="bench_rail")
            ET.SubElement(world, "geom", name=f"bench_end_apron_{i}", type="box",
                          pos=fmt([cx+side*x, cy, apron_z]), size=fmt([.018, y-.04, .045]),
                          material="bench_rail")
        floor = world.find("geom[@name='floor']")
        floor.attrib.pop("material", None)
        floor.set("rgba", ".24 .28 .31 1")
        sky = assets.find("texture[@name='sharpa_sky']")
        sky.set("rgb1", ".37 .45 .51")
        sky.set("rgb2", ".18 .23 .27")
        light = tree.find("visual/headlight")
        light.set("ambient", ".28 .28 .28")
        light.set("diffuse", ".48 .48 .48")
        ET.SubElement(world, "light", name="overhead_key", pos=".35 -.55 2.3", dir=".12 .24 -1",
                      directional="true", diffuse=".51 .45 .37", specular=".12 .10 .08")
        ET.SubElement(world, "light", name="overhead_fill", pos="1 1.4 2", dir="-.2 -.55 -1",
                      directional="true", diffuse=".24 .28 .33", castshadow="false")
        ET.indent(tree, space="  ")
        tree.write(path, encoding="utf-8", xml_declaration=True)

        self.model = model = mujoco.MjModel.from_xml_path(str(path))
        self.table = model.geom("grasp_table").id
        self.ball = model.geom("fruit_collision").id
        self.pad_ids = [model.geom(name).id for name in pad_names]
        self.pad_index = {gid: i for i, gid in enumerate(self.pad_ids)}
        names = [model.body(int(b)).name for b in model.geom_bodyid]
        self.hand = np.array([n.startswith("wave_") for n in names])
        self.arm = np.array([n.startswith("link") for n in names])
        self.data = home_data(model)
        self.ik = WristIK(model, self.wrist, self.grasp_arm)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT)
    parser.add_argument("--ffmpeg", default="ffmpeg", help="FFmpeg executable (defaults to PATH)")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--simulate-only", action="store_true")
    mode.add_argument("--render-only", action="store_true")
    mode.add_argument("--preview", action="store_true", help="Save contact-angle stills from this run")
    args = parser.parse_args()
    cfg = json.loads((HERE/"humanlike_config.json").read_text())
    cfg.update(json.loads((HERE/"approach_scene_config.json").read_text()))
    cfg.update(table_size_m=TABLE_SIZE, table_center_xy_m=TABLE_CENTER, table_thickness_m=THICKNESS)
    if (args.render_only or args.preview) and not (args.output/"wood_planks.png").is_file():
        parser.error("Select a simulated wood workbench run.")
    if not (args.render_only or args.preview):
        if (args.output/"grasp.xml").exists():
            parser.error("Use a new output directory or --render-only.")
        plan = {key: np.asarray(values) for key, values in
                json.loads((HERE/"grasp_plan.json").read_text()).items()}
        grasp = WorkbenchScene(plan, args.output, cfg)
        try:
            grasp.execute()
        except RuntimeError as exc:
            grasp.note("failure", str(exc))
        for name, rows in (("grasp_events", grasp.events), ("grasp_contact_force", grasp.forces),
                           ("grasp_contact_pairs", grasp.contacts), ("grasp_trajectory", grasp.trace)):
            write_rows(args.output/(name+".csv"), rows)
        (args.output/"scene_geometry.json").write_text(json.dumps(grasp.scene_info, indent=2)+"\n")
        result = metrics(args.output)
        (args.output/"metrics.json").write_text(json.dumps(result, indent=2)+"\n")
        if not result["complete"]:
            return 1
    if not args.simulate_only:
        from workbench_presentation_video import render
        render(args.output, cfg, args.ffmpeg, preview=args.preview)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
