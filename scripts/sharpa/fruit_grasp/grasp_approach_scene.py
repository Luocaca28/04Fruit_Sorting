"""Run an open-hand approach over a full-size workbench with existing force control."""

import argparse
import json
from pathlib import Path
import xml.etree.ElementTree as ET

import numpy as np

from grasp_humanlike import HumanlikeGrasp, metrics
from grasp_roll_v2 import (
    ACTIVE_N, DIGITS, HERE, LIFT, MOVE, OUT, SEAT,
    SceneBuilder, WristIK, ease, home_data, mujoco, write_rows,
)
from run_grasp import RADIUS

ROOT = OUT / "approach_scene_optimization"
BASELINE = OUT / "humanlike_optimization"
OPEN_STAGES = ("OPEN_APPROACH", "ALIGN_ABOVE", "SIZE_ESTIMATE")
SIZE_SOURCE = "MuJoCo fruit_collision sphere geom_size"


def fmt(values):
    return " ".join(f"{float(x):.15g}" for x in values)


def geom_bottom(model, data, geom):
    """Compute the lowest world Z of a Sharpa collision primitive or mesh."""
    up = data.geom_xmat[geom].reshape(3, 3)[2]
    size = model.geom_size[geom]
    kind = model.geom_type[geom]
    if kind == mujoco.mjtGeom.mjGEOM_MESH:
        mesh = model.geom_dataid[geom]
        start = model.mesh_vertadr[mesh]
        vertices = model.mesh_vert[start:start + model.mesh_vertnum[mesh]]
        low = np.min(vertices @ up)
    elif kind == mujoco.mjtGeom.mjGEOM_CAPSULE:
        low = -size[0]-abs(up[2])*size[1]
    elif kind == mujoco.mjtGeom.mjGEOM_CYLINDER:
        low = -abs(up[2])*size[1]-np.sqrt(max(0., 1.-up[2]**2))*size[0]
    else:
        raise ValueError(f"Unsupported hand collider: {model.geom(geom).name}")
    return float(data.geom_xpos[geom, 2]+low)


class ApproachScene(HumanlikeGrasp):
    def __init__(self, plan, folder, cfg):
        self.estimated_radius = None
        self.open_hand = np.zeros(22)
        super().__init__(SceneBuilder(), plan, folder, cfg)
        self.original_progress = self.progress.copy()
        self.configure_scene(plan)
        self.hand_colliders = np.flatnonzero(self.hand & (self.model.geom_contype != 0))
        self.palm_colliders = [g for g in self.hand_colliders
                               if self.model.geom(g).name.startswith("wave_palm")]
        self.planning_model = self.model
        self.scratch = mujoco.MjData(self.planning_model)
        self.scratch.qpos[:] = self.data.qpos
        self.prepare_target()
        self.calibrated_radius = RADIUS
        self.hover, self.scene_info = self.plan_hover()
        self.trace.clear()
        self.frames.clear()
        self.forces.clear()
        self.contacts.clear()
        self.state = "OPEN_APPROACH"
        self.scene_ready = True
        self.sample(self.state)

    def configure_scene(self, plan):
        path = self.folder/"grasp.xml"
        pad_names = [self.model.geom(g).name for g in self.pad_ids]
        tree = ET.parse(path)
        cfg = self.cfg
        self.top = cfg["table_top_m"]
        base_z = cfg["robot_mount_top_m"]
        center = np.r_[plan["center"][:2], self.top+cfg["sphere_radius_m"]]
        world = tree.find("worldbody")
        world.find("body[@name='link0']").set("pos", fmt([0., 0., base_z]))
        fruit = world.find("body[@name='test_fruit']")
        fruit_center = center + [0., 0., .00003]
        fruit.set("pos", fmt(fruit_center))
        fruit.find("geom[@name='fruit_collision']").set("size", str(cfg["sphere_radius_m"]))
        table_x, table_y = cfg["table_center_xy_m"]
        half_x, half_y = np.asarray(cfg["table_size_m"])/2
        thickness = cfg["table_thickness_m"]
        table = world.find("geom[@name='grasp_table']")
        table.set("pos", fmt([table_x, table_y, self.top-thickness/2]))
        table.set("size", fmt([half_x, half_y, thickness/2]))
        leg_z = (self.top-thickness)/2
        for index, (sx, sy) in enumerate(((-1, -1), (-1, 1), (1, -1), (1, 1)), 1):
            leg = world.find(f"geom[@name='table_leg_{index}']")
            leg.set("pos", fmt([table_x+sx*(half_x-.055), table_y+sy*(half_y-.055), leg_z]))
            leg.set("size", fmt([.026, .026, leg_z]))
        ET.SubElement(world, "geom", name="panda_mount", type="box",
                      size=fmt([.145, .145, base_z/2]), pos=fmt([0., 0., base_z/2]),
                      rgba=".23 .27 .32 1")
        home = tree.find("./keyframe/key[@name='home']")
        values = self.model.key_qpos[self.model.key("home").id].copy()
        values[29:32] = fruit_center
        home.set("qpos", fmt(values))
        tree.write(path, encoding="utf-8", xml_declaration=True)

        model = mujoco.MjModel.from_xml_path(str(path))
        self.ik = WristIK(model, self.wrist, plan["arm"])
        # The calibrated wrist-to-fruit vector is preserved while relocating the scene.
        relative_rise = center[2]-plan["center"][2]-base_z
        grasp_arm = self.ik.solve(np.array([0., 0., relative_rise]), plan["arm"])
        self.ik = WristIK(model, self.wrist, grasp_arm)
        # Approach starts above and behind the fruit, with the wrist on the same IK branch.
        self.start = np.array([-.085, -.045, .110])
        values[:7] = self.ik.solve(self.start, grasp_arm)
        home.set("qpos", fmt(values))
        home.set("ctrl", fmt(values[:29]))
        ET.indent(tree, space="  ")
        tree.write(path, encoding="utf-8", xml_declaration=True)
        self.model = model = mujoco.MjModel.from_xml_path(str(path))
        self.ball = model.geom("fruit_collision").id
        self.table = model.geom("grasp_table").id
        self.pad_ids = [model.geom(name).id for name in pad_names]
        self.pad_index = {geom: i for i, geom in enumerate(self.pad_ids)}
        self.data = home_data(model)
        body_names = [model.body(int(b)).name for b in model.geom_bodyid]
        self.hand = np.array([name.startswith("wave_") for name in body_names])
        self.arm = np.array([name.startswith("link") for name in body_names])
        self.ik = WristIK(model, self.wrist, grasp_arm)
        self.grasp_arm = grasp_arm
        self.grasp_center = center
        self.start_ball = self.data.xpos[self.fruit].copy()
        self.plan = {**self.plan, "center": center + MOVE/2}

    def prepare_target(self):
        """Allow an experiment to install an independent planning target."""

    def size_estimate(self):
        return float(self.model.geom_size[self.ball, 0]), SIZE_SOURCE

    def travel_offsets(self):
        return LIFT, MOVE, SEAT

    def height(self):
        return self.data.xpos[self.fruit, 2]-self.model.geom_size[self.ball, 0]-self.top

    def pose_gaps(self, data, colliders):
        model = self.planning_model if data is self.scratch else self.model
        return np.array([mujoco.mj_geomDistance(model, data, int(g), self.ball, .3, None)
                         for g in colliders])

    def select_preshape(self, radius):
        """Match each calibrated pad gap for the current sphere radius in the live scene."""
        model, data = self.planning_model, self.scratch
        data.qpos[:7] = self.grasp_arm
        data.qpos[7:29] = np.clip(self.hand_pose(self.original_progress), self.command_lo, self.hi[7:])
        mujoco.mj_kinematics(model, data)
        # Sphere distance changes by the change in radius at a fixed center.
        targets = self.pose_gaps(data, self.pad_ids) + radius-self.calibrated_radius
        progress = self.original_progress.copy()
        for i, pad in enumerate(self.pad_ids):
            candidates = np.linspace(max(-.30, progress[i]-.10), min(.14, progress[i]+.10), 101)
            candidates = np.sort(np.r_[candidates, progress[i]])
            errors = []
            for value in candidates:
                candidate = progress.copy()
                candidate[i] = value
                data.qpos[7:29] = np.clip(self.hand_pose(candidate), self.command_lo, self.hi[7:])
                mujoco.mj_kinematics(model, data)
                gap = mujoco.mj_geomDistance(model, data, pad, self.ball, .3, None)
                errors.append(abs(gap-targets[i]))
            progress[i] = candidates[np.argmin(errors)]
        data.qpos[7:29] = np.clip(self.hand_pose(progress), self.command_lo, self.hi[7:])
        mujoco.mj_kinematics(model, data)
        regions = {}
        for digit, pad in zip(DIGITS, self.pad_ids):
            segment = np.zeros(6)
            mujoco.mj_geomDistance(model, data, pad, self.ball, .3, segment)
            regions[digit] = (segment[3:]-data.geom_xpos[self.ball]).tolist()
        return progress, regions

    @staticmethod
    def shape_fraction(u):
        # Stagger the five calibrated synergies without changing their final pose.
        return ease((u-np.repeat([0., .02, .035, .05, .065], [5, 4, 4, 4, 5]))/.935)

    def plan_hover(self):
        # Scene geometry is a prior for collision planning. The controller publishes
        # a size estimate and selects its actual preshape only after the dwell.
        model, data = self.planning_model, self.scratch
        radius, _ = self.size_estimate()
        progress, _ = self.select_preshape(radius)
        pre = self.hand_pose(progress)
        table_gap = self.cfg["min_table_clearance_m"]
        hand_gap = self.cfg["min_preshape_fruit_gap_m"]
        palm_gap = self.cfg["min_palm_clearance_m"]
        for raise_m in np.arange(0., .041, .002):
            offset = np.array([0., 0., raise_m])
            data.qpos[:7] = self.ik.solve(offset, self.grasp_arm)
            min_table = min_fruit = np.inf
            for u in np.linspace(0., 1., 41):
                data.qpos[7:29] = np.clip(self.open_hand+self.shape_fraction(u)*(pre-self.open_hand), self.command_lo, self.hi[7:])
                mujoco.mj_kinematics(model, data)
                min_table = min(min_table, min(geom_bottom(model, data, g)
                                               for g in self.hand_colliders)-self.top)
                min_fruit = min(min_fruit, min(self.pose_gaps(data, self.hand_colliders)))
            palm = min(self.pose_gaps(data, self.palm_colliders))
            if min_table >= table_gap and min_fruit >= hand_gap and palm >= palm_gap:
                break
        else:
            raise RuntimeError(f"No safe hover along the calibrated closing path. Last gaps in m: "
                               f"table {min_table:.4f}, fruit {min_fruit:.4f}, palm {palm:.4f}")
        return offset, {
            "table_size_m": self.cfg["table_size_m"], "table_top_m": self.top,
            "robot_mount_top_m": self.cfg["robot_mount_top_m"],
            "grasp_center_m": self.grasp_center.tolist(),
            "hover_wrist_m": (self.ik.origin+offset).tolist(),
            "hover_above_fruit_top_m": float(self.ik.origin[2]+offset[2]
                                           -self.grasp_center[2]-model.geom_size[self.ball, (
                                               2 if model.geom_type[self.ball] == mujoco.mjtGeom.mjGEOM_ELLIPSOID else 0)]),
            "hover_raise_from_grasp_m": float(offset[2]), "planned_palm_gap_m": float(palm),
            "sweep_min_hand_table_gap_m": float(min_table),
            "sweep_min_hand_fruit_gap_m": float(min_fruit),
        }

    def sample(self, phase):
        super().sample(phase)
        if not getattr(self, "scene_ready", False):
            return
        row = self.trace[-1]
        readings = self.forces[-1]
        palm_gap = self.runtime_palm_gap()
        fields = dict(palm_gap_mm=float(1000*palm_gap),
                      diameter_mm=0. if self.estimated_radius is None else 2000*self.estimated_radius)
        row.update(fields)
        readings.update(fields)
        if phase in (*OPEN_STAGES, "PRESHAPE_AND_CLOSE"):
            fruit_hand_contact = any(self.ball in c.geom and
                                     any(self.hand[g] for g in c.geom) for c in self.data.contact)
            if fruit_hand_contact or palm_gap < self.cfg["min_runtime_palm_clearance_m"]:
                raise RuntimeError(f"Unexpected hand proximity/contact in {phase}: palm gap {palm_gap:.4f} m")
            if phase in OPEN_STAGES and np.max(np.abs(self.data.qpos[7:29]-self.open_hand)) > .025:
                raise RuntimeError(f"Hand bent during {phase}")

    def runtime_palm_gap(self):
        return min(self.pose_gaps(self.data, self.palm_colliders))

    def support_weight(self):
        return self.mass*9.81

    def lift_ready(self):
        return self.height() > .042 and self.trace[-1]["ball_table_normal_n"] < .02

    def transport_ready(self):
        return (self.data.xpos[self.fruit]-self.start_ball)[0] >= .080 and self.height() >= .040

    def table_supported(self):
        row = self.trace[-1]
        return (row["ball_table_normal_n"] > .85*self.support_weight()
                and abs(self.height()) < .001 and row["sphere_speed_m_s"] < .004)

    def released_stationary(self):
        return self.table_supported() and self.trace[-1]["sphere_speed_m_s"] < .0005

    def retreat(self, seat, move):
        high = move + np.array([0., -.045, .115])
        self.path(seat, high, 1.28, lambda u: (1-ease((u-.60)/.40))*self.release_hand)

    def after_lift(self):
        """Optional experiment stage after free lift, before transport."""

    def approach(self):
        zero = self.open_hand
        self.stage("OPEN_APPROACH", "Arm approaches with the 22 hand targets held at the open pose")
        self.path(self.start, self.hover, 2.60, lambda _: zero)
        self.stage("ALIGN_ABOVE", "Grasp reference centered over fruit; settle with the hand open")
        self.path(self.hover, self.hover, .34, lambda _: zero)

    def preshape(self):
        zero = self.open_hand
        radius, size_source = self.size_estimate()
        self.stage("SIZE_ESTIMATE", size_source)
        if abs(self.trace[-1]["ball_table_normal_n"]-self.support_weight()) > .07:
            raise RuntimeError("Fruit is not settled on the workbench")
        self.estimated_radius = radius
        self.progress, regions = self.select_preshape(self.estimated_radius)
        self.scene_info.update(radius_m=self.estimated_radius, diameter_m=2*self.estimated_radius,
                               size_source=size_source, size_time_s=self.data.time,
                               target_pad_regions_relative_to_center_m=regions,
                               preshape_progress=self.progress.tolist())
        self.note("size_read", f"{2000*self.estimated_radius:.1f} mm diameter from {size_source}")
        self.path(self.hover, self.hover, .32, lambda _: zero)
        self.stage("PRESHAPE_AND_CLOSE", "Size ready; curve thumb and fingers in staggered order")
        pre = self.hand_pose(self.progress)
        self.path(self.hover, np.zeros(3), 1.36, lambda u: zero+self.shape_fraction(u)*(pre-zero))
        self.path(np.zeros(3), np.zeros(3), .30, lambda _: pre)

    def probe_grasp(self):
        self.stage("PROBE", "Approach the fruit with a slow little-finger touch")
        self.await_event(2.9, .006, self.probe_hand, self.check_probe, "paired filtered pad force")
        self.stage("CONTACT_CONFIRMED", "Little finger force confirmed")
        for _ in range(round(.14/self.dt)):
            self.tick(self.probe_hand(False))
            self.check_probe()

    def close_grasp(self):
        self.probe_grasp()
        self.stage("WRAP", "Coordinate five fingertips with the existing force controller")
        self.wrap_start = self.data.time
        self.await_event(self.cfg.get("wrap_timeout_s", 4.2), .09, self.wrap_hand, self.stable, "opposed five-pad grasp")
        self.stage("GRASP_STABLE", "Five pads loaded and ball motion stabilized")
        self.await_event(.45, .17, self.wrap_hand, self.stable, "stable grasp dwell")

    def lift_and_hold(self, lift):
        self.lift_relative = self.relative()
        self.stage("LIFT", "Stable grasp verified")
        self.path(np.zeros(3), lift, 1.60, lambda _: self.wrap_hand(), self.alive_in_grasp)
        if not self.lift_ready():
            raise RuntimeError("Fruit did not attain free lift")
        self.after_lift()

    def execute(self):
        self.approach()
        self.preshape()
        self.close_grasp()
        lift, move, seat_offset = self.travel_offsets()
        self.lift_and_hold(lift)
        self.stage("TRANSPORT", "Ball clear of table")
        self.path(lift, lift+move, 1.54, lambda _: self.wrap_hand(), self.alive_in_grasp)
        if not self.transport_ready():
            raise RuntimeError("Transport displacement or lift insufficient")
        self.stage("PLACE", "Lower the fruit onto the workbench")
        seat = move+seat_offset
        self.path(lift+move, seat, 1.62, lambda _: self.wrap_hand(), self.alive_in_grasp)
        place_hand = self.data.ctrl[7:].copy()

        self.await_event(.45, .084, lambda: place_hand, self.table_supported, "table resumed support")
        self.stage("RELEASE", "Table support continuously confirmed")
        self.path(seat, seat, 1.15, lambda u: place_hand+u*(self.release_hand-place_hand))
        if np.any(self.normal > ACTIVE_N) or not self.table_supported():
            raise RuntimeError("Fruit still in contact or unsupported at release")
        self.stage("RETREAT", "Open the hand and withdraw from the workbench")
        self.retreat(seat, move)
        self.await_event(self.cfg.get("settle_timeout_s", .45), .22, lambda: self.open_hand,
                         self.released_stationary,
                         "released ball remains stationary")
        self.note("complete", "Full approach, grasp, and place completed")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT)
    parser.add_argument("--config", type=Path, default=HERE/"approach_scene_config.json")
    parser.add_argument("--ffmpeg", default="ffmpeg", help="FFmpeg executable (defaults to PATH)")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--simulate-only", action="store_true")
    mode.add_argument("--render-only", action="store_true")
    args = parser.parse_args()
    cfg = json.loads((HERE/"humanlike_config.json").read_text())
    cfg.update(json.loads(args.config.read_text()))
    if args.render_only and not (args.output/"scene_geometry.json").is_file():
        parser.error("--render-only requires an existing approach scene experiment.")
    if not args.render_only:
        if (args.output/"grasp.xml").exists():
            parser.error("Simulation output exists. Select a fresh --output path or use --render-only.")
        plan = {key: np.asarray(value) for key, value in json.loads((HERE/"grasp_plan.json").read_text()).items()}
        grasp = ApproachScene(plan, args.output, cfg)
        try:
            grasp.execute()
        except RuntimeError as exc:
            grasp.note("failure", str(exc))
        for name, rows in (("grasp_events", grasp.events), ("grasp_trajectory", grasp.trace),
                           ("grasp_contact_force", grasp.forces), ("grasp_contact_pairs", grasp.contacts)):
            write_rows(args.output/(name+".csv"), rows)
        (args.output/"scene_geometry.json").write_text(json.dumps(grasp.scene_info, indent=2)+"\n")
    result = metrics(args.output)
    (args.output/"metrics.json").write_text(json.dumps(result, indent=2)+"\n")
    if result["complete"] and not args.simulate_only:
        from approach_scene_video import render
        render(args.output, cfg, args.ffmpeg)
    return int(not result["complete"])


if __name__ == "__main__":
    raise SystemExit(main())
