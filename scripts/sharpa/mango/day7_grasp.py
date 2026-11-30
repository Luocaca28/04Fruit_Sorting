"""Live single-fruit Day 7 runs using the Day 6 workcell and phase gates."""

import argparse
from hashlib import sha256
import json
import os
from pathlib import Path
import subprocess
import sys
import traceback
from uuid import uuid4
import xml.etree.ElementTree as ET

import cv2
import mujoco
import numpy as np

from continuous_sorting import CONFIG, Episode, LiveGrasp, ROOT, write_json
from grasp_roll_v2 import PROBE, ease
from single_scan_scene import load_specimen

PROTOCOL = ROOT / "configs/fruits/mango/day7_ablation.json"
STRATEGIES = ("fixed", "tactile")


class Day7Grasp(LiveGrasp):
    def __init__(self, episode, body, target, folder):
        super().__init__(episode, body, target, folder)
        self.args.wrist_bias = (
            np.asarray(self.args.wrist_bias) + episode.condition.get("approach_bias_m", [0., 0., 0.])
        ).tolist()
        write_json(folder / "controller.json", {
            "config": self.cfg, "live_grasp_arguments": vars(self.args),
            "reference_plan": {key: value.tolist() for key, value in self.reference_plan.items()},
            "hand_spread_rad": self.spread.tolist(),
            "hand_command_min_rad": self.command_lo.tolist(),
            "hand_command_max_rad": self.hi[7:].tolist(),
        })


class FixedGrasp(Day7Grasp):
    """Open-loop finger synergies with the original contact and safety gates."""

    def __init__(self, episode, body, target, folder):
        super().__init__(episode, body, target, folder)
        self.fixed = episode.protocol["fixed"]

    def stage(self, name, reason):
        if name == "PROBE":
            self.probe_start = self.data.time
            self.probe_progress = self.progress.copy()
        if name == "WRAP":
            self.wrap_initial = self.probe_progress.copy()
            self.wrap_initial[PROBE] += self.fixed["probe_travel"]
            reason = "Follow preset five-finger closure by elapsed time"
        if name == "LIFT":
            self.lift_initial = self.fixed_progress()
            self.lift_start = self.data.time
        if name == "HOLD":
            reason = "Fixed wrist target and fixed five-finger carry pose"
        super().stage(name, reason)

    def probe_hand(self, closing=True):
        age = self.data.time - self.probe_start + self.dt
        progress = self.probe_progress.copy()
        progress[PROBE] += min(self.fixed["probe_travel"], self.fixed["probe_rate"] * age)
        return self.hand_pose(progress)

    def fixed_progress(self):
        age = self.data.time - self.wrap_start + self.dt
        times = self.fixed["wrap_times_s"]
        goals = np.asarray([self.wrap_initial, *self.fixed["wrap_progress"][1:]])
        return np.array([np.interp(age, times, digit) for digit in goals.T])

    def wrap_hand(self):
        if self.state == "WRAP" or self.state == "GRASP_STABLE":
            progress = self.fixed_progress()
        elif self.state == "LIFT":
            fraction = ease((self.data.time - self.lift_start + self.dt) / self.fixed["lift_ramp_s"])
            progress = self.lift_initial + fraction * (np.asarray(self.fixed["carry_progress"]) - self.lift_initial)
        else:
            progress = self.fixed["carry_progress"]
        age = self.data.time - self.wrap_start
        return self.hand_pose(progress) + ease(age / .75) * self.spread


class AblationEpisode(Episode):
    def __init__(self, output, config, protocol, condition, strategy):
        self.protocol, self.condition, self.strategy = protocol, condition, strategy
        super().__init__(output, config)
        if "pad_slide_mu" in condition:
            self.set_pad_friction(condition["pad_slide_mu"])

    def create_grasp(self, body, target, folder):
        controller = FixedGrasp if self.strategy == "fixed" else Day7Grasp
        return controller(self, body, target, folder)

    def set_pad_friction(self, coefficient):
        """Change only pad-to-scan sliding friction, preserving table and other contacts."""
        tree = ET.parse(self.scene)
        contacts = tree.find("contact")
        fruit = next(iter(self.colliders.values()))
        name = self.model.geom(fruit).name
        fruit_xml = tree.find(f".//geom[@name='{name}']")
        for pad in self.pads:
            assert self.model.geom_priority[fruit] > self.model.geom_priority[pad]
            assert self.model.geom_margin[fruit] == self.model.geom_margin[pad] == 0
            assert self.model.geom_gap[fruit] == self.model.geom_gap[pad] == 0
            ET.SubElement(contacts, "pair", geom1=name, geom2=self.model.geom(pad).name,
                          condim=fruit_xml.get("condim"), solref=fruit_xml.get("solref"),
                          solimp=fruit_xml.get("solimp"),
                          friction=f"{coefficient} {coefficient} .006 .0004 .0004")
        ET.indent(tree)
        tree.write(self.scene, encoding="utf-8", xml_declaration=True)
        self.model = mujoco.MjModel.from_xml_path(str(self.scene))
        mujoco.mj_forward(self.model, self.data)


def experiment_config(protocol, condition):
    config = {**json.loads(CONFIG.read_text()), **json.loads((ROOT / protocol["baseline"]).read_text())}
    for name, y in config["bin_y_overrides_m"].items():
        config["bins"][name]["y_m"] = y
    specimen = config["initial_scene"][0].copy()
    specimen["xy_m"] = (np.asarray(specimen["xy_m"]) + condition.get("xy_delta_m", [0., 0.])).tolist()
    specimen["yaw_deg"] += condition.get("yaw_delta_deg", 0.)
    config["initial_scene"] = [specimen]
    return config


def file_digest(path):
    with path.open("rb") as file:
        return sha256(file.read()).hexdigest()


def git(*args):
    return subprocess.check_output(["git", *args], cwd=ROOT, text=True).strip()


def model_metadata(episode):
    m, d = episode.model, episode.data
    body, collider = next(iter(episode.colliders.items()))
    pairs = {}
    for i, (a, b) in enumerate(zip(m.pair_geom1, m.pair_geom2)):
        if collider in (a, b):
            other = b if a == collider else a
            pairs[m.geom(other).name] = dict(friction=m.pair_friction[i].tolist(),
                                            condim=int(m.pair_dim[i]),
                                            solref=m.pair_solref[i].tolist(),
                                            solimp=m.pair_solimp[i].tolist())
    return dict(
        timestep_s=m.opt.timestep, gravity=m.opt.gravity.tolist(), integrator=int(m.opt.integrator),
        solver=int(m.opt.solver), iterations=m.opt.iterations, cone=int(m.opt.cone),
        impratio=m.opt.impratio, qpos0=d.qpos.tolist(), qvel0=d.qvel.tolist(), ctrl0=d.ctrl.tolist(),
        joint_names=[m.joint(i).name for i in range(m.njnt)],
        actuator_names=[m.actuator(i).name for i in range(m.nu)],
        actuator_gain=m.actuator_gainprm.tolist(), actuator_bias=m.actuator_biasprm.tolist(),
        actuator_ctrlrange=m.actuator_ctrlrange.tolist(), actuator_forcerange=m.actuator_forcerange.tolist(),
        joint_range=m.jnt_range.tolist(), mass_kg=float(m.body_mass[body]),
        inertial_center_m=m.body_ipos[body].tolist(), inertia_diagonal_kg_m2=m.body_inertia[body].tolist(),
        inertia_frame_quaternion=m.body_iquat[body].tolist(), fruit_geom_friction=m.geom_friction[collider].tolist(),
        fruit_geom_priority=int(m.geom_priority[collider]), explicit_fruit_contact_pairs=pairs,
        fingertip_geoms=[dict(name=m.geom(i).name, friction=m.geom_friction[i].tolist(),
                              priority=int(m.geom_priority[i])) for i in episode.pads],
    )


def manifest(episode, protocol_path):
    scene_assets = []
    for element in ET.parse(episode.scene).iter():
        for name, value in element.attrib.items():
            if name.startswith("file"):
                scene_assets.append((episode.scene.parent / value).resolve(strict=True))
    specimen = episode.config["initial_scene"][0]["specimen"]
    mesh_dir, scan = load_specimen(specimen)
    sources = list((ROOT / "scripts/sharpa/mango").glob("*.py"))
    sources += [ROOT / "scripts/sharpa/fruit_grasp" / name for name in (
        "run_grasp.py", "grasp_roll_v2.py", "grasp_humanlike.py", "humanlike_math.py",
        "grasp_approach_scene.py", "workbench_presentation.py", "day3_hold.py", "multifruit_grasp.py",
        "grasp_plan.json", "humanlike_config.json", "approach_scene_config.json")]
    sources += list((ROOT / "src/fruit_sorting").rglob("*.py"))
    sources += [ROOT / episode.protocol["baseline"], CONFIG, protocol_path, mesh_dir.parent / "metadata.json",
                ROOT / episode.config["reference_scene"]]
    for key in ("summary.json", "scene.xml", "track_03/trajectory.csv"):
        sources.append(ROOT / episode.protocol["historical_reference"] / key)
    hashes = {os.path.relpath(path, ROOT): file_digest(path) for path in sorted(set(sources + scene_assets))}
    return dict(run_id=episode.output.name, condition=episode.condition, strategy=episode.strategy,
                command=sys.argv, software=dict(python=sys.version, mujoco=mujoco.__version__,
                numpy=np.__version__, opencv=cv2.__version__, render_backend=os.environ.get("MUJOCO_GL")),
                git_head=git("rev-parse", "HEAD"), menagerie_head=git("-C", "mujoco_menagerie", "rev-parse", "HEAD"),
                files_sha256=hashes, scene_sha256=file_digest(episode.scene), model=model_metadata(episode),
                scan_metadata=scan, experiment=episode.config,
                fixed_policy=episode.protocol["fixed"] if episode.strategy == "fixed" else None)


def run(root, protocol_path, condition_id, strategy):
    protocol = json.loads(protocol_path.read_text())
    condition = next(item for item in protocol["conditions"] if item["id"] == condition_id)
    np.random.seed(condition["seed"])
    cv2.setRNGSeed(condition["seed"])
    config = experiment_config(protocol, condition)
    output = root / f"{condition_id}_{strategy}_{uuid4().hex[:12]}"
    output.mkdir(parents=True, exist_ok=False)
    write_json(output / "experiment_config.json", config)
    episode = AblationEpisode(output.resolve(), config, protocol, condition, strategy)
    write_json(output / "manifest.json", manifest(episode, protocol_path))
    error = ""
    try:
        episode.run()
    except Exception as exc:
        error = str(exc) or exc.__class__.__name__
        episode.transition("SAFE_STOP", error)
        (output / "exception.txt").write_text(traceback.format_exc())
    passed = episode.finish(error, False)
    print(f"Day 7 run {output}", flush=True)
    return 0 if passed else 1


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--protocol", type=Path, default=PROTOCOL)
    parser.add_argument("--condition", required=True)
    parser.add_argument("--strategy", choices=STRATEGIES, required=True)
    args = parser.parse_args()
    return run(args.root, args.protocol.resolve(), args.condition, args.strategy)


if __name__ == "__main__":
    raise SystemExit(main())
