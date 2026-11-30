"""Run the frozen continuous mango workcell with Day 9 safety evidence."""

import argparse
import importlib.metadata
import os
from pathlib import Path
import shutil
import subprocess
import sys
import traceback
from uuid import uuid4
import xml.etree.ElementTree as ET

import cv2
import mujoco
import numpy as np

from continuous_sorting import CONFIG, DIGITS, Episode, LiveGrasp, ROOT, capture, home_data
from day7_analysis import digest, load, save_json
from day7_grasp import model_metadata
from day8_peak_limit import PeakReliefGrasp
from fruit_sorting.perception.mango_multitarget import classify_target, detect_mangoes
from fruit_sorting.simulation.fruit_models import vector
from grasp_roll_v2 import PROBE

SUITE = ROOT/"configs/fruits/mango/day9_validation.json"
DAY8 = ROOT/"outputs/sharpa/mango_compliance/day8"
SOURCE_SNAPSHOT = DAY8/"day7_freeze.json"


def coverage_reason(bbox, valid, margin):
    x0,y0,x1,y1 = map(int,bbox)
    xs = slice(max(0,x0-margin),min(valid.shape[1],x1+margin))
    ys = slice(max(0,y0-margin),min(valid.shape[0],y1+margin))
    if np.any(~valid[ys,xs]):
        return "RGB-D coverage is incomplete at the component boundary"
    return None


def repeats_completed(observation, completed):
    for prior in completed:
        if observation.get("track_id") is not None and observation["track_id"] == prior["track_id"]:
            return True
        distance = np.linalg.norm(np.subtract(observation["center_world_m"],prior["center_world_m"]))
        dims = ("long_axis_m","short_axis_m")
        if distance <= .035 and all(abs(observation[k]-prior[k]) <= .020 for k in dims):
            return True
    return False


def carry_guard_reason(slip, force, slip_limit, force_limit):
    if force > force_limit:
        return "FINGER_FORCE",f"Single-finger normal exceeds {force_limit:.2f} N ({force:.3f} N)"
    if slip > slip_limit:
        return "CARRY_SLIP",f"Wrist-relative carry slip exceeds {1000*slip_limit:.1f} mm ({1000*slip:.3f} mm)"
    return None


def review(reason, code):
    return dict(bin="review",motion_authorized=False,reason=reason,review_code=code)


def experiment(suite, scenario):
    config = {**load(CONFIG), **load(ROOT/scenario.get("base_config",suite["base_config"]))}
    for name,y in config["bin_y_overrides_m"].items():
        config["bins"][name]["y_m"] = y
    for item, delta in zip(config["initial_scene"], scenario.get("yaw_delta_deg",[0]*len(config["initial_scene"])),strict=True):
        item["yaw_deg"] += delta
    return config


class ValidationGuards:
    """Keep the original force controller and add read-only safety guards."""

    def plan_from_observation(self):
        if self.episode.fault == "unreachable_ik":
            x = self.episode.scenario["planner_bias_x_m"]
            self.args.wrist_bias = [x,0.,.001]
            self.episode.inject("unreachable_ik", planner_wrist_bias_m=self.args.wrist_bias)
        try:
            return super().plan_from_observation()
        except RuntimeError as exc:
            self.episode.evidence("PLAN_FAILURE",reason=str(exc))
            raise

    def check_probe(self):
        physically_confirmed = super().check_probe()
        if self.episode.fault == "probe_timeout":
            if physically_confirmed and self.episode.injection is None:
                self.episode.inject("probe_timeout", actual_pinky_n=float(self.normal[PROBE]),
                                    filtered_pinky_n=float(self.filtered[PROBE]))
            return False
        return physically_confirmed

    def stage(self,name,reason):
        if name == "HOLD":
            self.guard_hold_start = self.data.time
        super().stage(name,reason)

    def alive_in_grasp(self):
        super().alive_in_grasp()
        if self.state not in ("LIFT","HOLD","TRANSPORT","PLACE"):
            return
        if self.state=="PLACE" and self.trace[-1]["ball_table_normal_n"]>=.20:
            # A supported seat and release intentionally change the relative pose.
            return
        measured_slip = float(np.linalg.norm(self.relative()-self.lift_relative))
        measured_force = float(np.max(self.normal))
        observed_slip, observed_force = measured_slip, measured_force
        fault = self.episode.fault
        if fault=="hold_slip" and self.state=="HOLD":
            if self.data.time-self.guard_hold_start>=self.episode.scenario["hold_delay_s"]:
                observed_slip = self.episode.scenario["simulated_slip_m"]
                self.episode.inject(fault,real_slip_m=measured_slip,guard_input_slip_m=observed_slip)
        if fault=="force_trip" and self.state=="LIFT":
            observed_force = self.episode.scenario["simulated_force_n"]
            self.episode.inject(fault,real_normal_n=measured_force,guard_input_normal_n=observed_force)
        result = carry_guard_reason(observed_slip,observed_force,self.cfg["slip_abort_m"],self.cfg["abort_force_n"])
        if result:
            code, reason = result
            self.episode.evidence(code,reason=reason,raw_slip_m=measured_slip,raw_force_n=measured_force)
            raise RuntimeError(reason)

    def return_home(self):
        self.episode.completed_observations.append(self.measurement)
        return super().return_home()

    def save(self,error):
        # Legacy low-level collision exits may stop before the slip field is filled.
        if hasattr(self,"lift_relative") and self.trace:
            final = self.trace[-1]
            if "relative_slip_mm" not in final:
                final["relative_slip_mm"] = float(1000*np.linalg.norm(self.relative()-self.lift_relative))
        return super().save(error)


class SystemGrasp(ValidationGuards, LiveGrasp):
    pass


class CandidateGrasp(ValidationGuards, PeakReliefGrasp):
    pass


class SystemEpisode(Episode):
    def __init__(self, output, config, scenario, policy, strategy, relief):
        self.scenario,self.policy,self.strategy = scenario,policy,strategy
        self.condition = scenario  # Day 7 candidate initializer consumes the scenario here.
        self.fault = scenario.get("fault")
        self.relief_config = relief
        self.safety_evidence,self.completed_observations = [],[]
        self.injection = None
        super().__init__(output,config)
        if "light_scale" in scenario:
            self.set_scene_appearance()

    def set_scene_appearance(self):
        tree = ET.parse(self.scene)
        for key,scale in self.scenario["light_scale"].items():
            elem = (tree.find("./visual/headlight") if key=="headlight" else
                    tree.find(f"./worldbody/light[@name='{key}']"))
            for field in ("ambient","diffuse","specular"):
                if field in elem.attrib:
                    elem.set(field,vector(np.asarray(list(map(float,elem.get(field).split())))*scale))
        for material in tree.findall("./asset/material"):
            if material.get("name","").startswith("fruit_"):
                material.attrib.update({key:str(number) for key,number in self.scenario["fruit_material"].items()})
        ET.indent(tree)
        tree.write(self.scene,encoding="utf-8",xml_declaration=True)
        self.model = mujoco.MjModel.from_xml_path(str(self.scene))
        self.data = home_data(self.model)

    def evidence(self,kind,**values):
        record = dict(code=kind,state=self.state,time_s=float(self.data.time),
                      track_id=self.selected["track_id"] if self.selected else None,**values)
        self.safety_evidence.append(record)
        return record

    def inject(self,kind,**values):
        if self.injection is None:
            self.injection = self.evidence("INJECTION",fault=kind,**values)

    def create_grasp(self,body,target,folder):
        controller = CandidateGrasp if self.strategy=="relief" else SystemGrasp
        return controller(self,body,target,folder)

    def check_bin(self,body,route):
        if self.fault=="bad_bin_verification" and self.state=="VERIFY" and self.injection is None:
            self.inject(self.fault,commanded_route=route,verification_route="medium")
            return {**super().check_bin(body,"medium"),"observed_bin_for_fixture_test":"medium"}
        return super().check_bin(body,route)

    def scan(self):
        self.selected = None
        self.transition("SCENE_SCAN","Acquire current infeed RGB-D with the arm in standby")
        folder = self.output/"scans"/f"scan_{len(self.scans)+1:02d}"
        try:
            rgb,depth,camera = capture(self.model,self.data,folder)
        except (RuntimeError,ValueError) as exc:
            self.evidence("RGBD_ACQUISITION",reason=str(exc))
            raise
        mask_rects = self.scenario.get("occlusion_px",[])
        if self.fault=="depth_lost":
            mask_rects = [[0,0,depth.shape[1],depth.shape[0]]]
            self.inject(self.fault,masked_pixels=int(depth.size))
        if mask_rects:
            rgb,depth = rgb.copy(),depth.copy()
            for x0,y0,x1,y1 in mask_rects:
                rgb[y0:y1,x0:x1] = 0
                depth[y0:y1,x0:x1] = 0.
            cv2.imwrite(str(folder/"detector_rgb.png"),cv2.cvtColor(rgb,cv2.COLOR_RGB2BGR))
            np.save(folder/"detector_depth_m.npy",depth)
        valid = np.isfinite(depth)&(depth>0.)
        fraction = float(valid.mean())
        insufficient = fraction < self.policy["min_frame_valid_depth_fraction"]
        measurements,_ = ([],[]) if insufficient else detect_mangoes(
            rgb,depth,camera,self.top,self.config["scan_rois_world_xy_m"])
        if self.fault=="stale_duplicate" and self.completed_observations and self.injection is None:
            prior = self.completed_observations[0]
            packet = {k:v for k,v in prior.items() if k not in ("track_id","decision")}
            measurements.append({**packet,"diagnostic_stale_packet":True})
            self.inject(self.fault,retired_track_id=prior["track_id"])
        observed = self.tracker.update(measurements)
        image = cv2.cvtColor(rgb,cv2.COLOR_RGB2BGR)
        for item in observed:
            self.classify_and_annotate(item,valid,image)
        cv2.imwrite(str(folder/"annotated.png"),image)
        scan = dict(time_s=float(self.data.time),folder=str(folder.relative_to(self.output)),detections=observed,
                    valid_depth_fraction=fraction,occlusion_px=mask_rects,detector_frame_usable=not insufficient)
        self.scans.append(scan)
        save_json(folder/"decisions.json",scan)
        if insufficient:
            reason = f"RGB-D valid depth fraction {fraction:.3f} below configured coverage minimum"
            self.evidence("RGBD_COVERAGE",reason=reason)
            raise RuntimeError(reason)
        eligible = [item for item in observed if item["decision"]["motion_authorized"]
                    and item["track_id"] not in self.attempted and item["track_id"] not in self.delivered
                    and item["track_id"] not in self.review]
        return sorted(eligible,key=lambda item:(item["decision"]["bin"]=="reject",-item["quality"]))

    def classify_and_annotate(self,item,valid,image):
        decision = classify_target(item,self.config)
        track = item["track_id"]
        if repeats_completed(item,self.completed_observations):
            decision = review("Repeat observation of an already processed infeed footprint","STALE_DUPLICATE")
            self.evidence("STALE_DUPLICATE",observed_track_id=track,center_world_m=item["center_world_m"],
                          injected_packet=bool(item.get("diagnostic_stale_packet")))
        else:
            problem = coverage_reason(item["bbox_xyxy"],valid,self.policy["coverage_guard_pixel_margin"])
            if problem:
                decision = review(problem,"INCOMPLETE_RGBD_COVERAGE")
            x,y = item["center_world_m"][:2]
            left,right,bottom,top = self.config["grasp_reach_world_xy_m"]
            if decision["motion_authorized"] and not (left<=x<=right and bottom<=y<=top):
                decision = review("Outside configured grasp reach","OUTSIDE_REACH")
            if not decision["motion_authorized"]:
                self.review[track] = {**item,"decision":decision}
                self.evidence(decision.get("review_code","QUALITY_REVIEW"),observed_track_id=track,
                              reason=decision["reason"])
        item["decision"] = decision
        x1,y1,x2,y2 = item["bbox_xyxy"]
        color = (60,180,255) if not decision["motion_authorized"] else (110,235,120)
        cv2.rectangle(image,(x1,y1),(x2,y2),color,2)
        label = f"T{track:02d} {decision['bin']}"
        if item.get("long_axis_m") is not None and item.get("short_axis_m") is not None:
            label += f" {1000*item['long_axis_m']:.1f}x{1000*item['short_axis_m']:.1f} mm"
        point = (max(5,min(x1,image.shape[1]-300)),max(17,y1-7))
        cv2.putText(image,label,point,cv2.FONT_HERSHEY_SIMPLEX,.47,(10,10,10),3,cv2.LINE_AA)
        cv2.putText(image,label,point,cv2.FONT_HERSHEY_SIMPLEX,.47,color,1,cv2.LINE_AA)


def inventory(output,suite):
    output.mkdir(parents=True,exist_ok=True)
    existing = load(SOURCE_SNAPSHOT)
    files = dict(existing["source_sha256"])
    files.update(existing["model_assets_sha256"])
    for relative,sha in files.items():
        if digest(ROOT/relative)!=sha:
            raise ValueError(f"Frozen Day 7/8 dependency differs: {relative}")
    relevant = set(files)
    relevant.update(str(path.relative_to(ROOT)) for path in (ROOT/"configs").rglob("*.json"))
    relevant.update(str(path.relative_to(ROOT)) for path in (ROOT/"scripts/sharpa/mango").glob("day[789]*.py"))
    relevant.update(("scripts/sharpa/mango/continuous_replay.py","scripts/sharpa/mango/verify_continuous_sorting.py",
                     "scripts/sharpa/mango/single_scan_replay.py","pyproject.toml","environment.yml",
                     str(suite.resolve().relative_to(ROOT))))
    for specimen in ("mango_scan_003","mango_scan_004"):
        asset = ROOT/"assets/fruits/mango/real_scans"/specimen
        relevant.update(str(p.relative_to(ROOT)) for p in (asset/"mujoco").iterdir() if p.is_file())
        relevant.add(str((asset/"metadata.json").relative_to(ROOT)))
    for path in (ROOT/"outputs/sharpa/mango_auto_sorting/day6_continuous/attempt_06/scene.xml",
                 ROOT/"outputs/sharpa/mango_real_scan_grasping/recheck_20261120_210247/normal/grasp.xml"):
        relevant.add(str(path.relative_to(ROOT)))
        for node in ET.parse(path).iter():
            for attr,value in node.attrib.items():
                if attr.startswith("file") and value:
                    relevant.add(str((path.parent/value).resolve(strict=True).relative_to(ROOT)))
    relative_outputs = ("outputs/sharpa/mango_auto_sorting/day6_continuous/attempt_06/summary.json",
                        "outputs/sharpa/mango_tactile_ablation/day7/results.json",
                        "outputs/sharpa/mango_compliance/day8/verification.json")
    relevant.update(relative_outputs)
    tracked = set(subprocess.check_output(["git","ls-files","-z"],cwd=ROOT,text=True).rstrip("\0").split("\0"))
    untracked = []
    hashes = {}
    for relative in sorted(relevant):
        path = ROOT/relative
        hashes[relative] = digest(path)
        if relative.startswith(("scripts/","src/","configs/")) and relative not in tracked:
            untracked.append(relative)
            destination = output/"source_snapshot"/relative
            destination.parent.mkdir(parents=True,exist_ok=True)
            shutil.copyfile(path,destination)
    software = {name:importlib.metadata.version(name) for name in ("mujoco","numpy","scipy","Pillow","matplotlib")}
    software.update(python=sys.version,opencv=cv2.__version__,render_backend=os.getenv("MUJOCO_GL"))
    revisions = {key:subprocess.check_output(["git","rev-parse","HEAD"],cwd=cwd,text=True).strip()
                 for key,cwd in (("git_head",ROOT),("menagerie_head",ROOT/"mujoco_menagerie"))}
    save_json(output/"system_freeze.json",dict(**revisions,software=software,files_sha256=hashes,
        untracked_system_files=untracked,day7_model=existing["model"], day7_controller=existing["nominal_controller"],
        suite=load(suite),official_controller="B", engineering_limits_n={"soft":2.4,"stop":3.}))


def run_case(output,suite_path,case,strategy):
    suite = load(suite_path)
    scenario = next(s for s in suite["scenarios"]+suite["faults"] if s["id"]==case)
    config = experiment(suite,scenario)
    np.random.seed(scenario["seed"])
    cv2.setRNGSeed(scenario["seed"])
    run = output/f"{case}_{strategy}_{uuid4().hex[:12]}"
    run.mkdir(parents=True,exist_ok=False)
    save_json(run/"experiment_config.json",config)
    relief = load(ROOT/suite["candidate_controller"])["peak_limit"] if strategy=="relief" else None
    episode = SystemEpisode(run.resolve(),config,scenario,suite["vision_safety"],strategy,relief)
    assets = {}
    for node in ET.parse(episode.scene).iter():
        for attr,value in node.attrib.items():
            if attr.startswith("file") and value:
                path = (episode.scene.parent/value).resolve(strict=True)
                assets[str(path.relative_to(ROOT)) if path.is_relative_to(ROOT) else path.name] = digest(path)
    model = model_metadata(episode)
    additional_fruit = {episode.model.body(body).name:dict(body_id=int(body),
        mass_kg=float(episode.model.body_mass[body]),inertia_kg_m2=episode.model.body_inertia[body].tolist(),
        inertia_orientation=episode.model.body_iquat[body].tolist(),
        friction=episode.model.geom_friction[geom].tolist(),position_qpos_index=int(episode.qpos_address[body]))
        for body,geom in episode.colliders.items()}
    save_json(run/"manifest.json",dict(run_id=run.name,scenario=scenario,strategy=strategy,model=model,
        all_fruit=additional_fruit,scene_sha256=digest(episode.scene),scene_assets_sha256=assets,
        runner_sha256=digest(Path(__file__)),suite_sha256=digest(suite_path), command=sys.argv,
        relief_config=relief,scope="fault-injection" if episode.fault else "physical-scenario"))
    error,fail_phase = "",None
    try:
        episode.run()
    except Exception as exc:
        error = str(exc) or exc.__class__.__name__
        fail_phase = episode.events[-1]["phase"] if episode.events else episode.state
        phase = "PLAN" if episode.safety_evidence and episode.safety_evidence[-1]["code"]=="PLAN_FAILURE" else fail_phase
        fail_phase = phase
        episode.transition("SAFE_STOP",error,trigger_phase=fail_phase)
        (run/"exception.txt").write_text(traceback.format_exc())
    passed = episode.finish(error,False)
    save_json(run/"safety_evidence.json",dict(events=episode.safety_evidence,injection=episode.injection,
        error=error,failure_phase=fail_phase,delivered={str(k):int(v) for k,v in episode.delivered.items()},
        review_tracks=list(episode.review),attempted_tracks=sorted(episode.attempted),
        used_legacy_acceptance=bool(passed)))
    print(f"Day 9 physical run {run}",flush=True)
    return 0 if passed else 1


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--suite",type=Path,default=SUITE)
    sub = parser.add_subparsers(dest="mode",required=True)
    freeze = sub.add_parser("freeze")
    freeze.add_argument("--output",type=Path,required=True)
    run = sub.add_parser("run")
    run.add_argument("--output",type=Path,required=True)
    run.add_argument("--case",required=True)
    run.add_argument("--strategy",choices=("tactile","relief"),default="tactile")
    args = parser.parse_args()
    if args.mode=="freeze":
        inventory(args.output,args.suite)
        return 0
    return run_case(args.output,args.suite,args.case,args.strategy)


if __name__=="__main__":
    raise SystemExit(main())
