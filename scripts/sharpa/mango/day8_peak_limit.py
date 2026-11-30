"""Experimental PLACE-only thumb peak relief on the original rigid scan."""

import argparse
from pathlib import Path
import traceback
from uuid import uuid4

import cv2
import mujoco
import numpy as np

from day7_analysis import DIGITS, digest, load, rows, save_csv, save_json, signal
from day7_grasp import PROTOCOL, AblationEpisode, Day7Grasp, experiment_config, manifest
from day8_risk import CONFIG, analyze_day7_run
from grasp_roll_v2 import ease

STRATEGIES = ("tactile", "relief")


def relief_target(filtered_n, opposed_digits, opposition_n, cfg):
    if opposed_digits < cfg["min_opposite_digits"]:
        return 0.
    load = ease((filtered_n-cfg["engage_filtered_n"])/cfg["span_n"])
    support = ease((opposition_n-cfg["opposition_floor_n"])/cfg["opposition_span_n"])
    return float(load*support)


class PeakReliefGrasp(Day7Grasp):
    """Gate a bounded thumb opening rate using measured opposed pad support."""

    def __init__(self, episode, body, observation, folder):
        super().__init__(episode,body,observation,folder)
        self.relief_config = episode.relief_config
        self.gate = 0.
        self.applied = 0.
        self.relief_samples = []

    def opposed_forces(self):
        normals = np.zeros((len(DIGITS),3))
        buffer = np.zeros(6)
        for index,c in enumerate(self.data.contact):
            a,b = map(int,c.geom)
            if a!=self.ball and b!=self.ball:
                continue
            i = self.pad_index.get(b if a==self.ball else a)
            if i is None:
                continue
            mujoco.mj_contactForce(self.model,self.data,index,buffer)
            normals[i] += (-1. if a==self.ball else 1.)*buffer[0]*c.frame[:3]
        norm = np.linalg.norm(normals,axis=1)
        if norm[0]<=1e-9:
            return 0,0.
        thumb_axis = normals[0]/norm[0]
        normal_dot = (normals[1:]@thumb_axis)/np.maximum(norm[1:],1e-9)
        projected = np.maximum(0., -(self.contact_force_world[1:] @ thumb_axis))
        viable = ((normal_dot<self.relief_config["opposition_cosine"]) &
                  (projected>=self.relief_config["minimum_each_opposed_n"]) & (self.normal[1:]>.02))
        return int(viable.sum()),float(projected[viable].sum())

    def wrap_hand(self):
        pose = super().wrap_hand()
        if self.state!="PLACE":
            return pose
        cfg = self.relief_config
        digits, support = self.opposed_forces()
        target = relief_target(self.filtered[0],digits,support,cfg) if np.all(self.normal>.02) else 0.
        max_step = cfg["state_slew_per_s"]*self.dt
        self.gate += float(np.clip(target-self.gate,-max_step,max_step))
        step = min(cfg["max_open_rate_rad_s"]*self.gate*self.dt,
                   cfg["cumulative_correction_cap_rad"]-self.applied,
                   self.progress[0]+.30)
        # Eliminate opening as soon as the opposed contact gate is lost.
        step = max(0., step) if target else 0.
        self.progress[0] -= step
        self.applied += step
        self.relief_samples.append(dict(time_s=float(self.data.time), gate_target=target, gate_slewed=self.gate,
            thumb_normal_n=float(self.normal[0]), thumb_filtered_n=float(self.filtered[0]),
            opposed_digits=digits, projected_opposition_n=support, requested_open_step_rad=step,
            cumulative_open_correction_rad=self.applied))
        return pose-step*self.plan["dirs"][0]

    def save(self,error):
        result = super().save(error)
        if self.relief_samples:
            save_csv(self.folder/"peak_relief.csv",self.relief_samples)
        return result


class PeakReliefEpisode(AblationEpisode):
    def __init__(self,output,config,protocol,condition,strategy,relief_config):
        self.relief_config=relief_config
        super().__init__(output,config,protocol,condition,strategy)

    def create_grasp(self,body,target,folder):
        controller = PeakReliefGrasp if self.strategy=="relief" else Day7Grasp
        return controller(self,body,target,folder)


def run_trial(output, condition_id, strategy, config):
    assert condition_id in config["conditions"]
    protocol = load(PROTOCOL)
    condition = next(c for c in protocol["conditions"] if c["id"]==condition_id)
    np.random.seed(condition["seed"])
    cv2.setRNGSeed(condition["seed"])
    config_scene = experiment_config(protocol,condition)
    run = output/f"{condition_id}_{strategy}_{uuid4().hex[:12]}"
    run.mkdir(parents=True,exist_ok=False)
    save_json(run/"experiment_config.json",config_scene)
    episode = PeakReliefEpisode(run.resolve(),config_scene,protocol,condition,strategy,config)
    record = manifest(episode,PROTOCOL)
    record.update(peak_relief=config if strategy=="relief" else None,
                  day8_runner_sha256=digest(Path(__file__)))
    save_json(run/"manifest.json",record)
    error = ""
    try:
        episode.run()
    except Exception as exc:
        error = str(exc) or exc.__class__.__name__
        episode.transition("SAFE_STOP",error)
        (run/"exception.txt").write_text(traceback.format_exc())
    return episode.finish(error,False)


def collect(output, runs, config):
    comparisons, individual = [], []
    for condition in config["peak_limit"]["conditions"]:
        pair, manifests = {}, {}
        for strategy in STRATEGIES:
            candidates = list(runs.glob(f"{condition}_{strategy}_*"))
            if len(candidates)!=1:
                raise ValueError(f"Expected one {condition}/{strategy}")
            folder = candidates[0]
            if list(folder.glob("track_*/trajectory.csv")):
                i, digits, _, peaks, _, _ = analyze_day7_run(folder,config["risk"])
            else:
                i, digits, peaks = [], [], []
            record = load(folder/"summary.json")
            entry = {r["phase"]:r for r in i}
            thumb_place = next((r for r in digits if r["digit"]=="thumb" and r["phase"]=="PLACE"),{})
            thumb_peak = next((r for r in peaks if r["scope"]=="FULL" and r["digit"]=="thumb"),{})
            gate = list(folder.glob("track_*/peak_relief.csv"))
            correction = rows(gate[0]) if gate else []
            events = rows(folder/"events.csv")
            result = dict(condition=condition, strategy=strategy, run_id=folder.name,path=str(folder),
                passed=record["passed"],error=record["error"],safe_stop_count=sum(e["state"]=="SAFE_STOP" for e in events),
                thumb_place_peak_n=thumb_place.get("peak_n"),
                thumb_place_high_duration_s=thumb_place.get("above_1.80n_duration_s"),
                thumb_place_impulse_ns=thumb_place.get("integral_ns"),
                full_peak_n=entry.get("FULL",{}).get("max_any_finger_n"),
                max_hold_slip_mm=entry.get("HOLD",{}).get("max_carry_slip_mm"),
                max_transport_slip_mm=entry.get("TRANSPORT",{}).get("max_carry_slip_mm"),
                place_table_peak_n=entry.get("PLACE",{}).get("table_reaction_peak_n"),
                place_relative_excursion_mm=entry.get("PLACE",{}).get("relative_max_excursion_mm"),
                max_place_slip_from_prelift_mm=entry.get("PLACE",{}).get("max_carry_slip_mm"),
                placement_verification=(record["trials"][0].get("placement") if record["trials"] else None),
                peak_thumb_timestamp_s=thumb_peak.get("time_s"), peak_thumb_phase=thumb_peak.get("phase"),
                cumulative_thumb_open_correction_rad=float(correction[-1]["cumulative_open_correction_rad"]) if correction else 0.)
            pair[strategy] = result
            manifests[strategy] = load(folder/"manifest.json")
            individual.append(result)
        b,c = pair["tactile"],pair["relief"]
        before, after = manifests["tactile"],manifests["relief"]
        assert all(before[key]==after[key] for key in ("condition","experiment","model","scene_sha256"))
        clocks=[]
        for row in (b,c):
            event = next((x for x in rows(Path(row["path"])/"events.csv") if x["phase"]=="PLACE"),None)
            if event:
                with np.load(Path(row["path"])/"physics.npz",allow_pickle=False) as physics:
                    clocks.append(physics["qpos"][physics["times"]<=float(event["time_s"])+1e-9])
        if len(clocks)==2:
            np.testing.assert_array_equal(*clocks)
        compared = dict(condition=condition, baseline_run_id=b["run_id"], relief_run_id=c["run_id"],
                         exact_physics_through_place_entry=len(clocks)==2, successful_pair=b["passed"] and c["passed"])
        for key in ("thumb_place_peak_n","thumb_place_high_duration_s","thumb_place_impulse_ns","full_peak_n",
                    "max_hold_slip_mm","max_transport_slip_mm","place_table_peak_n",
                    "place_relative_excursion_mm","max_place_slip_from_prelift_mm"):
            compared[f"c_minus_b_{key}"] = c[key]-b[key] if c[key] is not None and b[key] is not None else None
        compared["met_local_objective"] = bool(compared["successful_pair"] and
            compared["c_minus_b_thumb_place_peak_n"]<0. and
            max(compared["c_minus_b_max_hold_slip_mm"], compared["c_minus_b_max_transport_slip_mm"],
                compared["c_minus_b_place_relative_excursion_mm"],compared["c_minus_b_max_place_slip_from_prelift_mm"])
            <=config["peak_limit"]["success_margin_slip_mm"])
        comparisons.append(compared)
    output.mkdir(parents=True,exist_ok=True)
    save_csv(output/"trials.csv",individual)
    save_csv(output/"paired_deltas.csv",comparisons)
    save_json(output/"results.json",dict(trials=individual, comparisons=comparisons,
                                         config=config["peak_limit"], model="original rigid scan"))


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output",type=Path,required=True)
    parser.add_argument("--config",type=Path,default=CONFIG)
    sub=parser.add_subparsers(dest="mode",required=True)
    run=sub.add_parser("run")
    run.add_argument("--condition",required=True)
    run.add_argument("--strategy",choices=STRATEGIES,required=True)
    aggregate=sub.add_parser("collect")
    aggregate.add_argument("--runs",type=Path,required=True)
    args=parser.parse_args()
    config=load(args.config)
    if args.mode=="run":
        return 0 if run_trial(args.output,args.condition,args.strategy,config["peak_limit"]) else 1
    collect(args.output,args.runs,config)
    return 0


if __name__=="__main__":
    raise SystemExit(main())
