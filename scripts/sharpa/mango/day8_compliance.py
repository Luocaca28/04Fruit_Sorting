"""Day 8 soft-contact benches and paired grasps with an elastic-displacement proxy."""

import argparse
import os
from pathlib import Path
import traceback
import xml.etree.ElementTree as ET
from uuid import uuid4

import matplotlib.pyplot as plt
import mujoco
import numpy as np

from day7_analysis import COLORS, DIGITS, LABELS, digest, load, rows, save_csv, save_json, signal, values
from day7_grasp import (PROTOCOL, AblationEpisode, experiment_config, manifest, STRATEGIES)
from day8_risk import CONFIG, ROOT, high_events, xyz
from grasp_roll_v2 import home_data, ease
from single_scan_scene import load_specimen

IMPEDANCE = .95
SOFT_N = 2.40
STOP_N = 3.00
MODEL_LABEL = "rigid_scan_contact_compliance_plus_Kelvin_Voigt_proxy"
SURFACE_ID = "mango_scan_004"
# This smoke model demonstrates that the installed version can instantiate volumetric flex.
FLEX_SMOKE = """<mujoco><option timestep=".001"/><worldbody>
<flexcomp name="api_check" type="grid" count="2 2 2" spacing=".02 .02 .02" dim="3" mass=".02" radius=".001">
  <edge damping=".05"/><elasticity young="10000" poisson=".3"/>
</flexcomp></worldbody></mujoco>"""


def elastic_deflection(force_n, stiffness_n_m):
    return np.maximum(force_n, 0.)/stiffness_n_m


def elastic_history(force_n, dt, stiffness_n_m, damping_ns_m):
    """Integrate a detached unilateral Kelvin-Voigt load-to-displacement proxy."""
    force_n = np.asarray(force_n)
    result = np.zeros_like(force_n, dtype=float)
    retain = np.exp(-dt * stiffness_n_m / damping_ns_m)
    for i in range(1, len(result)):
        result[i] = retain*result[i-1]+(1-retain)*elastic_deflection(force_n[i], stiffness_n_m)
    return result


def vec(values):
    return " ".join(f"{value:.15g}" for value in values)


def constants(k, fixture_mass, fruit_mass, ratio):
    effective_mass = (1/fixture_mass+1/fruit_mass)**-1
    ref_k = k*(1-IMPEDANCE)/effective_mass
    ref_b = 2*ratio*np.sqrt(ref_k)
    return dict(target_stiffness_n_m=k, fixture_reference_effective_mass_kg=effective_mass,
                solref=[-ref_k, -ref_b], solimp=[IMPEDANCE, IMPEDANCE, .001, .5, 2.],
                proxy_damping_ns_m=2*ratio*np.sqrt(k*effective_mass),
                damping_ratio_assumed=ratio)


def flex_check(output):
    (output/"flex_smoke.xml").write_text(FLEX_SMOKE)
    m = mujoco.MjModel.from_xml_string(FLEX_SMOKE)
    d = mujoco.MjData(m)
    for _ in range(100):
        mujoco.mj_step(m,d)
    finite = bool(np.isfinite(d.qpos).all() and not d.warning.number.any())
    return dict(mujoco=mujoco.__version__, flex_count=m.nflex, vertices=m.nflexvert,
                dof=m.nv, finite_after_100_steps=finite,
                description="Capability smoke only, assumed demo parameters, no inference for mango.")


def bench_scene(folder, dt, parameters, config, mesh_dir, scan):
    xyz_vertices = np.array([tuple(map(float,line.split()[1:4]))
                            for line in (mesh_dir/scan["collision_files"][0]).read_text().splitlines()
                            if line.startswith("v ")])
    apex = xyz_vertices[np.argmax(xyz_vertices[:, 2])]
    mass = scan["estimated_mass_kg"]
    inertial = np.array(scan["estimated_inertia_kg_m2"])
    full = inertial[[0, 1, 2, 0, 0, 1], [0, 1, 2, 1, 2, 2]]
    support_ref = mass*9.81/config["fruit_support_stiffness_n_m"]
    top_plane = .72
    z = top_plane-scan["mesh_bounds_m"][0][2]
    root = ET.Element("mujoco", model=f"Day8 scan004 normal compression {folder.name}")
    ET.SubElement(root,"option",timestep=str(dt), integrator="implicitfast", gravity="0 0 -9.81")
    asset = ET.SubElement(root,"asset")
    ET.SubElement(asset,"mesh",name="collision",file=os.path.relpath(mesh_dir/scan["collision_files"][0],folder))
    ET.SubElement(asset,"mesh",name="visual",file=os.path.relpath(mesh_dir/"visual.obj",folder))
    ET.SubElement(asset,"texture",name="skin",type="2d",file=os.path.relpath(mesh_dir/"base_color.png",folder))
    ET.SubElement(asset,"material",name="skin",texture="skin")
    world = ET.SubElement(root,"worldbody")
    ET.SubElement(world,"geom",name="fixture_visual",type="box",size=".14 .14 .01",
                  pos=f"0 0 {top_plane-.011}",rgba=".33 .20 .12 1", contype="0",conaffinity="0")
    fruit = ET.SubElement(world,"body",name="fruit",pos=f"0 0 {z}")
    ET.SubElement(fruit,"joint",name="fruit_fixture_z",type="slide",axis="0 0 1",
                  damping=str(config["fruit_support_damping_ns_m"]),
                  stiffness=str(config["fruit_support_stiffness_n_m"]),springref=str(support_ref))
    ET.SubElement(fruit,"inertial",mass=str(mass),pos=vec(scan["estimated_center_of_mass_m"]),fullinertia=vec(full))
    ET.SubElement(fruit,"geom",name="fruit_collision",type="mesh",mesh="collision",rgba="0 0 0 0")
    ET.SubElement(fruit,"geom",name="fruit_visual",type="mesh",mesh="visual",material="skin",contype="0",conaffinity="0")
    radius = .009
    indent_location = [apex[0],apex[1],z+apex[2]+radius+.0002]
    press = ET.SubElement(world,"body",name="indenter",pos=vec(indent_location),gravcomp="1")
    ET.SubElement(press,"joint",name="press_z",type="slide",axis="0 0 -1",damping=".25",
                  range=vec(config["plate_position_limits_m"]))
    ET.SubElement(press,"geom",name="press_ball",type="sphere",size=str(radius),
                  mass=str(config["press_plate_mass_kg"]),rgba=".24 .42 .63 1")
    pair = ET.SubElement(root,"contact")
    ET.SubElement(pair,"pair",geom1="fruit_collision",geom2="press_ball",condim="1",
                  solref=vec(parameters["solref"]), solimp=vec(parameters["solimp"]))
    ET.indent(root)
    (folder/"scene.xml").write_text(ET.tostring(root,encoding="unicode"))
    return mujoco.MjModel.from_xml_path(str(folder/"scene.xml")), indent_location


def press_contact(model, data):
    forces, distances = [], []
    wrench = np.empty(6)
    for index, contact in enumerate(data.contact):
        mujoco.mj_contactForce(model,data,index,wrench)
        forces.append(float(wrench[0]))
        distances.append(float(contact.dist))
    return sum(forces), min(distances,default=0.), len(forces)


def run_press(folder, config, tier, dt, mesh_dir, scan):
    folder.mkdir(parents=True, exist_ok=False)
    p = constants(tier["target_stiffness_n_m"],config["press_plate_mass_kg"],
                  scan["estimated_mass_kg"],config["damping_ratio"])
    model, location = bench_scene(folder,dt,p,config,mesh_dir,scan)
    data = mujoco.MjData(model)
    spring_k = p["target_stiffness_n_m"]
    support_k = config["fruit_support_stiffness_n_m"]
    sequence = [("SETTLE",0.,config["bench_initial_settle_s"])]
    loads = config["bench_load_steps_n"]
    sequence.extend((f"LOAD_{i+1}",load,config["bench_step_s"]) for i,load in enumerate(loads))
    sequence.extend((f"UNLOAD_{i+1}",load,config["bench_step_s"]) for i,load in enumerate(reversed(loads[:-1])))
    sequence.append(("RECOVERY",0.,config["bench_recovery_s"]))
    telemetry = []
    previous = 0.
    work = 0.
    start_z = data.qpos[0]
    previous_press = data.qpos[1]
    for phase,target,duration in sequence:
        for index in range(round(duration/dt)):
            ramp = ease((index+1)*dt/.14)
            applied = previous+ramp*(target-previous)
            if phase=="RECOVERY":
                # Retract smoothly to the unloaded starting location after the prescribed load decays.
                recover = ease(((index+1)*dt-.20)/.18)
                applied += recover * (-180.*data.qpos[1]-4.7*data.qvel[1])
            data.qfrc_applied[1] = applied
            mujoco.mj_step(model,data)
            mujoco.mj_forward(model,data)
            normal, distance, n = press_contact(model,data)
            work += applied*(data.qpos[1]-previous_press)
            previous_press = data.qpos[1]
            telemetry.append(dict(time_s=float(data.time),phase=phase,target_plate_load_n=target,
                applied_axial_load_n=applied, measured_normal_n=normal,
                solver_signed_distance_mm=distance*1000, contact_count=n,
                fruit_z_shift_mm=float((data.qpos[0]-start_z)*1000),
                probe_travel_mm=float(data.qpos[1]*1000), max_qvel_m_s=float(np.abs(data.qvel).max()),
                kinetic_energy_j=float(.5*np.dot(model.body_mass[1:], data.qvel**2)),
                spring_support_energy_j=float(.5*support_k*data.qpos[0]**2),
                actuator_work_j=float(work),
                quasistatic_elastic_proxy_mm=float(1000*elastic_deflection(normal,spring_k))))
            if normal > STOP_N or not np.isfinite(data.qpos).all() or data.warning.number.any():
                save_csv(folder/"telemetry.csv",telemetry)
                raise RuntimeError(f"Compression guard triggered for {folder.name} at {data.time:g} s")
        previous = target
    force = signal(telemetry,"measured_normal_n")
    relaxation = 1000*elastic_history(force,dt,spring_k,p["proxy_damping_ns_m"])
    for record,proxy in zip(telemetry,relaxation):
        record["kelvin_voigt_elastic_proxy_mm"] = proxy
        record["proxy_spring_energy_j"] = .5*spring_k*(proxy/1000)**2
    save_csv(folder/"telemetry.csv",telemetry)
    window = round(.18/dt)
    phases = {name:[r for r in telemetry if r["phase"]==name][-window:] for name, *_ in sequence}
    plateaus = []
    for name, samples in phases.items():
        plateaus.append(dict(phase=name, target_n=samples[-1]["target_plate_load_n"],
            normal_n=float(signal(samples,"measured_normal_n").mean()),
            proxy_mm=float(signal(samples,"kelvin_voigt_elastic_proxy_mm").mean()),
            gap_mm=float(signal(samples,"solver_signed_distance_mm").mean()),
            fixture_z_peak_mm=float(np.abs(signal(samples,"fruit_z_shift_mm")).max()),
            measured_kinetic_energy_peak_j=float(signal(samples,"kinetic_energy_j").max())))
    loads_measured = [s for s in plateaus if s["phase"].startswith("LOAD")]
    calibration_slope, _ = np.polyfit(
        [-s["gap_mm"]*.001 for s in loads_measured], [s["normal_n"] for s in loads_measured], 1)
    recover = plateaus[-1]
    max_overlap = max(0., -float(signal(telemetry,"solver_signed_distance_mm").min()))
    max_kinetic = float(signal(telemetry,"kinetic_energy_j").max())
    contacts = signal(telemetry,"contact_count")
    checks = dict(
        finite_and_no_warnings=bool(np.isfinite(force).all() and not data.warning.number.any()),
        settled_without_load=plateaus[0]["normal_n"] < .01 and plateaus[0]["fixture_z_peak_mm"] < .03,
        load_plateaus_tracked=all(abs(entry["target_n"]-entry["normal_n"]) < .035 for entry in plateaus[:-1]),
        plateau_proxy_monotonic=bool(np.all(np.diff([s["proxy_mm"] for s in loads_measured])>0)),
        recovered=bool(recover["normal_n"] < .01 and recover["proxy_mm"] < .02 and np.abs(data.qvel).max()<.001),
        max_normal_below_soft=bool(force.max()<SOFT_N),
        single_contact=bool(contacts.max()==1),
        finite_overlap_and_energy=bool(0<max_overlap<3. and max_kinetic < .01 and
                                       recover["measured_kinetic_energy_peak_j"]<1e-5))
    result = dict(tier=tier, model=MODEL_LABEL, stiffness_not_material_calibration=True, dt_s=dt,
                  interface=p, mass_kg=float(model.body("fruit").mass[0]),
                  principal_inertia_kg_m2=model.body("fruit").inertia.tolist(),
                  fixture_support_stiffness_n_m=support_k, indenter_center_initial_m=location,
                  max_normal_n=float(force.max()), max_solver_overlap_mm=max_overlap,
                  max_kinetic_energy_j=max_kinetic, final_actuator_work_j=work,
                  max_elastic_proxy_mm=float(relaxation.max()), recovery_elastic_proxy_mm=float(relaxation[-1]),
                  fitted_bench_normal_vs_overlap_stiffness_n_m=float(calibration_slope),
                  plateau_data=plateaus, checks=checks, passed=all(checks.values()),
                  scene_sha256=digest(folder/"scene.xml"))
    save_json(folder/"summary.json",result)
    print(folder.name, result["passed"], "bench slope", round(calibration_slope,1), "overlap", round(max_overlap,3), flush=True)
    return result


def bench_batch(output, config):
    output.mkdir(parents=True,exist_ok=False)
    capability = flex_check(output)
    mesh, scan = load_specimen(SURFACE_ID)
    nominal, refined = [], []
    dt = config["bench_timestep_s"]
    for tier in config["tiers"]:
        nominal.append(run_press(output/tier["id"],config,tier,dt,mesh,scan))
        refined.append(run_press(output/(tier["id"]+"_half_dt"),config,tier,dt/2,mesh,scan))
    convergence = [dict(tier=a["tier"]["id"],
        peak_proxy_change_mm=b["max_elastic_proxy_mm"]-a["max_elastic_proxy_mm"],
        peak_overlap_change_mm=b["max_solver_overlap_mm"]-a["max_solver_overlap_mm"],
        stiffness_change_percent=100*(b["fitted_bench_normal_vs_overlap_stiffness_n_m"]/
                                        a["fitted_bench_normal_vs_overlap_stiffness_n_m"]-1)) for a,b in zip(nominal,refined)]
    passes = all(r["passed"] for r in nominal+refined) and all(
        abs(s["peak_proxy_change_mm"])<.03 and abs(s["peak_overlap_change_mm"])<.05 and
        abs(s["stiffness_change_percent"])<5. for s in convergence)
    ordered = bool(np.all(np.diff([r["max_elastic_proxy_mm"] for r in nominal])<0) and
                   np.all(np.diff([r["fitted_bench_normal_vs_overlap_stiffness_n_m"] for r in nominal])>0))
    save_json(output/"bench_results.json",dict(flex_capability=capability, configuration=config,
        checks_passed=passes, tier_order_passed=ordered, base_dt=nominal, half_dt=refined, convergence=convergence))
    fig, axes = plt.subplots(2,2,figsize=(10.8,7.0),layout="constrained")
    colors = ("#284b76","#0c7b79","#bc6840")
    for record,color in zip(nominal,colors):
        data = rows(output/record["tier"]["id"]/"telemetry.csv")
        time=signal(data,"time_s")
        axes[0,0].plot(time,signal(data,"measured_normal_n"),c=color,label=record["tier"]["id"])
        axes[0,1].plot(time,signal(data,"kelvin_voigt_elastic_proxy_mm"),c=color)
        axes[1,0].plot(time,-signal(data,"solver_signed_distance_mm"),c=color)
        axes[1,1].plot(time,1000*signal(data,"kinetic_energy_j"),c=color)
    axes[0,0].legend(fontsize=8)
    for ax,label in zip(axes.ravel(),("Normal force (N)","Elastic proxy (mm)",
                                   "Solver overlap (mm)","Moving parts kinetic energy (mJ)")):
        ax.set(xlabel="Simulation time (s)",ylabel=label)
        ax.grid(alpha=.18)
    fig.savefig(output/"compression_recovery.png",dpi=180)
    plt.close(fig)
    return passes and ordered


class CompliantInterfaceEpisode(AblationEpisode):
    """Replace only the selected scan's fingertip contact law in the run-local MJCF."""

    def __init__(self, output, config, protocol, condition, strategy, parameters):
        super().__init__(output,config,protocol,condition,strategy)
        fruit = next(iter(self.colliders.values()))
        name = self.model.geom(fruit).name
        tree = ET.parse(self.scene)
        contacts = tree.find("contact")
        for pad in self.pads:
            pad_name = self.model.geom(pad).name
            if self.model.geom_priority[fruit] <= self.model.geom_priority[pad]:
                raise ValueError("Day 7 fruit must supply the baseline contact parameters")
            if self.model.geom_margin[pad] or self.model.geom_margin[fruit] or self.model.geom_gap[pad] or self.model.geom_gap[fruit]:
                raise ValueError("Baseline contact margins or gaps differ from the interface assumptions")
            slide, torsion, roll = self.model.geom_friction[fruit]
            ET.SubElement(contacts,"pair",geom1=name,geom2=pad_name,
                          condim=str(int(self.model.geom_condim[fruit])),
                          friction=vec([slide,slide,torsion,roll,roll]),
                          solref=vec(parameters["solref"]), solimp=vec(parameters["solimp"]),
                          solreffriction=vec(self.model.geom_solref[fruit]))
        ET.indent(tree)
        tree.write(self.scene,encoding="utf-8",xml_declaration=True)
        self.model = mujoco.MjModel.from_xml_path(str(self.scene))
        self.data = home_data(self.model)


def grasp_run(output, config, strategy, bench_path):
    bench = load(bench_path)
    if not (bench["checks_passed"] and bench["tier_order_passed"]):
        raise RuntimeError("Compression bench did not pass")
    protocol = load(PROTOCOL)
    condition = next(c for c in protocol["conditions"] if c["id"]==config["grasp_condition"])
    tier = next(r for r in bench["base_dt"] if r["tier"]["id"]==config["grasp_tier"])
    np.random.seed(condition["seed"])
    import cv2
    cv2.setRNGSeed(condition["seed"])
    run = output/f"{condition['id']}_{strategy}_{uuid4().hex[:12]}"
    run.mkdir(parents=True,exist_ok=False)
    scene_config = experiment_config(protocol,condition)
    save_json(run/"experiment_config.json",scene_config)
    episode = CompliantInterfaceEpisode(run.resolve(),scene_config,protocol,condition,strategy,tier["interface"])
    record = manifest(episode,PROTOCOL)
    record.update(model_scope=MODEL_LABEL, bench_sha256=digest(bench_path), tier=tier["tier"],
                  interface=tier["interface"], day8_runner_sha256=digest(Path(__file__)))
    save_json(run/"manifest.json",record)
    error = ""
    try:
        episode.run()
    except Exception as exc:
        error = str(exc) or exc.__class__.__name__
        episode.transition("SAFE_STOP",error)
        (run/"exception.txt").write_text(traceback.format_exc())
    passed = episode.finish(error,False)
    print(f"Day 8 compliant interface {strategy} {passed} {run}",flush=True)
    return passed


def grasp_metrics(output, path):
    out = output
    out.mkdir(parents=True,exist_ok=True)
    results = []
    for folder in sorted(path.glob("*/manifest.json")):
        run = folder.parent
        manifest_data, summary = load(folder), load(run/"summary.json")
        track = next(run.glob("track_*/"), None)
        trace = rows(track/"trajectory.csv") if track else []
        t = signal(trace,"time_s")
        normal = values(trace,[f"ball_normal_{d}_n" for d in DIGITS]).reshape(-1,len(DIGITS))
        relative = values(trace,xyz("ball_rel_wrist_m")).reshape(-1,3)
        dt = summary["dt_s"]
        p = manifest_data["interface"]
        proxy = 1000*elastic_history(normal,dt,p["target_stiffness_n_m"],p["proxy_damping_ns_m"])
        phases = np.array([row["phase"] for row in trace])
        collisions = load(run/"collision_events.json")
        events = rows(run/"events.csv")
        stage = summary["trials"][0] if summary["trials"] else {}
        result = dict(run_id=run.name,path=str(run),strategy=manifest_data["strategy"],passed=summary["passed"],
            error=summary["error"],failure_phase=stage.get("failure_phase"),tier=manifest_data["tier"],
            model_scope=manifest_data["model_scope"], stages=dict(hold=stage.get("hold",{}),
                  transport=stage.get("transport_passed"), placement=stage.get("placement")),
            continuous_physics_clock=summary["complete_physics_clock"], sample_count=summary["samples"],
            wrist_relative_hold_max_mm=stage.get("hold",{}).get("max_slip_mm"),
            wrist_relative_transport_max_mm=stage.get("transport_max_slip_mm"),
            above_1_4n_duration_s={d:sum(e["duration_s"] for e in high_events(t,normal[:,i],relative,1.4,dt))
                                   for i,d in enumerate(DIGITS)},
            max_elastic_proxy_mm={d:float(proxy[:,i].max()) if len(proxy) else None for i,d in enumerate(DIGITS)},
            final_elastic_proxy_mm={d:float(proxy[-1,i]) if len(proxy) else None for i,d in enumerate(DIGITS)},
            recovered_in_unloaded_samples=bool(len(proxy) and (normal[-1] < .02).all() and np.max(proxy[-1])<.02),
            raw_normal_peak_n={d:float(normal[:,i].max()) if len(normal) else None for i,d in enumerate(DIGITS)},
            high_force_duration_s={d:sum(e["duration_s"] for e in high_events(t,normal[:,i],relative,1.8,dt))
                                   for i,d in enumerate(DIGITS)},
            soft_force_duration_s={d:sum(e["duration_s"] for e in high_events(t,normal[:,i],relative,SOFT_N,dt))
                                   for i,d in enumerate(DIGITS)},
            safe_stop_count=sum(e["state"]=="SAFE_STOP" for e in events), collisions=collisions)
        # Geometric overlap is logged as a separate solver diagnostic.
        contact_records = rows(track/"contact_pairs.csv") if track else []
        local_gap = [float(r["signed_gap_m"]) for r in contact_records
                     if "fruit_01_collision" in (r["geom_a"],r["geom_b"]) and
                     any("fingertip_collision" in r[field] for field in ("geom_a","geom_b"))]
        result["max_solver_overlap_mm"] = max(0., -1000*min(local_gap,default=0.))
        results.append(result)
        np.savez_compressed(out/f"{run.name}.npz",time_s=t,phase=phases,normal_n=normal,elastic_proxy_mm=proxy)
    if len(results)!=2 or {r["strategy"] for r in results}!=set(STRATEGIES):
        raise ValueError("Expected one A and one B")
    manifests=[load(Path(r["path"])/"manifest.json") for r in results]
    identical = all(manifests[0][key]==manifests[1][key] for key in
        ("condition","experiment","model","tier","interface","scene_sha256","bench_sha256"))
    assert identical
    records = [np.load(Path(r["path"])/"physics.npz",allow_pickle=False) for r in results]
    try:
        timestamps = [next((float(e["time_s"]) for e in rows(Path(r["path"])/"events.csv")
                            if e["phase"]=="PROBE"),None) for r in results]
        preprobe_exact = False
        if all(t is not None for t in timestamps):
            assert np.isclose(*timestamps,rtol=0.,atol=1e-9)
            q = [d["qpos"][d["times"]<=timestamps[0]+1e-9] for d in records]
            np.testing.assert_array_equal(*q)
            preprobe_exact = True
    finally:
        for record in records:
            record.close()
    save_json(out/"grasp_results.json",dict(trials=results, matched_model=True, exact_preprobe_motion=preprobe_exact,
                                          population="Separate Day 8 soft-interface pair"))
    fig, ax = plt.subplots(2,2,figsize=(11,6.8),layout="constrained")
    for result in results:
        with np.load(out/f"{result['run_id']}.npz",allow_pickle=False) as d:
            t = d["time_s"]
            strategy = result["strategy"]
            if not len(t):
                continue
            ax[0,0].plot(t,d["normal_n"].max(axis=1),color=COLORS[strategy],label=LABELS[strategy])
            ax[0,1].plot(t,d["elastic_proxy_mm"].max(axis=1),color=COLORS[strategy])
            track = next(Path(result["path"]).glob("track_*/trajectory.csv"))
            trace = rows(track)
            mask = np.isin(d["phase"],["LIFT","HOLD","TRANSPORT","PLACE"])
            start = np.flatnonzero(d["phase"]=="LIFT")
            if len(start):
                relative = values(trace,xyz("ball_rel_wrist_m"))
                slip = 1000*np.linalg.norm(relative-relative[max(0,start[0]-1)],axis=1)
                ax[1,0].plot(t[mask],slip[mask],color=COLORS[strategy])
            ax[1,1].plot(t,signal(trace,"ball_table_normal_n"),color=COLORS[strategy])
    ax[0,0].axhline(SOFT_N,color="#777777",ls="--",lw=.65)
    ax[0,0].legend(fontsize=8)
    for axis,label in zip(ax.ravel(),("Largest fingertip normal (N)","Largest Kelvin-Voigt proxy (mm)",
                                    "Relative slip since lift reference (mm)","Table reaction (N)")):
        axis.set(xlabel="Simulation time (s)",ylabel=label)
        axis.grid(alpha=.2)
    fig.savefig(out/"matched_grasp.png",dpi=175)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output",type=Path,required=True)
    parser.add_argument("--config",type=Path,default=CONFIG)
    modes = parser.add_subparsers(dest="mode",required=True)
    modes.add_parser("bench")
    grasp = modes.add_parser("grasp")
    grasp.add_argument("--strategy",choices=STRATEGIES,required=True)
    grasp.add_argument("--bench",type=Path,required=True)
    collect = modes.add_parser("collect")
    collect.add_argument("--runs",type=Path,required=True)
    args = parser.parse_args()
    config = load(args.config)["compliance"]
    if args.mode=="bench":
        return 0 if bench_batch(args.output,config) else 1
    if args.mode=="grasp":
        return 0 if grasp_run(args.output,config,args.strategy,args.bench) else 1
    grasp_metrics(args.output,args.runs)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
