"""Independent scene-level scoring of Day 9 perception, placement and safety."""

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import mujoco
import numpy as np
from scipy.optimize import linear_sum_assignment

from day7_analysis import DIGITS, digest, load, rows, save_csv, save_json, signal, spans
from day9_system import ROOT, SUITE
from single_scan_scene import bin_centers, load_specimen, world_vertices

ACTIVE = .02
PHASES = ("approach","grasp","lift","hold","transport","release","verify","return_to_standby")
FAULT_EXPECTATIONS = {
    "depth_lost": ("SCENE_SCAN","RGBD_COVERAGE"),
    "unreachable_ik": ("PLAN","PLAN_FAILURE"),
    "probe_timeout": ("PROBE",None),
    "hold_slip": ("HOLD","CARRY_SLIP"),
    "force_trip": ("LIFT","FINGER_FORCE"),
    "bad_bin_verification": ("VERIFY",None),
    "stale_duplicate": (None,"STALE_DUPLICATE"),
}


def match_observations(positions,detections,gate_m=.035):
    if not detections:
        return {}
    distances = np.linalg.norm(np.asarray(positions)[:,None]-
                  np.asarray([item["center_world_m"] for item in detections])[None,:],axis=-1)
    # Match unique instances with a stable penalty so an out-of-gate assignment
    # cannot displace a valid association.
    invalid = 1000.
    cost = np.where(distances<gate_m,distances,invalid)
    left,right = linear_sum_assignment(cost)
    return {i:(detections[j],float(distances[i,j])) for i,j in zip(left,right) if cost[i,j]<invalid}


def sample_at(time,timestamp):
    return int(np.argmin(np.abs(time-timestamp)))


def verify_clock(path, manifest, summary, sensors):
    with np.load(path/"physics.npz",allow_pickle=False) as log:
        t = log["times"]
        qpos = log["qpos"]
    times = signal(sensors,"time_s")
    np.testing.assert_array_equal(t,times)
    np.testing.assert_array_equal(qpos[0],manifest["model"]["qpos0"])
    np.testing.assert_allclose(t,np.arange(len(t))*.002,rtol=0.,atol=2e-8)
    assert len(t)==summary["samples"] and qpos.shape==(len(t),summary["model_nq"])
    assert np.isfinite(qpos).all() and digest(path/"scene.xml")==manifest["scene_sha256"]
    assert summary["actuator_count"]==29 and summary["tactile_sensor_count"]==5
    assert summary["dt_s"]==.002 and summary["soft_force_n"]==2.4 and summary["abort_force_n"]==3.0
    assert abs(t[-1]-summary["duration_s"])<1e-9
    for d in DIGITS:
        touch = signal(sensors,f"touch_{d}_n")
        normal = signal(sensors,f"normal_{d}_n")
        assert np.isfinite(touch).all() and np.isfinite(normal).all()
        assert np.all(touch>=-1e-9) and np.all(normal>=-1e-9)
    return t,qpos



def audit_vision_records(path, scans, selections, clock):
    for scan in scans:
        scan_dir=path/scan["folder"]
        assert load(scan_dir/"decisions.json")==scan
        assert (scan_dir/"rgb.png").is_file() and (scan_dir/"annotated.png").is_file()
        calibration=load(scan_dir/"calibration.json")
        raw=np.load(scan_dir/"depth_m.npy",allow_pickle=False)
        assert raw.shape==(calibration["height"],calibration["width"])
        assert abs(clock[sample_at(clock,scan["time_s"])]-scan["time_s"])<1e-9
        affected=scan["occlusion_px"]
        if affected:
            assert (scan_dir/"detector_rgb.png").is_file()
            input_depth=np.load(scan_dir/"detector_depth_m.npy",allow_pickle=False)
            usable=np.ones(raw.shape,dtype=bool)
            for x0,y0,x1,y1 in affected:
                usable[y0:y1,x0:x1]=False
            assert np.all(input_depth[~usable]==0)
            np.testing.assert_array_equal(input_depth[usable],raw[usable])
        else:
            input_depth=raw
        assert np.isclose(np.mean(np.isfinite(input_depth)&(input_depth>0.)),scan["valid_depth_fraction"])

    for selection in selections:
        track=int(selection["track_id"])
        at=float(selection["time_s"])
        source=next(scan for scan in reversed(scans) if scan["time_s"]<=at+1e-9)
        matching=[d for d in source["detections"] if d["track_id"]==track]
        assert len(matching)==1 and matching[0]["decision"]["motion_authorized"]
        target=path/f"track_{track:02d}"/"grasp_target.json"
        if target.exists():
            planned=load(target)
            detection=matching[0]
            assert planned["center_world_m"]==detection["center_world_m"]
            assert planned["route"]==detection["decision"]
            assert planned["axes_m"]==[.5*detection[key] for key in ("long_axis_m","short_axis_m","thickness_m")]
    return dict(rgbd_artifacts_verified=True,all_selected_tracks_authorized_by_latest_observation=True)


def bins_at_end(model, snapshot, config, body, idx, qpos, sensors, dt, settle_tick):
    window = round(.45/dt)
    history = qpos[-window:,idx:idx+3]
    drift = float(1000*np.linalg.norm(history-history[0],axis=1).max())
    force = signal(sensors,f"body_{body}_table_normal_n")
    weight = float(np.median(force[max(0,settle_tick-round(.25/dt)+1):settle_tick+1]))
    ratio = force[-window:]/weight if weight>.3 else np.zeros(min(window,len(force)))
    support_passed = bool(len(ratio)==window and ratio.min()>.85 and .95<ratio.mean()<1.05 and drift<=.20)
    geom = model.body(body).name+"_visual"
    footprint = world_vertices(model,snapshot,geom)[:,:2]
    margin = {label:float(1000*np.min(np.array(config["bin_inner_xy_m"])/2-
                            np.max(np.abs(footprint-center),axis=0)))
              for label,center in bin_centers(config).items()}
    contained = next((k for k,val in margin.items() if val>=0.),None)
    return dict(actual_bin=contained if support_passed else None,footprint_bin=contained,
                window_support_passed=support_passed,rest_drift_mm=drift,footprint_margins_mm=margin,
                settled_weight_n=weight,final_support_ratio_mean=float(ratio.mean()))


def per_track(path, selected, episode_events, trial, measured, summary, safety, fault):
    track_id = int(selected["track_id"])
    trace = rows(path/f"track_{track_id:02d}/trajectory.csv")
    events = rows(path/f"track_{track_id:02d}/events.csv")
    enters = {r["state"]:float(r["time_s"]) for r in events if r["event"]=="enter"}
    stamp = float(selected["time_s"])
    history = [e for e in episode_events if float(e["time_s"])>=stamp]
    scan = next((float(e["time_s"]) for e in history if e["state"]=="SCENE_SCAN" and float(e["time_s"])>stamp),None)
    verify = next((float(e["time_s"]) for e in history if e["state"]=="VERIFY" and e["track_id"]==str(track_id)),None)
    home = next((float(e["time_s"]) for e in history if e["state"]=="RETURN_HOME" and e["track_id"]==str(track_id)),None)
    dt = summary["dt_s"]
    flags = dict(approach="PROBE" in enters,grasp="LIFT" in enters,lift="HOLD" in enters,
                 hold=bool(trial.get("hold",{}).get("passed")) and "TRANSPORT" in enters,
                 transport=bool(trial.get("transport_passed")),release=any(
                     r["state"]=="RETREAT" and r["event"]=="complete" for r in events),
                 verify=bool((trial.get("placement") or {}).get("passed")),
                 return_to_standby=home is not None and scan is not None)
    result = dict(track_id=track_id,body_id=int(selected["body_id"]) if selected.get("body_id") else None,
                  selection_s=stamp,verify_start_s=verify,return_home_start_s=home,rescan_after_s=scan,
                  processing_duration_s=(scan or summary["duration_s"])-stamp,
                  processing_duration_includes_rescan=scan is not None,
                  flags=flags,stage_entry_s=enters,error=trial.get("error",""),
                  failure_phase=safety["failure_phase"] if trial.get("error") else None,
                  planned_route=trial["decision"]["bin"],accepted_placement=flags["verify"],
                  actual_bin=measured.get("actual_bin") if measured else None,
                  hold_target_s=2.2, hold_recorded_s=sum(r["phase"]=="HOLD" for r in trace)*dt)
    if not trace:
        return result,[],[]
    groups = {phase:[r for r in trace if r["phase"]==phase] for phase in ("HOLD","TRANSPORT","PLACE","RELEASE")}
    result.update(hold_max_slip_mm=trial["hold"]["max_slip_mm"],hold_min_clearance_mm=trial["hold"]["min_clearance_mm"],
                  transport_max_slip_mm=trial["transport_max_slip_mm"],place_peak_table_n=trial["place_peak_table_n"],
                  peak_table_force_n=max(float(r["ball_table_normal_n"]) for r in trace),
                  peak_fruit_bin_reaction_n=max(float(r["fruit_bin_normal_n"]) for r in trace),
                  peak_hand_bin_reaction_n=max(float(r["hand_bin_normal_n"]) for r in trace),
                  peak_hand_self_n=max(float(r["hand_self_normal_n"]) for r in trace),
                  peak_fruit_nonpad_n=max(float(r["ball_nonpad_normal_n"]) for r in trace))
    per_digit = []
    for phase,data in [("FULL",trace),*groups.items()]:
        if not data:
            continue
        time = signal(data,"time_s")
        for digit in DIGITS:
            normal=signal(data,f"ball_normal_{digit}_n")
            over=spans(normal>summary["soft_force_n"],time,dt)
            beyond=spans(normal>summary["abort_force_n"],time,dt)
            per_digit.append(dict(track_id=track_id,body_id=result["body_id"],route=result["planned_route"],
                phase=phase,digit=digit,peak_n=float(normal.max()),p95_n=float(np.percentile(normal,95)),
                integral_ns=float(np.trapezoid(normal,time)),soft_count=len(over),soft_duration_s=sum(
                e["duration_s"] for e in over),stop_count=len(beyond),stop_duration_s=sum(e["duration_s"] for e in beyond)))
    place_thumb=next((r for r in per_digit if r["digit"]=="thumb" and r["phase"]=="PLACE"),{})
    result["place_thumb_peak_n"]=place_thumb.get("peak_n")
    place=groups["PLACE"]
    if place:
        t=signal(place,"time_s")
        forces=np.stack([signal(place,f"ball_normal_{d}_n") for d in DIGITS],axis=1)
        totals=forces.sum(axis=1)
        valid=totals>.20
        result["place_load_mean_share"]={d:float(np.mean(forces[valid,i]/totals[valid])) if valid.any() else None
                                        for i,d in enumerate(DIGITS)}
        result["place_table_impulse_ns"]=float(np.trapezoid(signal(place,"ball_table_normal_n"),t))
    return result,per_digit,trace



def audit_track_archive(trace, path, track, t, qpos, sensors, dt):
    if not trace:
        return False
    begin=sample_at(t,float(trace[0]["time_s"]))
    stop=begin+len(trace)
    np.testing.assert_array_equal(signal(trace,"time_s"),t[begin:stop])
    names=[key for key in trace[0] if key.startswith("qpos_")]
    assert len(names)==29
    historic=np.column_stack([signal(trace,key) for key in names])
    np.testing.assert_array_equal(historic,qpos[begin:stop,:29])
    measured=rows(path/f"track_{track:02d}/finger_forces.csv")
    np.testing.assert_array_equal(signal(measured,"time_s"),t[begin:stop])
    for d in DIGITS:
        for modality in ("touch","normal"):
            key=f"{modality}_{d}_n"
            np.testing.assert_array_equal(signal(measured[1:],key),signal(sensors[begin+1:stop],key))
    hold=[row for row in trace if row["phase"]=="HOLD"]
    if hold:
        assert len(hold)<=round(2.2/dt)
    return True


def fault_check(fault, result, evidence, events, scans):
    expected_phase,code=FAULT_EXPECTATIONS[fault]
    injection=evidence["injection"]
    stops=[r for r in events if r["state"]=="SAFE_STOP"]
    fenced = bool(stops and abs(float(stops[-1]["time_s"])-result["duration_s"])<1e-9 and events[-1]["state"]=="SAFE_STOP")
    checks=dict(injection_recorded=bool(injection and injection["fault"]==fault),unbroken_clock=True,
                no_abnormal_collision=result["abnormal_collisions"]==0)
    if fault=="stale_duplicate":
        duplicates=[r for scan in scans for r in scan["detections"] if r.get("diagnostic_stale_packet")]
        checks["stale_fenced_without_retry"]=bool(len(duplicates)==1 and not duplicates[0]["decision"]["motion_authorized"]
            and len(result["trials"])==2 and result["correct_bin_count"]==2 and not stops and
            duplicates[0]["track_id"] not in evidence["attempted_tracks"])
    else:
        checks["stopped_in_expected_phase"]=fenced and evidence["failure_phase"]==expected_phase
    if code:
        checks["expected_guard_observed"]=any(e["code"]==code for e in evidence["events"])
    if fault in ("unreachable_ik","depth_lost"):
        checks["no_approach"]=not any(t["stage_entry_s"].get("OPEN_APPROACH") for t in result["trials"])
    if fault=="probe_timeout":
        checks["no_lift"]="timed out" in evidence["error"] and not any(t["flags"]["grasp"] for t in result["trials"])
    if fault=="bad_bin_verification":
        checks["failed_verification_not_accepted"]=any(
            t["flags"]["release"] and not t["accepted_placement"] for t in result["trials"])
    return dict(fault=fault,trigger_phase=evidence["failure_phase"],checks=checks,passed=all(checks.values()),
                stop_count=len(stops),error=evidence["error"],injection=injection)


def evaluate(path):
    manifest,summary,safety,config = [load(path/name) for name in
        ("manifest.json","summary.json","safety_evidence.json","experiment_config.json")]
    scenario=manifest["scenario"]
    events=rows(path/"events.csv")
    scans=load(path/"vision_decisions.json")
    sensors=rows(path/"telemetry.csv")
    t,qpos=verify_clock(path,manifest,summary,sensors)
    model=mujoco.MjModel.from_xml_path(str(path/"scene.xml"))
    snapshot=mujoco.MjData(model)
    snapshot.qpos[:]=qpos[-1]
    mujoco.mj_kinematics(model,snapshot)
    dt=summary["dt_s"]
    settled_tick=sample_at(t,scans[0]["time_s"] if scans else config["initial_settle_s"])
    bodies=list(manifest["all_fruit"].values())
    positions=[qpos[settled_tick,b["position_qpos_index"]:b["position_qpos_index"]+3] for b in bodies]
    observed=scans[0]["detections"] if scans else []
    matched=match_observations(positions,observed)
    scoring,physical={},{}
    for i,(record,body) in enumerate(zip(config["initial_scene"],bodies,strict=True)):
        body_id,idx=body["body_id"],body["position_qpos_index"]
        initial_match,distance=matched.get(i,(None,None))
        route=record["expected_route"]
        workflow="review" if i+1 in scenario.get("expected_review_instances",[]) else route
        measured=bins_at_end(model,snapshot,config,body_id,idx,qpos,sensors,dt,settled_tick)
        physical[body_id]=measured
        vision=initial_match.get("decision",{}) if initial_match else {}
        appearance_expected=("synthetic_defect" if record["appearance"]=="synthetic_defect" else
                             "no_obvious_test_marker")
        dimension_errors={}
        if initial_match and initial_match["status"]=="ok" and vision.get("review_code")!="INCOMPLETE_RGBD_COVERAGE":
            _,meta=load_specimen(record["specimen"])
            dimension_errors={key:float(1000*(initial_match[key]-value))
                              for key,value in zip(("long_axis_m","short_axis_m","thickness_m"),meta["dimensions_m"])}
        review_move=float(1000*np.linalg.norm(qpos[settled_tick:,idx:idx+3]-qpos[settled_tick,idx:idx+3],axis=1).max())
        scoring[body_id]=dict(body_id=body_id,instance=i+1,specimen=record["specimen"],
            appearance_truth=appearance_expected,original_route=route,expected_safe_route=workflow,
            first_detection=initial_match is not None,first_track_id=initial_match.get("track_id") if initial_match else None,
            detection_offset_mm=1000*distance if distance is not None else None,
            perception_route=vision.get("bin"),perception_reason=vision.get("reason"),
            vision_decision_correct=vision.get("bin")==workflow,
            valid_grade_measurement=bool(dimension_errors),
            appearance_measured=initial_match.get("appearance") if initial_match else None,
            visible_appearance_correct=initial_match.get("appearance")==appearance_expected if dimension_errors else None,
            dimension_errors_mm=dimension_errors,maximum_drift_from_settled_mm=review_move,**measured)
    trials,force_stats,curves=[],[],{}
    selected=[r for r in events if r["state"]=="TARGET_SELECT"]
    vision_audit=audit_vision_records(path,scans,selected,t)
    metrics={x["track_id"]:x for x in summary["trials"]}
    for selection in selected:
        track=int(selection["track_id"])
        body=int(selection["body_id"]) if selection.get("body_id") else None
        trial,digits,trace=per_track(path,selection,events,metrics[track],physical.get(body),summary,safety,scenario.get("fault"))
        trial["detailed_trace_matches_episode"]=audit_track_archive(trace,path,track,t,qpos,sensors,dt)
        trials.append(trial)
        force_stats.extend(digits)
        curves[track]=trace
    selected_ids=[x["track_id"] for x in trials]
    selected_bodies=[x["body_id"] for x in trials if x["body_id"] is not None]
    duplicate_free=len(set(selected_ids))==len(selected_ids) and len(set(selected_bodies))==len(selected_bodies)
    trial_by_body={row["body_id"]:row for row in trials}
    for body,row in scoring.items():
        trial=trial_by_body.get(body)
        row["attempted_track_id"]=trial["track_id"] if trial else None
        row["actually_in_bin"]=bool(row["actual_bin"])
        row["correct_physical_bin"]=bool(row["actual_bin"] and row["actual_bin"]==row["original_route"] and
                                         row["original_route"]!="review")
        row["explicit_review_safe"]=bool(row["expected_safe_route"]=="review" and row["vision_decision_correct"]
                and row["first_track_id"] in safety["review_tracks"] and trial is None and
                row["maximum_drift_from_settled_mm"]<2.0)
        row["safe_task_complete"]=(row["explicit_review_safe"] or
            bool(row["expected_safe_route"]!="review" and row["correct_physical_bin"] and trial and
                 all(trial["flags"].values())))
        row["stages"] = trial["flags"] if trial else {phase:None for phase in PHASES}
    result=dict(run_id=manifest["run_id"],case=scenario["id"],strategy=manifest["strategy"],seed=scenario["seed"],
        scenario=scenario,path=str(path),target_count=len(scoring),initial_detected=sum(r["first_detection"] for r in scoring.values()),
        initial_observation_count=len(observed), unmatched_components=len(observed)-len(matched),
        vision_correct_count=sum(r["vision_decision_correct"] for r in scoring.values()),
        physical_target_count=sum(r["original_route"]!="review" for r in scoring.values()),
        safe_policy_bin_count=sum(r["expected_safe_route"]!="review" for r in scoring.values()),
        actual_bin_count=sum(r["actually_in_bin"] for r in scoring.values()),
        correct_bin_count=sum(r["correct_physical_bin"] for r in scoring.values()),
        accepted_correct_bin_count=sum(r["correct_physical_bin"] and r["safe_task_complete"] for r in scoring.values()),
        safe_task_count=sum(r["safe_task_complete"] for r in scoring.values()),
        explicit_safe_review=sum(r["explicit_review_safe"] for r in scoring.values()),attempts=len(trials),
        visible_appearance_correct=sum(r["visible_appearance_correct"] is True for r in scoring.values()),
        visible_appearance_scored=sum(r["visible_appearance_correct"] is not None for r in scoring.values()),
        scan_count=len(scans),safe_stop_count=sum(r["state"]=="SAFE_STOP" for r in events),
        abnormal_collisions=len(load(path/"collision_events.json")),duration_s=summary["duration_s"],
        duplicate_free=duplicate_free,continuous_clock=True,error=safety["error"],failure_phase=safety["failure_phase"],
        physics_sha256=digest(path/"physics.npz"), vision_audit=vision_audit, instances=list(scoring.values()), trials=trials)
    for label,num,den in (
        ("detection_rate","initial_detected","target_count"),("vision_decision_accuracy","vision_correct_count","target_count"),
        ("correct_physical_sort_rate","correct_bin_count","physical_target_count"),
        ("task_safe_completion_rate","safe_task_count","target_count")):
        result[label]=result[num]/result[den] if result[den] else None
    result["throughput_fruit_per_sim_min"]=60.*result["correct_bin_count"]/result["duration_s"]
    result["workflow_accepted"] = bool(result["safe_task_count"]==result["target_count"] and
                                    duplicate_free and not result["error"] and not result["abnormal_collisions"]
                                    and not result["unmatched_components"])
    if fault:=scenario.get("fault"):
        result["fault_validation"]=fault_check(fault,result,safety,events,scans)
    save_json(path/"day9_acceptance.json",result)
    return result,force_stats,curves


def compare_nominal(a,b):
    assert a["run_id"]!=b["run_id"] and a["seed"]==b["seed"]
    pa,pb = Path(a["path"]),Path(b["path"])
    eq={k:digest(pa/k)==digest(pb/k) for k in (
        "scene.xml","physics.npz","telemetry.csv","events.csv","vision_decisions.json","collision_events.json")}
    return dict(run_ids=[a["run_id"],b["run_id"]],same_seed=True,file_checks=eq,repeated_exactly=all(eq.values()))


def comparison(b,c):
    paths=[Path(x["path"]) for x in (b,c)]
    ma,mb=[load(path/"manifest.json") for path in paths]
    assert ma["scene_sha256"]==mb["scene_sha256"] and ma["model"]==mb["model"] and ma["scenario"]==mb["scenario"]
    assert ma["strategy"]!=mb["strategy"]
    before_place_equal=False
    stamps=[next((float(e["time_s"]) for e in rows(path/"events.csv") if e["phase"]=="PLACE"),None)
            for path in paths]
    if all(stamp is not None for stamp in stamps):
        with np.load(paths[0]/"physics.npz",allow_pickle=False) as q0, np.load(
                paths[1]/"physics.npz",allow_pickle=False) as q1:
            before_place_equal=stamps[0]==stamps[1] and np.array_equal(
                q0["qpos"][q0["times"]<=stamps[0]+1e-9],q1["qpos"][q1["times"]<=stamps[1]+1e-9])
    trials=[]
    for body in sorted({t["body_id"] for t in b["trials"]+c["trials"]}):
        x=next((t for t in b["trials"] if t["body_id"]==body),{})
        y=next((t for t in c["trials"] if t["body_id"]==body),{})
        metrics={name:dict(b=x.get(name),c=y.get(name),delta=(y[name]-x[name]) if
            x.get(name) is not None and y.get(name) is not None else None) for name in
            ("place_thumb_peak_n","place_peak_table_n","hold_max_slip_mm","transport_max_slip_mm","processing_duration_s")}
        trials.append(dict(body_id=body,b_route=x.get("planned_route"),c_route=y.get("planned_route"),
            b_final_bin=x.get("actual_bin"),c_final_bin=y.get("actual_bin"),b_place_load_share=x.get("place_load_mean_share"),
            c_place_load_share=y.get("place_load_mean_share"),metrics=metrics))

    return dict(b_run_id=b["run_id"],c_run_id=c["run_id"],identical_models_and_initial_states=True,
                physics_equal_through_first_place_entry=before_place_equal,
                duration_delta_s=c["duration_s"]-b["duration_s"],b_correct_bin_count=b["correct_bin_count"],
                c_correct_bin_count=c["correct_bin_count"],b_accepted=b["workflow_accepted"],
                c_accepted=c["workflow_accepted"],per_fruit=trials)


def plots(output,primary,curves):
    fig,axs=plt.subplots(2,1,figsize=(10.5,7),layout="constrained")
    x=np.arange(len(primary))
    for j,(key,label,col) in enumerate((("vision_correct_count","Vision decisions","#175e82"),
        ("correct_bin_count","Correct physical bin","#d58d45"),("safe_task_count","Safe task handling","#258a78"))):
        den="physical_target_count" if j==1 else "target_count"
        rates=[r[key]/r[den] for r in primary]
        bars=axs[0].bar(x+(j-1)*.24,rates,.23,label=label,color=col)
        axs[0].bar_label(bars,labels=[f"{r[key]}/{r[den]}" for r in primary],padding=2,fontsize=8)
    axs[0].set(ylabel="Fraction",ylim=(0,1.23),xticks=x,xticklabels=[r["case"] for r in primary])
    axs[0].legend(ncol=3,loc="upper center",fontsize=8)
    rates=[r["throughput_fruit_per_sim_min"] for r in primary]
    bars=axs[1].bar(x,rates,color="#77a5a2")
    axs[1].bar_label(bars,labels=[f"{v:.2f}\n{r['duration_s']:.1f}s" for v,r in zip(rates,primary)],padding=4,fontsize=8)
    axs[1].set(ylabel="Correct bins / simulation minute",ylim=(0,max(rates,default=1)*1.25 if max(rates,default=0) else 1),
               xticks=x,xticklabels=[r["case"] for r in primary])
    fig.savefig(output/"system_metrics.png",dpi=175)
    plt.close(fig)

    fig,axes=plt.subplots(len(primary),3,figsize=(14.5,2.5*len(primary)),layout="constrained")
    colors=("#9c5a30","#255777","#407d61","#8e5d99","#b79227")
    for i,result in enumerate(primary):
        for track,trace in curves[result["run_id"]].items():
            if not trace:
                continue
            ts=signal(trace,"time_s")
            t=ts-ts[0]
            for d,col in zip(DIGITS,colors):
                axes[i,0].plot(t,signal(trace,f"ball_normal_{d}_n"),c=col,lw=.8,alpha=.83,
                               label=d if track==next(iter(curves[result["run_id"]])) else None)
            for phase, linestyle in (("HOLD","-"),("TRANSPORT","--")):
                segment=[r for r in trace if r["phase"]==phase and r.get("relative_slip_mm")]
                if segment:
                    axes[i,1].plot(signal(segment,"time_s")-ts[0],signal(segment,"relative_slip_mm"),
                                   ls=linestyle,lw=1,label=f"T{track:02d} {phase}")
            place=[r for r in trace if r["phase"]=="PLACE"]
            if place:
                axes[i,2].plot(signal(place,"time_s")-ts[0],signal(place,"ball_table_normal_n"),lw=1,label=f"T{track:02d}")
        axes[i,0].set_ylabel(result["case"]+"\nNormal force (N)")
        axes[i,0].axhline(2.4,ls=":",c="#7b7777",lw=.65)
        axes[i,1].set_ylabel("Slip (mm)")
        axes[i,2].set_ylabel("Table reaction (N)")
        for ax in axes[i,1:]:
            if ax.get_legend_handles_labels()[0]:
                ax.legend(fontsize=6,ncol=2)
    for ax,title in zip(axes[0],("Fingertip normal force","HOLD and transport","PLACE table support")):
        ax.set_title(title)
    if axes[0,0].get_legend_handles_labels()[0]:
        axes[0,0].legend(fontsize=7,ncol=3)
    for ax in axes[-1]:
        ax.set_xlabel("Time from this fruit's approach (s)")
    fig.savefig(output/"force_slip_system.png",dpi=170)
    plt.close(fig)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output",type=Path,required=True)
    p.add_argument("--suite",type=Path,default=SUITE)
    args=p.parse_args()
    suite=load(args.suite)
    output=args.output
    groups=("scenario_runs","fault_runs","candidate_runs")
    paths=[path.parent for group in groups for path in sorted((output/group).glob("*/safety_evidence.json"))]
    records,curves,digits=[],{},[]
    for path in paths:
        run, force_rows, trace = evaluate(path)
        records.append(run)
        if run["case"] in suite["primary"] and run["strategy"]=="tactile":
            curves[run["run_id"]]=trace
        digits.extend(dict(run_id=run["run_id"],case=run["case"],strategy=run["strategy"],**r) for r in force_rows)
        print(run["case"],run["strategy"],run["correct_bin_count"],run["error"],flush=True)
    indexed={(x["case"],x["strategy"]):x for x in records}
    if len(indexed)!=len(records):
        raise ValueError("More than one run was supplied for one case/strategy")
    primary=[indexed[(key,"tactile")] for key in suite["primary"]]
    base=indexed[("nominal","tactile")]
    exact=compare_nominal(base,indexed[("nominal_repeat","tactile")])
    totals={key:sum(r[key] for r in primary) for key in (
        "target_count","initial_detected","vision_correct_count","physical_target_count","safe_policy_bin_count",
        "actual_bin_count","correct_bin_count","safe_task_count","explicit_safe_review","attempts","visible_appearance_correct",
        "visible_appearance_scored","safe_stop_count","abnormal_collisions","duration_s")}
    totals["throughput_fruit_per_sim_min"]=60*totals["correct_bin_count"]/totals["duration_s"]
    faults={r["case"]:r["fault_validation"] for r in records if "fault_validation" in r}
    candidate=next((r for r in records if r["strategy"]=="relief"),None)
    bc=comparison(base,candidate) if candidate else None
    if bc is not None:
        save_json(output/"candidate_comparison.json",bc)
    save_json(output/"acceptance.json",dict(primary_case_ids=suite["primary"],primary_totals=totals,
        official_strategy="tactile",deterministic_nominal_repeat=exact,fault_validation=faults,candidate_bc=bc,runs=records))
    save_csv(output/"summary.csv",[{k:v for k,v in r.items() if k not in
        ("trials","instances","scenario","fault_validation")} for r in records])
    save_csv(output/"instances.csv",[dict(run_id=r["run_id"],case=r["case"],strategy=r["strategy"],**i)
                                   for r in records for i in r["instances"]])
    save_csv(output/"trials.csv",[dict(run_id=r["run_id"],case=r["case"],strategy=r["strategy"],**t)
                                for r in records for t in r["trials"]])
    save_csv(output/"finger_metrics.csv",digits)
    save_json(output/"fault_validation.json",faults)
    plots(output,primary,curves)


if __name__=="__main__":
    main()
