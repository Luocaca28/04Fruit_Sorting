"""Compare legacy, joint-scored, and touch-verified planning on the same mango bench."""

import argparse
import csv
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from hashlib import sha256
from itertools import product
import json
from pathlib import Path
import subprocess
import sys

import numpy as np

from adaptive_grasp import ROOT, execute, load, make_config
from gwgp_mango import JointPlanning, PredictionTelemetry, ValidatedRecovery
from gwgp_mango_control import MangoReflexControl
from multifinger_benchmark import model_digest, read_rows, signal, verify_pairs
from multifinger_mango import MangoMultifingerBench
from single_scan_scene import write_json
from trwo_mango_regrasp import PhysicalRegraspBench


SUITE = ROOT / "configs/experiments/gwgp_mango.json"


class GWGPBench(PhysicalRegraspBench):
    def __init__(self, *args, gwgp_strategy, options):
        self.gwgp_strategy = gwgp_strategy
        super().__init__(*args, method="ours_v2", options=options)

    def grasp_type(self, body):
        base = MangoMultifingerBench.grasp_type(self, body)
        if self.gwgp_strategy == "C":
            class VerifiedJointGrasp(ValidatedRecovery, JointPlanning, PredictionTelemetry, MangoReflexControl, base):
                pass
            return VerifiedJointGrasp
        if self.gwgp_strategy == "B":
            class JointGrasp(JointPlanning, PredictionTelemetry, MangoReflexControl, base):
                pass
            return JointGrasp

        class LegacyGrasp(PredictionTelemetry, MangoReflexControl, base):
            pass
        return LegacyGrasp


def optional_json(path):
    return load(path) if path.is_file() else {}


def finite_reduce(values, operation):
    finite = values[np.isfinite(values)]
    return float(operation(finite)) if len(finite) else None


def summarize(path, initial_x, initial_y, yaw):
    run = load(path / "outcome.json")
    track = path / "track_01"
    plan = optional_json(track / "adaptive_candidates.json")
    recovery = optional_json(track / "physical_regrasp.json")
    attempt = optional_json(track / "first_attempt_metrics.json") or optional_json(track / "metrics.json")
    chosen = next((r for r in plan.get("candidates", []) if r["id"] == plan["selected"]), {})
    observations = read_rows(track / "gwgp_tactile_validation.csv")
    rows = read_rows(track / "trajectory.csv")
    stages = {r["phase"] for r in rows}
    settled = [r for r in observations if r["phase"] == "GRASP_STABLE"]
    torque = [r for r in observations if r["phase"] in {"LIFT", "HOLD", "TRANSPORT"}]
    last = settled[-1] if settled else {}
    cloud = path / "scans/scan_01/visible_points_world_m.npy"
    inputs = cloud if cloud.is_file() else path / "scans/scan_01/depth_m.npy"
    first = bool(recovery.get("first_attempt_success", run["passed"]))
    retry_folder = track.parent / recovery.get("retry_directory", "") if recovery.get("retry_directory") else None
    retry = optional_json(retry_folder / "metrics.json") if retry_folder else {}
    retry_rows = read_rows(retry_folder / "trajectory.csv") if retry_folder else []
    peaks = [float(value) for result in (attempt, retry)
             for value in (result.get("peak_normal_n") or {}).values() if value is not None]
    carry = optional_json(track / "mango_control.json")
    state = read_rows(path / "telemetry.csv")
    retry_count = recovery.get("physical_regrasp_count", 0)
    selected_legacy = max((r for r in plan.get("candidates", []) if r.get("legacy_executable", False)
                           and r["id"] in {"calibrated_prior", "local_center", "short_axis", "forward_shoulder",
                                           "rear_shoulder", "raised_opposition", "center_low_yaw",
                                           "clearance_raise", "clearance_roll", "clearance_center"}),
                          key=lambda r: r["legacy_score"], default={})
    same_safe_pool = max((r for r in plan.get("candidates", []) if r["executable"] and "legacy_score" in r),
                         key=lambda r: r["legacy_score"], default={})
    return dict(success=bool(run["passed"]), first_success=first,
                failure_phase=run.get("failure_phase"), failure_reason=run.get("error"),
                selected=plan.get("selected"), legacy_on_shared_pool=selected_legacy.get("id"),
                legacy_rank_on_joint_safe_pool=same_safe_pool.get("id"),
                candidates=len(plan.get("candidates", ())),
                safe_candidates=sum(r["executable"] for r in plan.get("candidates", ())),
                planned=bool(chosen), preformed="PROBE" in stages, touched="WRAP" in stages,
                stable_grasp="LIFT" in stages, transferred="HOLD" in stages,
                transported=bool(attempt.get("transport_passed") or retry.get("transport_passed")),
                predicted_support_n=chosen.get("gwgp_quality", {}).get("support_capacity_n"),
                predicted_peak_n=chosen.get("gwgp_quality", {}).get("minimum_peak_n"),
                peak_force_n=max(peaks, default=None),
                peak_self_n=finite_reduce(signal(rows + retry_rows, "hand_self_normal_n"), np.max),
                torque_p95_nm=finite_reduce(signal(torque, "torque_residual_nm"), partial(np.percentile, q=95)),
                stable_opposition=float(last["opposition"]) if last else None,
                stable_contact_error_m=finite_reduce(np.array([float(value) for key, value in last.items()
                                                               if key.endswith("prediction_error_m") and value]), np.mean),
                first_v3_fast_samples=carry.get("fast_samples", 0), first_v3_slow_solves=carry.get("slow_solves", 0),
                retreats=int(recovery.get("retreat_completed", False)), retries=retry_count,
                retry_contact=bool(retry_folder and any(r["phase"] == "CONTACT_CONFIRMED"
                                   for r in retry_rows)),
                recovery_s=(recovery["events"][-1]["time_s"]-recovery["events"][0]["time_s"]
                            if recovery.get("events") else None),
                duration_s=float(state[-1]["time_s"]) if state else None,
                initial_x_m=initial_x, initial_y_m=initial_y, yaw_deg=yaw,
                scene_sha256=model_digest(path / "scene.xml"),
                target_sha256=sha256(inputs.read_bytes()).hexdigest() if inputs.is_file() else None)


def run_trial(root, base, control, configuration, selection, condition, seed, strategy):
    settings = {**base["mango"], **base["conditions"][condition]["mango"]}
    config = ROOT / settings["config"]
    case_id = settings["case"]
    suite = load(config)
    case = next(c for c in suite["cases"] if c["id"] == case_id)
    nominal = make_config(suite, case)["initial_scene"][0]["xy_m"]
    rng = np.random.default_rng(seed)
    xy = np.asarray(nominal) + rng.uniform(-1., 1., 2) * settings["xy_jitter_m"]
    yaw = case["yaw_deg"] + settings["yaw_delta_deg"] + rng.uniform(-1., 1.) * selection["yaw_jitter_deg"]
    case = {**case, "seed": seed, "xy_m": xy.tolist(), "yaw_deg": yaw}
    options = dict(allocation=base["allocation"], wrench=base["wrench"], geometry=base["geometry"],
                   reflex=control["reflex"], gwgp={**configuration["gwgp"], **selection.get("gwgp_overrides", {})},
                   disturbance={}, method="ours_v2")
    output = root / condition / strategy / f"seed_{seed}"
    factory = partial(GWGPBench, gwgp_strategy=strategy, options=options)
    execute(output, config, case_id, "D", case_overrides=case, bench_factory=factory)
    trace = output / case_id / "D"
    row = dict(condition=condition, seed=seed, strategy=strategy, fruit="mango",
               trace_folder=str(trace.relative_to(root)), **summarize(trace, float(xy[0]), float(xy[1]), float(yaw)))
    write_json(output / "gwgp_metrics.json", row)
    print(json.dumps(row), flush=True)
    return row


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("campaign", choices=("development", "formal", "guard_validation"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--suite", type=Path, default=SUITE)
    parser.add_argument("--jobs", type=int, default=1)
    args = parser.parse_args()
    configuration = load(args.suite)
    selection = configuration[args.campaign]
    root = args.output.resolve()
    root.mkdir(parents=True, exist_ok=False)
    base = load(ROOT / configuration["base_suite"])
    control = load(ROOT / configuration["control_suite"])
    files = (*Path(__file__).parent.glob("*.py"), ROOT / "src/fruit_sorting/planning/gwgp.py",
             ROOT / "src/fruit_sorting/control/tactile_reflex.py",
             ROOT / "src/fruit_sorting/control/wrench_grasp_controller.py")
    write_json(root / "experiment_config.json", dict(
        configuration=configuration, selection=selection, base=base, control=control,
        git_head=subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip(),
        code_sha256={str(path.resolve().relative_to(ROOT)): sha256(path.read_bytes()).hexdigest() for path in files},
        argv=sys.argv))
    execute_trial = partial(run_trial, root, base, control, configuration, selection)
    cases = list(product(configuration["scans"], selection["seeds"], configuration["strategies"]))
    with ProcessPoolExecutor(max_workers=args.jobs) as workers:
        futures = [workers.submit(execute_trial, *case) for case in cases]
        rows = [job.result() for job in futures]
    with (root / "summary.csv").open("x", newline="") as handle:
        table = csv.DictWriter(handle, fieldnames=list(rows[0]))
        table.writeheader()
        table.writerows(rows)
    groups = {}
    for row in rows:
        groups.setdefault((row["condition"], row["seed"]), set()).add(row["yaw_deg"])
    matched = verify_pairs(root, rows, configuration["strategies"])
    return int(not matched or any(len(yaws) != 1 for yaws in groups.values()))


if __name__ == "__main__":
    raise SystemExit(main())
