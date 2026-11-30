"""Run fixed, original, repaired and collaborative grasps with matched conditions."""

import argparse
import csv
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from hashlib import sha256
import itertools
import json
from pathlib import Path
import subprocess
import sys
import xml.etree.ElementTree as ET

import numpy as np

from fruit_sorting.sensing.contact_estimator import DIGITS
from grasp_roll_v2 import mujoco, write_rows
from multifinger_scene import RoundCollaborative, RoundOriginal, RoundRepaired
from tactile_benchmark import CONFIG, PROJECT, catalog, run_case, save_json
from tactile_benchmark_v2 import OPTIONS, STRATEGIES as V2_MODES


SUITE = PROJECT / "configs/experiments/adaptive_multifinger.json"
STRATEGIES = ("baseline", "original", "repaired", "ours_v1")
WRENCH_STRATEGIES = ("ours_v2", "v2_no_wrench", "v2_no_peak", "v2_no_geometry")
FRUITS = (*catalog(), "mango")


def model_digest(path):
    tree = ET.parse(path)
    for node in tree.iter():
        for key, val in node.attrib.items():
            if key.startswith("file"):
                node.set(key, sha256((path.parent / val).read_bytes()).hexdigest())
    return sha256(ET.tostring(tree.getroot())).hexdigest()


def read_rows(path):
    if not path.is_file():
        return []
    with path.open(newline="") as stream:
        return list(csv.DictReader(stream))


def signal(rows, key):
    return np.array([float(row[key]) if row.get(key) not in {"", None} else np.nan for row in rows])


def finite_stat(values, statistic):
    values = values[np.isfinite(values)]
    return float(statistic(values)) if len(values) else None


def calibrate_metrics(folder, raw_path, proxy_threshold):
    rows = read_rows(folder / "five_finger_state.csv")
    raw = read_rows(raw_path)
    schema_path = folder / "five_finger_schema.json"
    if not rows or not raw or not schema_path.exists():
        return {}
    schema = json.loads(schema_path.read_text())
    dt = schema["dt_s"]
    pulse_end = schema["disturbance_end_s"]
    pulse_start = schema["disturbance_start_s"]
    force = np.array([signal(raw, f"ball_normal_{digit}_n") for digit in DIGITS]).T
    peak = np.max(force, axis=1)
    sampled = np.array([signal(rows, f"{digit}_normal_n") for digit in DIGITS]).T
    goals = np.array([signal(rows, f"{digit}_target_n") for digit in DIGITS]).T
    carry = [row for row in rows if row["phase"] in {"HOLD", "TRANSPORT"}]
    air = [row for row in rows if row["phase"] in {"SUPPORT_CHECK", "LIFT", "HOLD", "TRANSPORT"}]
    mask = signal(raw, "hand_self_normal_n") > 1e-8
    phases = np.array([row["phase"] for row in raw])
    sustained = np.isin(phases, ("LIFT", "HOLD", "TRANSPORT"))
    clearance = signal(raw, "ball_clearance_mm")
    table = signal(raw, "ball_table_normal_n")
    lifted = sustained & (clearance >= 30.) & (table < .10)
    airborne = np.maximum.accumulate(sustained & (clearance >= 8.) & (table < .10))
    intentional_descent = np.maximum.accumulate(np.isin(phases, ("PLACE", "RELEASE", "RETREAT")))
    low = (sustained | (phases == "RECOVERY")) & ~intentional_descent & airborne & (clearance < 4.)
    edges = np.flatnonzero(np.diff(np.r_[False, low, False]))
    dropped = bool(np.any((edges[1::2] - edges[::2]) * dt >= .06 - 1e-9))
    result = dict(
        lift_success=bool(lifted.any()), drop_observed=bool(dropped), duration_s=float(raw[-1]["time_s"]),
        peak_normal_n=float(peak.max()), peak_total_normal_n=float(force.sum(axis=1).max()),
        above_proxy_s=float(dt * np.count_nonzero(peak > proxy_threshold)),
        above_proxy_integral_ns=float(dt * np.maximum(force - proxy_threshold, 0.).sum()),
        carry_force_mean_n=finite_stat(signal(carry, "normal_total_n"), np.mean),
        carry_force_std_n=finite_stat(signal(carry, "normal_total_n"), np.std),
        carry_concentration=finite_stat(signal(carry, "force_concentration"), np.mean),
        max_relative_displacement_mm=finite_stat(signal(air, "relative_displacement_mm"), np.max),
        max_relative_rotation_deg=finite_stat(signal(air, "relative_rotation_deg"), np.max),
        min_stability=finite_stat(signal(carry, "stability_index"), np.min),
        carry_effective_fingers=finite_stat(signal(carry, "effective_fingers"), np.mean),
        max_net_force_n=finite_stat(np.linalg.norm([signal(air, f"net_force_n_{a}") for a in "xyz"], axis=0), np.max),
        max_net_torque_nm=finite_stat(np.linalg.norm([signal(air, f"net_torque_nm_{a}") for a in "xyz"], axis=0), np.max),
        self_contact_episodes=int(np.count_nonzero(mask & ~np.r_[False, mask[:-1]])),
        finger_contact_losses=sum(row[f"{digit}_contact_lost"] == "True"
                                  for row, digit in itertools.product(air, DIGITS)),
        tracking_mae_n=finite_stat(np.where(goals > 0., np.abs(goals - sampled), np.nan), np.mean),
        solver_median_us=finite_stat(signal(rows, "solver_us"), np.median),
        solver_p95_us=finite_stat(signal(rows, "solver_us"), lambda data: np.percentile(data, 95)),
        solves=int(signal(rows, "solve_count").max()), infeasible_solves=int(signal(rows, "infeasible_count").max()),
        pulse_delivered=pulse_start is not None, pulse_start_s=pulse_start, pulse_end_s=pulse_end,
        **{f"peak_{digit}_n": float(force[:, i].max()) for i, digit in enumerate(DIGITS)},
        **{f"first_{digit}_s": next((float(r["time_s"]) for r in raw if float(r[f"ball_normal_{digit}_n"]) >= .10), None)
           for digit in DIGITS},
        **{f"stiffness_{digit}_samples": sum(float(row[f"{digit}_stiffness_confidence"]) >= .50 for row in rows)
           for digit in DIGITS})
    if pulse_start is not None:
        time = signal(rows, "time_s")
        position = np.array([signal(rows, f"fruit_wrist_m_{axis}") for axis in "xyz"]).T
        before = np.flatnonzero((time <= pulse_start) & np.isfinite(position).all(axis=1))
        if len(before):
            delta = 1000. * np.linalg.norm(position - position[before[-1]], axis=1)
            result["pulse_peak_delta_mm"] = finite_stat(delta[(time >= pulse_start) & (time <= pulse_end + .5)], np.max)
            result["pulse_residual_delta_mm"] = finite_stat(
                delta[(time >= pulse_end + .30) & (time <= pulse_end + .50)], np.mean)
    return result


def run_trial(root, suite, protocol, v2, condition, fruit, seed, strategy):
    folder = root / condition / fruit / strategy / f"seed_{seed}"
    challenge = suite["conditions"][condition]
    settings = {"allocation": suite["allocation"], "disturbance": challenge.get("pulse", challenge)
                if "wrench" not in suite else challenge.get("pulse", {})}
    if "wrench" in suite:
        settings.update(wrench=suite["wrench"], method=strategy, geometry=suite.get("geometry", {}),
                        model_condition=challenge.get("model", {}))
    if fruit == "mango":
        mango_options = {**suite["mango"], **challenge.get("mango", {})}
        row, trace_folder, scene_xml, initial_target = mango_trial(folder, settings, mango_options, seed, strategy)
        raw = trace_folder / "trajectory.csv"
    else:
        scene = {"repaired": RoundRepaired, "ours_v1": RoundCollaborative}.get(strategy, RoundOriginal)
        if "wrench" in settings:
            from wrench_grasp_scene import RoundWrench, RoundWrenchRepaired, RoundWrenchV1

            scene = {"repaired": RoundWrenchRepaired, "ours_v1": RoundWrenchV1}.get(strategy, RoundWrench)
        mode = "baseline" if strategy == "baseline" else "adaptive"
        options = {**protocol, "multifinger": settings, "v2_options": v2, "v2_modules": V2_MODES["v2"]}
        row = run_case(folder, options, fruit, mode, seed, scene_type=scene,
                       on_scene=lambda instance: instance.save_multifinger())
        trace_folder = folder
        raw = folder / "grasp_trajectory.csv"
        scene_xml = folder / "grasp.xml"
        initial_target = folder / "target_input.json"
    row.update(calibrate_metrics(trace_folder, raw, suite["risk_proxy_threshold_n"]))
    if "wrench" in settings:
        from wrench_metrics import wrench_metrics

        row.update(wrench_metrics(trace_folder, folder, raw, row))
    if scene_xml.is_file():
        row["scene_sha256"] = model_digest(scene_xml)
    if initial_target.is_file():
        row["target_sha256"] = sha256(initial_target.read_bytes()).hexdigest()
    row.update(fruit=fruit, strategy=strategy, condition=condition, seed=seed,
               trace_folder=str(trace_folder.relative_to(root)))
    save_json(folder / "multifinger_metrics.json", row)
    print(json.dumps(row), flush=True)
    return row


def mango_trial(folder, settings, options, seed, strategy):
    sys.path.insert(0, str(PROJECT / "scripts/sharpa/mango"))
    from adaptive_grasp import execute, load, make_config
    from multifinger_mango import MangoMultifingerBench

    cfg = PROJECT / options["config"]
    case_id = options["case"]
    suite = load(cfg)
    case = next(case for case in suite["cases"] if case["id"] == case_id)
    if "reference_scene" in options:
        case = {**case, "reference_scene": options["reference_scene"]}
    case = {**case, "yaw_deg": case["yaw_deg"] + options.get("yaw_delta_deg", 0.)}
    nominal = make_config(suite, case)["initial_scene"][0]["xy_m"]
    xy = np.asarray(nominal) + np.random.default_rng(seed).uniform(-1., 1., 2) * options["xy_jitter_m"]
    mode = "D" if strategy in {"repaired", "ours_v1", *WRENCH_STRATEGIES} else "B"
    folder.mkdir(parents=True, exist_ok=False)
    nested = folder / case_id / mode
    execute(folder, cfg, case_id, mode, case_overrides={**case, "seed": seed, "xy_m": xy.tolist()},
            bench_factory=partial(MangoMultifingerBench, method=strategy, options=settings))
    outcome = json.loads((nested / "outcome.json").read_text())
    trace_folder = nested / "track_01"
    metrics_path = trace_folder / "metrics.json"
    metrics = json.loads(metrics_path.read_text()) if metrics_path.exists() else {}
    row = dict(mode=mode, valid=True, failure_phase=outcome["failure_phase"],
               failure_reason=outcome["error"], success=outcome["passed"],
               grasp_success=metrics.get("hold", {}).get("passed", False),
               transport_success=metrics.get("transport_passed", False),
               recoveries=0, initial_x_m=float(xy[0]), initial_y_m=float(xy[1]),
               mango_case=case_id, mango_specimen=case["specimen"])
    return row, trace_folder, nested / "scene.xml", nested / "scans/scan_01/decisions.json"


def verify_pairs(root, rows, strategies):
    grouped = {}
    for row in rows:
        grouped.setdefault((row["condition"], row["fruit"], row["seed"]), []).append(row)
    audits = []
    for (condition, fruit, seed), trials in grouped.items():
        result = dict(condition=condition, fruit=fruit, seed=seed, strategies=len(trials))
        for key in ("initial_x_m", "initial_y_m", "scene_sha256", "target_sha256"):
            values = {t.get(key) for t in trials}
            result[key + "_matched"] = len(values) == 1 and None not in values
        result["matched"] = len(trials) == len(strategies) and all(
            value for key, value in result.items() if key.endswith("_matched"))
        audits.append(result)
    write_rows(root / "pair_audit.csv", audits)
    return all(audit["matched"] for audit in audits)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--suite", type=Path, default=SUITE)
    parser.add_argument("--config", type=Path, default=CONFIG)
    parser.add_argument("--v2-options", type=Path, default=OPTIONS)
    parser.add_argument("--mango-reference-scene", type=Path, help="Optional prebuilt MJCF reference")
    parser.add_argument("--fruits", choices=FRUITS, nargs="+", default=FRUITS)
    parser.add_argument("--strategies", choices=STRATEGIES + WRENCH_STRATEGIES, nargs="+")
    parser.add_argument("--conditions", nargs="+")
    parser.add_argument("--seed", type=int, default=112610)
    parser.add_argument("--trials", type=int, default=3)
    parser.add_argument("--jobs", type=int, default=1)
    args = parser.parse_args()
    suite, protocol, v2 = (json.loads(path.read_text()) for path in (args.suite, args.config, args.v2_options))
    if args.mango_reference_scene:
        suite["mango"]["reference_scene"] = str(args.mango_reference_scene.resolve(strict=True))
    if "wrench" in suite:
        args.strategies = args.strategies or ["repaired", "ours_v1", "ours_v2"]
        if set(args.strategies) - {"repaired", "ours_v1", *WRENCH_STRATEGIES}:
            parser.error("The wrench suite compares Repaired and collaborative strategies")
    else:
        args.strategies = args.strategies or STRATEGIES
        if set(args.strategies) & set(WRENCH_STRATEGIES):
            parser.error("V2 strategies require the wrench suite")
    conditions = args.conditions or suite.get("default_conditions", list(suite["conditions"]))
    if set(conditions) - suite["conditions"].keys() or min(args.trials, args.jobs) < 1 or args.seed < 0:
        parser.error("Select known conditions, a nonnegative seed and positive trials and jobs")
    if set(args.fruits) != {"mango"} and ("v2_no_geometry" in args.strategies
            or any(suite["conditions"][condition].get("mango") for condition in conditions)):
        parser.error("Scan geometry conditions and the geometry ablation require --fruits mango")
    if any(len(values) != len(set(values)) for values in (conditions, args.fruits, args.strategies)):
        parser.error("Duplicate condition, fruit or strategy")
    root = args.output.resolve()
    root.mkdir(parents=True, exist_ok=False)
    seeds = range(args.seed, args.seed + args.trials)
    paths = (
        Path(__file__), Path(__file__).with_name("multifinger_scene.py"),
        Path(__file__).with_name("tactile_benchmark.py"), Path(__file__).with_name("tactile_v2_scene.py"),
        PROJECT / "scripts/sharpa/mango/multifinger_mango.py",
        PROJECT / "scripts/sharpa/mango/adaptive_grasp.py",
        *(PROJECT / "src/fruit_sorting/control" / name for name in ("adaptive_grasp_controller.py", "force_allocator.py")),
        *(PROJECT / "src/fruit_sorting/sensing" / name for name in
          ("contact_estimator.py", "slip_estimator.py", "contact_properties.py")))
    if "wrench" in suite:
        paths += tuple(PROJECT / name for name in (
            "src/fruit_sorting/control/grasp_geometry.py", "src/fruit_sorting/control/wrench_allocator.py",
            "src/fruit_sorting/control/wrench_grasp_controller.py",
            "scripts/sharpa/fruit_grasp/wrench_grasp_scene.py", "scripts/sharpa/fruit_grasp/wrench_challenges.py",
            "scripts/sharpa/fruit_grasp/wrench_metrics.py",
            "scripts/sharpa/fruit_grasp/grasp_humanlike.py", "scripts/sharpa/mango/wrench_mango_geometry.py",
            "scripts/sharpa/mango/adaptive_planner.py", "scripts/sharpa/mango/single_scan_grasp.py")
                       if (PROJECT / name).is_file())
    save_json(root / "experiment_config.json", dict(suite=suite, protocol=protocol, v2_options=v2,
              fruits=args.fruits, seeds=list(seeds), strategies=args.strategies, conditions=conditions,
              command=sys.argv, python=sys.version, mujoco=mujoco.__version__, numpy=np.__version__,
              git_head=subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=PROJECT, text=True).strip(),
              code_sha256={str(p.resolve().relative_to(PROJECT)): sha256(p.read_bytes()).hexdigest() for p in paths}))
    cases = list(itertools.product(conditions, args.fruits, seeds, args.strategies))
    run = partial(run_trial, root, suite, protocol, v2)
    if args.jobs == 1:
        rows = [run(*case) for case in cases]
    else:
        with ProcessPoolExecutor(max_workers=args.jobs) as pool:
            rows = [future.result() for future in [pool.submit(run, *case) for case in cases]]
    fields = list(dict.fromkeys(key for row in rows for key in row))
    with (root / "summary.csv").open("x", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    return int(not verify_pairs(root, rows, args.strategies) or any(not row["valid"] for row in rows))


if __name__ == "__main__":
    raise SystemExit(main())
