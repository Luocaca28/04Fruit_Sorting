"""Run frozen dual-timescale campaigns on the existing matched workbench."""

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

from grasp_roll_v2 import mujoco
from multifinger_benchmark import (
    calibrate_metrics, model_digest, read_rows, run_trial, signal, verify_pairs,
)
from tactile_benchmark import CONFIG, PROJECT, run_case, save_json
from tactile_benchmark_v2 import OPTIONS, STRATEGIES as TACTILE_MODES
from trwo_scene import RoundReflex, RoundWrenchNoUnload
from wrench_metrics import wrench_metrics


SUITE = PROJECT / "configs/experiments/trwo_v3.json"
METHODS = {"ours_v3": RoundReflex, "v3_no_reserve": RoundReflex, "v3_no_coord": RoundReflex,
           "v2_no_unload": RoundWrenchNoUnload, "v2_no_both": RoundWrenchNoUnload}


def reflex_metrics(folder, row):
    trace = read_rows(folder / "reflex_state.csv")
    if not trace:
        return {"reflex_activations": 0, "reflex_active_s": 0.}
    time = signal(trace, "time_s")
    step = signal(trace, "fast_sample_interval_s")
    reserve = signal(trace, "reflex_peak_delta_n")
    active = reserve > 1e-8
    start = row.get("pulse_start_s")
    end = row.get("pulse_end_s")
    count = signal(trace, "activation_count")
    events = count > np.r_[0., count[:-1]]
    window = (time >= start) & (time <= end + .30) if start is not None else np.zeros(len(time), bool)

    def onset(flag):
        if start is None or not np.any(flag & window):
            return None
        return float((time[flag & window][0] - start) * 1000.)

    pulse_active = np.flatnonzero(active & window)
    return_candidates = np.flatnonzero(~active & (time >= end)) if end is not None else []
    return_time = next((float(time[i] - end) for i in return_candidates
                        if len(pulse_active) and i > pulse_active[-1] and i + 2 < len(time)), None)
    return dict(reflex_activations=int(count[-1]), reflex_active_s=float(step[active].sum()),
                reflex_activations_outside_window=int(np.count_nonzero(events & ~window)),
                reflex_first_delay_ms=onset(events),
                loss_detect_delay_ms=onset(np.array([item["loss_detected"] == "True" for item in trace])),
                reference_return_s=return_time,
                pulse_min_effective_pads=int(signal(trace, "effective_pads")[window].min()) if window.any() else None,
                pulse_min_support_up_n=float(signal(trace, "support_up_n")[window].min()) if window.any() else None,
                reflex_peak_delta_n=float(reserve.max()),
                fast_sampling_ms=float(np.median(step) * 1000.),
                fast_median_us=float(np.median(signal(trace, "fast_us"))),
                fast_p95_us=float(np.percentile(signal(trace, "fast_us"), 95)),
                total_command_p95_us=float(np.percentile(signal(trace, "full_step_us"), 95)))


def run(root, suite, protocol, v2, reflex, condition, fruit, seed, strategy):
    if strategy not in METHODS and strategy != "v3_no_reflex":
        return run_trial(root, suite, protocol, v2, condition, fruit, seed, strategy)
    return run_new(root, suite, protocol, v2, reflex, condition, fruit, seed, strategy)


def run_new(root, suite, protocol, v2, reflex, condition, fruit, seed, strategy):
    from wrench_grasp_scene import RoundWrench

    folder = root / condition / fruit / strategy / f"seed_{seed}"
    challenge = suite["conditions"][condition]
    settings = dict(allocation=suite["allocation"], disturbance=challenge.get("pulse", {}),
                    wrench=suite["wrench"], method=strategy, model_condition=challenge.get("model", {}),
                    reflex=reflex)
    options = {**protocol, "multifinger": settings, "v2_options": v2, "v2_modules": TACTILE_MODES["v2"]}
    row = run_case(folder, options, fruit, "adaptive", seed, scene_type=METHODS.get(strategy, RoundWrench),
                   on_scene=lambda instance: instance.save_multifinger())
    raw = folder / "grasp_trajectory.csv"
    row.update(calibrate_metrics(folder, raw, suite["risk_proxy_threshold_n"]))
    row.update(wrench_metrics(folder, folder, raw, row))
    row.update(reflex_metrics(folder, row))
    if (folder / "grasp.xml").is_file():
        row["scene_sha256"] = model_digest(folder / "grasp.xml")
    if (folder / "target_input.json").is_file():
        row["target_sha256"] = sha256((folder / "target_input.json").read_bytes()).hexdigest()
    row.update(fruit=fruit, strategy=strategy, condition=condition, seed=seed,
               trace_folder=str(folder.relative_to(root)))
    save_json(folder / "multifinger_metrics.json", row)
    print(json.dumps(row), flush=True)
    return row


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("campaign", choices=("development", "core", "v3_ablation", "v2_ablation"))
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--suite", default=SUITE, type=Path)
    parser.add_argument("--jobs", default=1, type=int)
    args = parser.parse_args()
    configuration = json.loads(args.suite.read_text())
    suite = json.loads((PROJECT / configuration["v2_reference"]).read_text())
    protocol, v2 = (json.loads(path.read_text()) for path in (CONFIG, OPTIONS))
    selection = configuration[args.campaign]
    seeds = list(range(selection["seed"], selection["seed"] + selection["trials"]))
    conditions, fruits, strategies = [selection[key] for key in ("conditions", "fruits", "strategies")]
    root = args.output.resolve()
    root.mkdir(parents=True, exist_ok=False)
    files = [*Path(__file__).parent.glob("*.py"),
             *(PROJECT / "src/fruit_sorting/control").glob("*.py"),
             *(PROJECT / "src/fruit_sorting/sensing").glob("*.py")]
    save_json(root / "experiment_config.json", dict(
        suite=suite, protocol=protocol, v2_options=v2, reflex=configuration["reflex"],
        conditions=conditions, fruits=fruits, strategies=strategies, seeds=seeds,
        command=sys.argv, python=sys.version, numpy=np.__version__, mujoco=mujoco.__version__,
        git_head=subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=PROJECT, text=True).strip(),
        code_sha256={str(p.resolve().relative_to(PROJECT)): sha256(p.read_bytes()).hexdigest() for p in files}))
    execute = partial(run, root, suite, protocol, v2, configuration["reflex"])
    cases = list(product(conditions, fruits, seeds, strategies))
    with ProcessPoolExecutor(max_workers=args.jobs) as pool:
        rows = [future.result() for future in [pool.submit(execute, *case) for case in cases]]
    fields = list(dict.fromkeys(key for row in rows for key in row))
    with (root / "summary.csv").open("x", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    return int(not verify_pairs(root, rows, strategies) or any(not row["valid"] for row in rows))


if __name__ == "__main__":
    raise SystemExit(main())
