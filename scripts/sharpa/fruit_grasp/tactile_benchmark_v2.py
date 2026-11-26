"""Run paired V1, V2 and module ablations using the same physical benchmark."""

import argparse
from concurrent.futures import ProcessPoolExecutor
import csv
import hashlib
import itertools
import json
from pathlib import Path
import subprocess
import sys

import numpy as np

from grasp_roll_v2 import DIGITS, mujoco, write_rows
from tactile_benchmark import BenchmarkScene, CONFIG, PROJECT, catalog, load_configuration, run_case, save_json
from tactile_v2_scene import TactileV2Scene


OPTIONS = CONFIG.with_name("tactile_v2.json")
STRATEGIES = {
    "baseline": (),
    "v1": (),
    "v2": ("preshape", "contact", "support"),
    "preshape_only": ("preshape",),
    "contact_only": ("contact",),
    "support_only": ("support",),
}


def telemetry_metrics(path, self_abort):
    peak = None
    episodes = trips = 0
    had_contact = was_over = False
    carry = []
    if path.exists():
        with path.open(newline="") as stream:
            for row in csv.DictReader(stream):
                force = float(row["hand_self_normal_n"])
                touching, exceeded = force > 1e-8, force > self_abort
                episodes += touching and not had_contact
                trips += exceeded and not was_over
                had_contact, was_over = touching, exceeded
                if row["phase"] in {"CONTACT", "FORCE_ADJUST"}:
                    pad = max(float(row[f"touch_{digit}_n"]) for digit in DIGITS)
                    peak = pad if peak is None else max(peak, pad)
                if row["phase"] in {"HOLD", "TRANSPORT"} and row["invalid_tactile"] == "0":
                    carry.append(float(row["touch_total_raw_n"]))
    return dict(contact_peak_n=peak, self_contact_episodes=int(episodes), self_contact_limit_episodes=int(trips),
                hold_transport_mean_n=float(np.mean(carry)) if carry else None,
                hold_transport_std_n=float(np.std(carry)) if carry else None)


def campaign_case(root, protocol, options, cfg, fruit, strategy, seed):
    folder = root / fruit / strategy / f"seed_{seed}"
    modules = STRATEGIES[strategy]
    trial_protocol = {**protocol, "v2_modules": modules, "v2_options": options} if modules else protocol
    mode = "baseline" if strategy == "baseline" else "adaptive"
    result = run_case(folder, trial_protocol, fruit, mode, seed,
                      scene_type=TactileV2Scene if modules else BenchmarkScene)
    result.update(strategy=strategy, **telemetry_metrics(folder/"grasp_trajectory.csv", cfg["self_contact_abort_n"]))
    save_json(folder / "v2_metrics.json", result)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--config", type=Path, default=CONFIG)
    parser.add_argument("--options", type=Path, default=OPTIONS)
    parser.add_argument("--fruits", choices=tuple(catalog()), nargs="+", default=list(catalog()))
    parser.add_argument("--strategies", choices=tuple(STRATEGIES), nargs="+", default=["baseline", "v1", "v2"])
    parser.add_argument("--seed", type=int, default=112610)
    parser.add_argument("--trials", type=int, default=10)
    parser.add_argument("--jobs", type=int, default=1)
    args = parser.parse_args()
    if min(args.trials, args.jobs) < 1 or args.seed < 0:
        parser.error("Trials and jobs must be positive and seed must be nonnegative")
    if len(set(args.strategies)) != len(args.strategies) or len(set(args.fruits)) != len(args.fruits):
        parser.error("Each strategy and fruit may be selected only once")
    protocol = json.loads(args.config.read_text())
    options = json.loads(args.options.read_text())
    cfg, plan = load_configuration()
    seeds = list(range(args.seed, args.seed + args.trials))
    args.output.mkdir(parents=True, exist_ok=False)
    code_paths = [
        Path(__file__).resolve(), Path(__file__).with_name("tactile_v2_scene.py").resolve(),
        Path(__file__).with_name("tactile_benchmark.py").resolve(),
        PROJECT / "src/fruit_sorting/control/tactile_v2.py",
        PROJECT / "src/fruit_sorting/control/adaptive_force.py",
        PROJECT / "src/fruit_sorting/evaluation/tactile_benchmark.py",
    ]
    save_json(args.output/"experiment_config.json",
              dict(protocol=protocol, options=options, fruits=args.fruits, seeds=seeds,
                   strategies={name: STRATEGIES[name] for name in args.strategies},
                   controller_config=cfg, plan={k: v.tolist() for k, v in plan.items()}, catalog=catalog(),
                   command=sys.argv, mujoco=mujoco.__version__, python=sys.version, numpy=np.__version__,
                   git_head=subprocess.check_output(["git","rev-parse","HEAD"], cwd=PROJECT, text=True).strip(),
                   code_sha256={str(p.relative_to(PROJECT)): hashlib.sha256(p.read_bytes()).hexdigest() for p in code_paths}))
    cases = [(args.output, protocol, options, cfg, fruit, strategy, seed) for fruit, seed, strategy
             in itertools.product(args.fruits, seeds, args.strategies)]
    if args.jobs == 1:
        results = [campaign_case(*case) for case in cases]
    else:
        with ProcessPoolExecutor(max_workers=args.jobs) as pool:
            results = [future.result() for future in [pool.submit(campaign_case, *case) for case in cases]]
    write_rows(args.output/"summary.csv", results)
    return int(any(not row["valid"] for row in results))


if __name__ == "__main__":
    raise SystemExit(main())
