"""Run an independent fixed-reserve comparison on the frozen TRWO-V3 controller."""

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from functools import partial
from hashlib import sha256
from itertools import product
import json
import os
from pathlib import Path
import subprocess
import sys

import numpy as np

from grasp_roll_v2 import mujoco
from multifinger_benchmark import verify_pairs
from report_wrench_v2 import write_csv
from tactile_benchmark import CONFIG, PROJECT, save_json
from tactile_benchmark_v2 import OPTIONS
from trwo_benchmark import run


DEFAULT = PROJECT / "configs/experiments/gwgp_reserve_comparison.json"
STRATEGIES = ("repaired", "ours_v2", "v3_no_reserve", "ours_v3")
IDENTITY = ("condition", "fruit", "seed", "strategy")


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def assemble_protocol(project, config_path, campaign):
    config = read_json(config_path)
    frozen = read_json(project / config["frozen_reference"])
    suite = read_json(project / frozen["v2_reference"])
    conditions = suite["conditions"]
    extra = config.get("extra_conditions", {})
    overlap = conditions.keys() & extra.keys()
    if overlap:
        raise ValueError(f"Trial conditions already defined: {', '.join(sorted(overlap))}")
    conditions.update(extra)
    selection = config[campaign]
    chosen = selection["conditions"]
    fruits = selection["fruits"]
    seeds = selection["seeds"]
    if set(chosen) - conditions.keys() or set(fruits) - {"apple", "tomato"} or any(
        not values or len(set(values)) != len(values) for values in (chosen, fruits, seeds)
    ) or any(type(seed) is not int or seed < 0 for seed in seeds):
        raise ValueError(f"Invalid conditions, fruits or seeds in {campaign}")
    if set(config["formal"]["seeds"]) & set(config["smoke"]["seeds"]):
        raise ValueError("Formal and smoke seeds overlap")
    return suite, frozen["reflex"], list(product(chosen, fruits, seeds, STRATEGIES))


def run_campaign(root, config_path, campaign, jobs):
    suite, reflex, cases = assemble_protocol(PROJECT, config_path, campaign)
    protocol, v2 = read_json(CONFIG), read_json(OPTIONS)
    root.mkdir(parents=True, exist_ok=False)
    sources = [*Path(__file__).parent.glob("*.py"),
               *(PROJECT / "src/fruit_sorting/control").glob("*.py"),
               *(PROJECT / "src/fruit_sorting/sensing").glob("*.py")]
    save_json(root / "experiment_config.json", dict(
        campaign=campaign, selection=read_json(config_path)[campaign], strategies=STRATEGIES,
        suite=suite, protocol=protocol, v2_options=v2, reflex=reflex,
        git_head=subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=PROJECT, text=True).strip(),
        command=sys.argv, python=sys.version, numpy=np.__version__, mujoco=mujoco.__version__,
        selection_sha256=sha256(config_path.read_bytes()).hexdigest(),
        code_sha256={str(p.resolve().relative_to(PROJECT)): sha256(p.read_bytes()).hexdigest() for p in sources},
    ))
    write_csv(root / "scheduled_trials.csv", IDENTITY, (dict(zip(IDENTITY, key)) for key in cases))
    execute = partial(run, root, suite, protocol, v2, reflex)
    outcomes = {}
    state_path = root / "campaign_result.json"
    with (root / "completed_trials.jsonl").open("x", encoding="utf-8") as receipts:
        with ProcessPoolExecutor(max_workers=jobs) as worker:
            futures = {worker.submit(execute, *key): key for key in cases}
            for future in as_completed(futures):
                key = futures[future]
                row = future.result()
                identity = tuple(row[field] for field in IDENTITY)
                if identity != key or identity in outcomes:
                    raise RuntimeError(f"Unexpected trial identity {identity} for {key}")
                outcomes[key] = row
                receipts.write(json.dumps(row, ensure_ascii=False) + "\n")
                receipts.flush()
                os.fsync(receipts.fileno())
    rows = [outcomes[key] for key in cases]
    fields = list(dict.fromkeys(field for row in rows for field in row))
    pending = root / "summary.pending.csv"
    write_csv(pending, fields, rows)
    pending.replace(root / "summary.csv")
    matched = verify_pairs(root, rows, STRATEGIES)
    valid = sum(row["valid"] for row in rows)
    save_json(state_path, dict(scheduled=len(cases), completed=len(rows), valid=valid, pairs_matched=matched))
    return int(not matched or valid != len(cases))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("campaign", choices=("smoke", "formal"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--config", type=Path, default=DEFAULT)
    parser.add_argument("--jobs", type=int, default=1)
    args = parser.parse_args()
    if args.jobs < 1:
        parser.error("Use at least one worker")
    return run_campaign(args.output.resolve(), args.config.resolve(), args.campaign, args.jobs)


if __name__ == "__main__":
    raise SystemExit(main())
