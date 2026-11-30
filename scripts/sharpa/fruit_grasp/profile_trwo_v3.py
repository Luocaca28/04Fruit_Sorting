"""Measure both synchronous control paths and the surrounding simulation tick."""

import argparse
import json
from pathlib import Path
from time import perf_counter_ns

import numpy as np

from grasp_roll_v2 import write_rows
from tactile_benchmark import CONFIG, PROJECT, run_case, save_json
from tactile_benchmark_v2 import OPTIONS, STRATEGIES
from trwo_benchmark import SUITE
from trwo_scene import REFLEX_PHASES, RoundReflex
from wrench_grasp_scene import RoundWrench


def profiled(scene_type):
    class Profiled(scene_type):
        def initialize_feedback(self):
            super().initialize_feedback()
            self.profile_rows = []
            self.pending_command = None

        def grasp_command(self, u=None):
            started = perf_counter_ns()
            previous_solves = self.multifinger.solve_count
            request = super().grasp_command(u)
            command_us = (perf_counter_ns() - started) / 1000.
            self.pending_command = started, command_us, self.multifinger.solve_count > previous_solves
            return request

        def tick(self, hand, offset=None):
            pending = self.pending_command
            self.pending_command = None
            previous = float(self.data.time)
            started = perf_counter_ns()
            try:
                return super().tick(hand, offset)
            finally:
                finished = perf_counter_ns()
                if pending is not None and self.state in REFLEX_PHASES | {"PLACE"}:
                    command_start, command_us, lp_called = pending
                    self.profile_rows.append(dict(
                        time_s=previous, phase=self.state, command_us=command_us,
                        tick_us=(finished - started) / 1000., cycle_us=(finished - command_start) / 1000.,
                        physics_step_s=float(self.data.time) - previous, lp_called=lp_called))

    return Profiled


def percentiles(rows, key):
    values = [row[key] for row in rows]
    if not values:
        return {}
    return dict(zip(("median", "p95", "p99", "maximum"), map(float, np.percentile(values, [50, 95, 99, 100]))))


def save_profile(scene):
    scene.save_multifinger()
    rows = scene.profile_rows
    write_rows(scene.folder / "control_profile.csv", rows)
    subsets = {"all": rows, "with_lp": [row for row in rows if row["lp_called"]],
               "without_lp": [row for row in rows if not row["lp_called"]]}
    summary = {name: dict(samples=len(group), cycle_us=percentiles(group, "cycle_us"),
                          command_us=percentiles(group, "command_us"), tick_us=percentiles(group, "tick_us"))
               for name, group in subsets.items()}
    summary["physics_step_s"] = percentiles(rows, "physics_step_s")
    calls = np.array([row["time_s"] for row in subsets["with_lp"]])
    summary["consecutive_lp_interval_s"] = (float(np.median(np.diff(calls))) if len(calls) > 1 else None)
    if hasattr(scene, "reflex_rows"):
        summary["reflex_sample_interval_s"] = percentiles(scene.reflex_rows, "fast_sample_interval_s")
        summary["fast_path_us"] = percentiles(scene.reflex_rows, "fast_us")
    summary["slow_contact_interval_s"] = percentiles(scene.multifinger_rows, "sample_interval_s")
    summary["lp_us"] = percentiles([row for row in scene.multifinger_rows if row["solver_us"] is not None],
                                    "solver_us")
    save_json(scene.folder / "control_profile.json", summary)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    cfg = json.loads(SUITE.read_text())
    suite = json.loads((PROJECT / cfg["v2_reference"]).read_text())
    protocol, v2 = (json.loads(path.read_text()) for path in (CONFIG, OPTIONS))
    for method, scene in (("ours_v2", RoundWrench), ("ours_v3", RoundReflex)):
        options = {**protocol, "v2_options": v2, "v2_modules": STRATEGIES["v2"],
                   "multifinger": dict(allocation=suite["allocation"], wrench=suite["wrench"],
                                       method=method, reflex=cfg["reflex"],
                                       disturbance=suite["conditions"]["pulse_050"]["pulse"])}
        row = run_case(args.output / method, options, "apple", "adaptive", 170210,
                       scene_type=profiled(scene), on_scene=save_profile)
        save_json(args.output / method / "trial.json", row)


if __name__ == "__main__":
    main()
