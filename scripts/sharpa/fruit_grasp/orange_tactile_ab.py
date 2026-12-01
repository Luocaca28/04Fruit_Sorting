"""Run a headless paired comparison of the original grasp and a bilateral stop."""

import argparse
from contextlib import redirect_stdout
import csv
import json
from pathlib import Path
import random
import sys

import numpy as np

from fruit_sorting.planning.grasp_target import GraspTarget, position_target
from grasp_roll_v2 import DIGITS, OUT, mujoco, write_rows
from multifruit_grasp import MultiFruitScene, load_configuration, save_json


PROJECT = OUT.parents[2]
PROTOCOL = PROJECT / "configs/fruits/orange_tactile_ab.json"
STRATEGIES = ("baseline", "tactile")
CONTACT_PHASES = ("WRAP", "GRASP_STABLE", "LIFT", "HOLD")


class BilateralContact:
    def __init__(self, thresholds_n, dwell_s):
        self.thresholds_n = np.asarray(thresholds_n)
        self.dwell_s = dwell_s
        self.since_s = None

    def update(self, now_s, force_n):
        if not np.all(force_n > self.thresholds_n):
            self.since_s = None
            return False
        if self.since_s is None:
            self.since_s = now_s
        return now_s - self.since_s >= self.dwell_s - 1e-9


class TactileABScene(MultiFruitScene):
    def __init__(self, plan, folder, cfg, protocol, strategy, xy, observation):
        self.protocol = protocol
        self.strategy = strategy
        self.observation = observation
        self.tactile = protocol["tactile"]
        self.digits = (self.tactile["left_digit"], self.tactile["right_digit"])
        self.thresholds = np.array([self.tactile["left_threshold_n"], self.tactile["right_threshold_n"]])
        self.contact = BilateralContact(self.thresholds, self.tactile["dwell_s"])
        self.stable_contact_s = None
        self.stopped_s = None
        self.lift_s = None
        self.held_hand = None
        mode = "vision" if observation is not None else "ground_truth"
        super().__init__(plan, folder, cfg, protocol["fruit"], mode, xy)

    def get_target(self):
        if self.observation is None:
            self.observation = dict(valid=True, position_world_m=self.start_ball.tolist(),
                                    source=self.protocol["target_source"])
        center = position_target(self.observation, self.protocol["workspace_world_m"])
        save_json(self.folder / "target_input.json", self.observation)
        return GraspTarget(self.fruit_label, center, tuple(self.spec["axes_m"]), self.observation["source"])

    def sample(self, phase):
        try:
            super().sample(phase)
        finally:
            if getattr(self, "scene_ready", False):
                self.record_gripper()
        if phase in CONTACT_PHASES and self.stable_contact_s is None:
            row = self.trace[-1]
            forces = [row["left_touch_n"], row["right_touch_n"]]
            if self.contact.update(self.data.time, forces):
                self.stable_contact_s = float(self.data.time)
                self.note("bilateral_stable", "Both touch readings continuously exceeded thresholds")

    def record_gripper(self):
        row = self.trace[-1]
        left, right = self.digits
        tips = [self.data.site(f"wave_left_{digit}_fingertip").xpos for digit in self.digits]
        row.update(left_touch_n=row[f"touch_{left}_n"], right_touch_n=row[f"touch_{right}_n"],
                   aperture_tip_distance_m=float(np.linalg.norm(tips[0] - tips[1])))
        # Commands are 22 joint angle targets. Project onto the calibrated closing
        # directions only for compact plotting. The CSV also contains all targets.
        projection = self.plan["dirs"] @ (self.data.ctrl[7:] - self.plan["qf"])
        row["left_closure_projection_rad"] = float(projection[DIGITS.index(left)])
        row["right_closure_projection_rad"] = float(projection[DIGITS.index(right)])

    def stage(self, name, reason):
        if name == "LIFT":
            self.lift_s = float(self.data.time)
            if self.held_hand is not None:
                reason = "Bilateral dwell complete; follow the original lift with latched finger targets"
        super().stage(name, reason)

    def close_grasp(self):
        if self.strategy == "baseline":
            return super().close_grasp()

        self.probe_grasp()
        self.stage("WRAP", "Rate-limited closure until bilateral tactile dwell")
        self.wrap_start = self.data.time
        c = self.tactile
        for _ in range(round(c["wrap_timeout_s"] / self.dt)):
            row = self.trace[-1]
            contact_count = np.count_nonzero([row["left_touch_n"], row["right_touch_n"]] > self.thresholds)
            rate = c["one_side_closing_rate_s_inv"] if contact_count == 1 else c["unloaded_closing_rate_s_inv"]
            self.tick(super().wrap_hand(max_closing_rate=rate, max_progress=c["max_closure_progress"]))
            if self.stable_contact_s is not None:
                self.held_hand = self.data.ctrl[7:].copy()
                self.stopped_s = float(self.data.time)
                self.note("tightening_stopped", "Latched the 22 applied hand position targets")
                return
        raise RuntimeError("Closure timed out before stable bilateral touch")

    def wrap_hand(self):
        if self.held_hand is not None:
            return self.held_hand
        return super().wrap_hand()

    def tick(self, hand, offset=None):
        return super().tick(hand, offset, hold_hand=self.held_hand is not None)

    def after_lift(self):
        if self.held_hand is not None:
            return super().after_lift("Fixed wrist and latched finger position targets")
        return super().after_lift()

    def check_hold(self):
        # Both policies use the same fruit clearance and support checks. The
        # inherited sustained pad-loss, slip and collision guards still apply.
        super().check_hold(require_all_fingers=False)

    def execute(self):
        self.approach()
        self.preshape()
        self.close_grasp()
        self.lift_and_hold(self.travel_offsets()[0])


def save_trace(grasp, folder):
    initial_z = grasp.start_ball[2]
    joint_fields = [key for key in grasp.trace[0] if key.startswith(("ctrl_", "qpos_")) and "wave_left_" in key]
    fields = ["time_s", "phase", "left_touch_n", "right_touch_n",
              "left_closure_projection_rad", "right_closure_projection_rad", "aperture_tip_distance_m",
              "ball_m_z", "fruit_height_relative_m", "ball_clearance_mm", "ball_table_normal_n",
              "tip_count", *joint_fields]
    rows = [{**{key: row[key] for key in fields if key != "fruit_height_relative_m"},
             "fruit_height_relative_m": float(row["ball_m_z"] - initial_z)} for row in grasp.trace]
    write_rows(folder / "trajectory.csv", rows)
    write_rows(folder / "events.csv", grasp.events)
    return rows


def continuous_hold(rows, dt, success):
    longest = consecutive = 0
    for row in rows:
        qualifies = (row["phase"] == "HOLD" and row["ball_clearance_mm"] > success["min_clearance_mm"]
                     and row["ball_table_normal_n"] < success["max_table_support_n"])
        consecutive = consecutive + 1 if qualifies else 0
        longest = max(longest, consecutive)
    # The first qualifying sample only timestamps the start of the verified interval.
    return round(max(0, longest - 1) * dt, 9)


def run_case(folder, protocol, position, strategy, vision_path=None, pregrasp_only=False):
    folder.mkdir()
    random.seed(protocol["seed"])
    np.random.seed(protocol["seed"])
    cfg, plan = load_configuration()
    xy = plan["center"][:2].copy()
    xy["xy".index(protocol["axis_world"])] += protocol["positions"][position]
    grasp = None
    error = ""
    phase = "TARGET_VALIDATION"
    with (folder / "simulation.log").open("x", encoding="utf-8") as log, redirect_stdout(log):
        try:
            observation = None
            if vision_path is not None:
                observation = json.loads(vision_path.read_text(encoding="utf-8"))
                position_target(observation, protocol["workspace_world_m"])
                if observation["source"] != "vision":
                    raise ValueError("A vision target file must declare source vision")
            phase = "SCENE_SETUP"
            grasp = TactileABScene(plan, folder, cfg, protocol, strategy, xy, observation)
            save_json(folder / "scene_geometry.json", grasp.scene_info)
            if pregrasp_only:
                grasp.approach()
                error_m = float(np.linalg.norm(grasp.data.site_xpos[grasp.wrist] - grasp.ik.origin - grasp.hover))
                save_json(folder / "pregrasp.json", dict(error_m=error_m, time_s=grasp.data.time,
                                                        target_world_m=(grasp.ik.origin + grasp.hover).tolist(),
                                                        measured_world_m=grasp.data.site_xpos[grasp.wrist].tolist()))
                if error_m > protocol["pregrasp_tolerance_m"]:
                    raise RuntimeError("Wrist did not reach the configured pregrasp tolerance")
                grasp.note("pregrasp_reached", f"Wrist position error {error_m:.6f} m")
            else:
                grasp.execute()
        except (OSError, RuntimeError, ValueError) as exc:
            error = str(exc)
            if grasp is None:
                print(f"0.000 {phase} failure {error}", flush=True)
            else:
                phase = grasp.state
                grasp.note("failure", error)

    rows = [] if grasp is None else save_trace(grasp, folder)
    hold_s = 0. if grasp is None else continuous_hold(rows, grasp.dt, protocol["success"])
    if not error and not pregrasp_only and hold_s < protocol["success"]["min_hold_s"]:
        phase, error = "HOLD", "Insufficient continuous fruit clearance without table support"
    summary = dict(position=position, strategy=strategy, success=not error, hold_s=hold_s,
                   left_peak_n=max((r["left_touch_n"] for r in rows), default=None),
                   right_peak_n=max((r["right_touch_n"] for r in rows), default=None),
                   failure_phase=phase if error else "", failure_reason=error)
    events = dict(bilateral_stable_s=None, tightening_stopped_s=None, lift_started_s=None,
                  samples=len(rows), timestep_s=None, initial_fruit_world_m=None,
                  lift_offset_m=None)
    if grasp is not None:
        events.update(bilateral_stable_s=grasp.stable_contact_s, tightening_stopped_s=grasp.stopped_s,
                      lift_started_s=grasp.lift_s, timestep_s=float(grasp.dt),
                      initial_fruit_world_m=grasp.start_ball.tolist(), lift_offset_m=grasp.travel_offsets()[0].tolist())
    save_json(folder / "summary.json", {**summary, **events})
    print(json.dumps({**summary, **events}, ensure_ascii=False), flush=True)
    return summary


def comparison_figure(output, protocol):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D

    series = ("left_touch_n", "right_touch_n", "left_closure_projection_rad", "fruit_height_relative_m")
    c = protocol["tactile"]
    labels = (f"Left · {c['left_digit']} (N)", f"Right · {c['right_digit']} (N)",
              "Closure target\nprojection (rad)", "Fruit rise (mm)")
    fig, axes = plt.subplots(4, 1, sharex=True, figsize=(10, 8), layout="constrained")
    handles = []
    for strategy, name, color in zip(STRATEGIES, ("A · Baseline", "B · Tactile"), ("#245a9c", "#bc4a25")):
        folder = output / f"center_{strategy}"
        event = json.loads((folder / "summary.json").read_text(encoding="utf-8"))
        trace = folder / "trajectory.csv"
        handles.append(Line2D([], [], color=color, label=f"{name} ({'pass' if event['success'] else 'fail'})"))
        rows = []
        if trace.is_file():
            with trace.open(encoding="utf-8", newline="") as file:
                rows = list(csv.DictReader(file))
        times = [float(row["time_s"]) for row in rows]
        for idx, (ax, key, label) in enumerate(zip(axes, series, labels)):
            values = [float(row[key]) * (1000 if idx == 3 else 1) for row in rows]
            ax.plot(times, values, color=color, lw=1.25)
            if idx == 2:
                ax.plot(times, [float(row["right_closure_projection_rad"]) for row in rows],
                        color=color, lw=1.15, ls="--")
            ax.set_ylabel(label)
            ax.grid(alpha=.24)
            lift = event["lift_started_s"]
            stop = event["tightening_stopped_s"]
            if lift is not None:
                ax.axvline(lift, color=color, ls=":", lw=1.15)
            if stop is not None:
                ax.plot(stop, .96, marker="v", color=color, ms=5, transform=ax.get_xaxis_transform())
        if event["lift_started_s"] is not None:
            text = "B stop + lift" if event["tightening_stopped_s"] == event["lift_started_s"] else f"{name[0]} lift"
            axes[0].text(event["lift_started_s"], .85 if strategy == "baseline" else .64, text,
                         ha="left", color=color, fontsize=9, transform=axes[0].get_xaxis_transform())
    axes[0].axhline(c["left_threshold_n"], color="#666666", lw=.8, ls="--")
    axes[1].axhline(c["right_threshold_n"], color="#666666", lw=.8, ls="--")
    axes[2].legend(handles=[Line2D([], [], color="#444444", label="Left"),
                            Line2D([], [], color="#444444", ls="--", label="Right")], loc="upper left")
    axes[3].set_xlabel("Simulation time (s)")
    axes[0].legend(handles=handles, loc="upper left")
    fig.suptitle("Orange grasp at the center position")
    fig.savefig(output / "center_ab.png", dpi=180)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True, help="A fresh results directory")
    parser.add_argument("--strategy", choices=STRATEGIES, help="Run a single strategy instead of the paired batch")
    parser.add_argument("--position", choices=("center", "left", "right"), default="center")
    parser.add_argument("--vision-target", type=Path, help="JSON vision message in world-frame meters")
    parser.add_argument("--pregrasp-only", action="store_true")
    args = parser.parse_args()
    if (args.vision_target or args.pregrasp_only) and not args.strategy:
        parser.error("Use --strategy for individual target integration runs")
    protocol = json.loads(PROTOCOL.read_text(encoding="utf-8"))
    args.output.mkdir(parents=True, exist_ok=False)
    cfg, plan = load_configuration()
    save_json(args.output / "experiment_config.json", {
        **protocol, "target_source": "vision" if args.vision_target else protocol["target_source"],
        "controller_config": cfg, "reference_plan": {k: v.tolist() for k, v in plan.items()},
        "python": sys.version, "mujoco": mujoco.__version__, "numpy": np.__version__,
        "command": sys.argv, "protocol_path": str(PROTOCOL.relative_to(PROJECT)),
    })
    if args.strategy:
        result = run_case(args.output / f"{args.position}_{args.strategy}", protocol, args.position,
                          args.strategy, args.vision_target, args.pregrasp_only)
        return int(not result["success"])
    results = []
    for position in protocol["positions"]:
        for strategy in STRATEGIES:
            results.append(run_case(args.output / f"{position}_{strategy}", protocol, position, strategy))
    write_rows(args.output / "summary.csv", results)
    comparison_figure(args.output, protocol)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
