"""Fine-tune the validated humanlike grasp without changing its files or physics."""

import argparse
import json
from pathlib import Path
from uuid import uuid4

import numpy as np

from grasp_humanlike import HumanlikeGrasp, metrics
from grasp_roll_v2 import DIGITS, HERE, OUT, PROBE, Grasp as V2Grasp, SceneBuilder, ease, write_rows
from refined_control import (OppositionGate, SupportTransfer, imbalance_open_rate,
                             choose_output_folder)

BASELINE = OUT / "humanlike_optimization"
ROOT = OUT / "humanlike_refinement"
CONFIG = HERE / "refined_config.json"


class RefinedGrasp(HumanlikeGrasp):
    def __init__(self, builder, plan, folder, config):
        self.opposition = OppositionGate(config["opposition_contact_n"],
                                         config["opposition_dwell_s"])
        self.table_transfer = SupportTransfer(config["table_support_confirm_n"],
                                              config["table_confirm_clearance_m"],
                                              config["table_confirm_dwell_s"],
                                              config["support_transfer_s"])
        self.opposition_time = None
        super().__init__(builder, plan, folder, config)
        self.progress[0] += config["preshape_thumb_progress"]
        self.progress[1:4] += config["preshape_other_progress"]
        self.pinky_spread = np.zeros(22)
        for joint in ("MCP_AA", "PIP", "DIP"):
            index = self.model.joint(f"wave_left_pinky_{joint}").id-7
            self.pinky_spread[index] = self.spread[index]

    def sample(self, phase):
        super().sample(phase)
        row = self.trace[-1]
        if phase == "PLACE":
            self.table_transfer.update(row["ball_table_normal_n"],
                                       row["ball_clearance_mm"]/1000, self.dt)
        row["table_support_transfer_fraction"] = self.table_transfer.fraction
        self.forces[-1]["table_support_transfer_fraction"] = self.table_transfer.fraction

    def wrap_hand(self):
        fraction = self.cfg["pinky_preopposition_fraction"]
        was_latched = self.opposition.latched
        opposed = self.opposition.update(self.normal[0], self.dt)
        if opposed and not was_latched:
            self.opposition_time = self.data.time
            reason = ("thumb contact sustained; pinky wrap enabled" if fraction < 1
                      else "thumb contact sustained; diagnostic event, pinky already wrapping")
            self.note("opposition", reason)
        pinky_before = self.progress[PROBE]
        super().wrap_hand()
        if not opposed:
            self.progress[PROBE] = pinky_before+fraction*(self.progress[PROBE]-pinky_before)
        if self.state == "WRAP":
            displacement = self.data.xpos[self.fruit, :2]-self.start_ball[:2]
            for i in range(5):
                opening = imbalance_open_rate(
                    displacement, self.contact_force_world[i],
                    self.cfg["refined_balance_deadband_m"],
                    self.cfg["refined_balance_gain"],
                    self.cfg["refined_balance_max_open_rate_rad_s"])
                self.progress[i] = max(-.30, self.progress[i]-opening*self.dt)
        if self.state == "PLACE" and self.table_transfer.fraction > 0:
            for i in range(5):
                load_fraction = min(1., self.filtered[i]/.35)
                self.progress[i] -= (self.cfg["transfer_open_rate_rad_s"]
                                     * self.table_transfer.fraction*load_fraction*self.dt)
                self.progress[i] = max(-.30, self.progress[i])
        age = self.data.time-self.wrap_start
        main_spread = self.spread-self.pinky_spread
        pinky_age = 0. if self.opposition_time is None else self.data.time-self.opposition_time
        pinky_fraction = fraction*ease(age/.75) + (1-fraction)*ease(pinky_age/.75)
        return (self.hand_pose(self.progress) + ease(age/.75)*main_spread
                + pinky_fraction*self.pinky_spread)

    def path(self, start, end, duration, hand, condition=None):
        if self.state == "PLACE":
            middle = end + np.array([0., 0., self.cfg["place_precontact_offset_m"]])
            V2Grasp.path(self, start, middle, self.cfg["place_high_duration_s"], hand, condition)
            return V2Grasp.path(self, middle, end, self.cfg["place_low_duration_s"], hand, condition)
        elif self.state == "RELEASE":
            duration *= self.cfg["release_time_multiplier"]
        return super().path(start, end, duration, hand, condition)

    def tick(self, hand, offset=None):
        if offset is not None:
            ramp = ease(self.data.time/1.8) if self.state == "APPROACH" else 1.
            offset = offset + ramp*np.asarray(self.cfg["wrist_alignment_bias_m"])
        return super().tick(hand, offset)

    def await_event(self, timeout, dwell, hand, condition, reason):
        if self.state == "WRAP":
            timeout *= self.cfg["wrap_timeout_multiplier"]
        return super().await_event(timeout, dwell, hand, condition, reason)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT)
    parser.add_argument("--baseline", type=Path, default=BASELINE)
    parser.add_argument("--config", type=Path, default=CONFIG)
    parser.add_argument("--simulate-only", action="store_true")
    parser.add_argument("--render-only", action="store_true")
    args = parser.parse_args()
    cfg = json.loads(args.config.read_text())
    selected = choose_output_folder(args.output, args.render_only, uuid4().hex[:12])
    if selected != args.output:
        print(f"Existing results preserved; new run: {selected}", flush=True)
        args.output = selected
    args.output.mkdir(parents=True, exist_ok=True)
    if not args.render_only:
        builder = SceneBuilder()
        plan = {key: np.asarray(value) for key, value in
                json.loads((HERE/"grasp_plan.json").read_text()).items()}
        grasp = RefinedGrasp(builder, plan, args.output, cfg)
        try:
            grasp.execute()
        except RuntimeError as exc:
            grasp.note("failure", str(exc))
        for name, rows in (("grasp_events", grasp.events), ("grasp_trajectory", grasp.trace),
                           ("grasp_contact_force", grasp.forces), ("grasp_contact_pairs", grasp.contacts)):
            write_rows(args.output/(name+".csv"), rows)
    result = metrics(args.output)
    (args.output/"basic_metrics.json").write_text(json.dumps(result, indent=2)+"\n")
    if result["complete"]:
        from refined_analysis import write_analysis
        write_analysis(args.output, args.baseline, cfg)
    if not args.simulate_only and result["complete"]:
        from refined_video import render_video
        render_video(args.output, cfg)
    print(json.dumps(result, indent=2))
    return int(not result["complete"])


if __name__ == "__main__":
    raise SystemExit(main())
