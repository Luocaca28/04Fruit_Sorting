"""Run the paired protocol on the recovered RGB-D scanned-mango workbench."""

import numpy as np

from adaptive_grasp import AdaptiveBench
from day7_grasp import PROTOCOL, FixedGrasp
from grasp_roll_v2 import TRIGGER, ease, home_data, mujoco
from multifinger_scene import InstrumentedContacts
from day9_system import load


class MangoContacts(InstrumentedContacts):
    @property
    def multifinger_options(self):
        return self.episode.multifinger_options

    def initialize_feedback(self):
        self.fruit_geom_ids = self.episode.fruit_geom_ids[self.fruit]
        super().initialize_feedback()

    def wrap_hand(self):
        # Reconstruct reference at the input of the inherited per-pad controller.
        if self.episode.method != "baseline":
            nominal = self.cfg["nominal_normal_n"]
            override = getattr(self, "adaptive_targets", None)
            if override is not None and self.state in {"LIFT", "HOLD", "TRANSPORT"}:
                nominal = override
            if self.state == "PLACE":
                nominal = np.maximum(nominal, self.placement_force_floor())
            age = np.where(np.isfinite(self.first), np.maximum(0., self.data.time - self.first), 0.)
            target = np.array([TRIGGER + ease(t / .85) * (goal - TRIGGER)
                               for t, goal in zip(age, nominal)])
            if np.count_nonzero(self.normal > .02) < 3:
                target = np.minimum(target, .46)
            self.applied_targets = np.where(self.filtered >= .04, target, 0.)
        return super().wrap_hand()

    def save(self, error):
        self.save_multifinger()
        return super().save(error)


class MangoCollaborative:
    def wrap_hand(self):
        ctrl = self.multifinger
        if self.state not in {"WRAP", "GRASP_STABLE", "LIFT", "HOLD", "TRANSPORT", "PLACE"} or not hasattr(ctrl, "contact"):
            return super().wrap_hand()
        start = self.progress.copy()
        nominal, previous = self.cfg["nominal_normal_n"], self.adaptive_targets
        initial = previous if previous is not None else nominal
        acquire = self.state == "TRANSPORT"
        target = ctrl.command(self.data.time, initial, self.initial_weight, self.cfg["soft_force_n"],
                              acquire=acquire)
        if target is None:
            return super().wrap_hand()
        if ctrl.infeasible(self.data.time) and self.state in {"LIFT", "HOLD", "TRANSPORT"}:
            raise RuntimeError("Multifinger support infeasible; stop the arm at bounded targets")
        self.adaptive_targets = target
        self.cfg["nominal_normal_n"] = target
        try:
            super().wrap_hand()
        finally:
            self.adaptive_targets = previous
            self.cfg["nominal_normal_n"] = nominal
        if self.state in {"LIFT", "HOLD", "TRANSPORT"}:
            missing = (target <= 0.) | (self.normal < .04)
            self.progress[missing] = np.minimum(self.progress[missing], start[missing])
        cap = min(ctrl.config["common_pad_cap_n"], self.cfg["soft_force_n"])
        high = self.normal > cap
        self.progress[high] = np.maximum(-.30, np.minimum(self.progress[high], start[high] - .16 * self.dt))
        return self.hand_pose(self.progress) + ease((self.data.time - self.wrap_start) / .75) * self.spread


class MangoWrench:
    def seating_hand(self, hand, captured):
        if self.multifinger.targets is None:
            return super().seating_hand(hand, captured)
        return hand(1.)

    def wrap_hand(self):
        before = self.progress.copy()
        command = super().wrap_hand()
        if self.multifinger.targets is None:
            return command
        return self.limit_seating_load(before, command)


class MangoMultifingerBench(AdaptiveBench):
    def __init__(self, *args, method, options):
        self.method = method
        self.multifinger_options = options
        self.condition = {}
        self.protocol = load(PROTOCOL)
        super().__init__(*args)
        if options.get("model_condition"):
            from wrench_challenges import scale_grasp_contacts

            fruit_geoms = [geom for geoms in self.fruit_geom_ids.values() for geom in geoms]
            if scale_grasp_contacts(self.scene, self.model, fruit_geoms, self.pads, options["model_condition"]):
                self.model = mujoco.MjModel.from_xml_path(str(self.scene))
                self.data = home_data(self.model)

    def grasp_type(self, body):
        inherited = super().grasp_type(body)
        if self.method.startswith(("ours_v2", "v2_no_")):
            from wrench_grasp_scene import WrenchScene

            if self.method == "v2_no_geometry":
                class Grasp(MangoWrench, WrenchScene, MangoCollaborative, MangoContacts, inherited):
                    pass
            else:
                from wrench_mango_geometry import MangoWrenchGeometry

                class Grasp(MangoWrenchGeometry, MangoWrench, WrenchScene, MangoCollaborative, MangoContacts, inherited):
                    pass
        elif "wrench" in self.multifinger_options:
            from wrench_grasp_scene import WrenchDiagnostics

            if self.method == "ours_v1":
                class Grasp(WrenchDiagnostics, MangoCollaborative, MangoContacts, inherited):
                    pass
            else:
                class Grasp(WrenchDiagnostics, MangoContacts, inherited):
                    pass
        elif self.method == "baseline":
            class Grasp(MangoContacts, FixedGrasp, inherited):
                pass
        elif self.method == "ours_v1":
            class Grasp(MangoCollaborative, MangoContacts, inherited):
                pass
        else:
            class Grasp(MangoContacts, inherited):
                pass
        return Grasp
