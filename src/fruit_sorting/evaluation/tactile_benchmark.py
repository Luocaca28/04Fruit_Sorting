"""Independent evaluation of logged simulated fruit motion."""

import numpy as np


class TrialEvaluation:
    AIR_STATES = {"LIFT", "HOLD", "TRANSPORT"}

    def __init__(self, config, dt, initial_xy, move_xy):
        self.config, self.dt = config, dt
        self.initial_xy = np.asarray(initial_xy)
        self.move_xy = np.asarray(move_xy)
        self.move_direction = self.move_xy / np.linalg.norm(self.move_xy)
        self.hold_samples = 0
        self.low_samples = 0
        self.was_airborne = False
        self.releasing = False
        self.grasp_success = self.transport_success = self.dropped = self.success = False

    def update(self, phase, clearance, support, xy, speed=0.):
        c = self.config
        clear = clearance >= c["clearance_m"] and support < c["maximum_air_support_n"]
        # Recovery can interrupt a transport trajectory while the object is airborne.
        if phase in self.AIR_STATES:
            self.was_airborne |= (clearance >= c["drop_clearance_m"]
                                  and support < c["maximum_air_support_n"])
        if phase in {"RELEASE", "RETREAT"}:
            self.releasing = True
        if phase in self.AIR_STATES or (phase == "RECOVERY" and not self.releasing):
            low = self.was_airborne and clearance < c["drop_clearance_m"]
            self.low_samples = self.low_samples + 1 if low else 0
            self.dropped |= self.low_samples * self.dt >= c["drop_dwell_s"] - 1e-9
        if phase == "PLACE" and self.was_airborne and clearance < c["clearance_m"]:
            self.dropped |= speed >= c.get("placement_drop_speed_m_s", .12)
        if phase == "HOLD":
            self.hold_samples = self.hold_samples + 1 if clear else 0
            self.grasp_success |= (self.hold_samples - 1) * self.dt >= c["required_hold_s"] - 1e-9
        else:
            self.hold_samples = 0
        travelled = (np.asarray(xy) - self.initial_xy) @ self.move_direction
        if phase == "TRANSPORT" and clear and not self.dropped:
            self.transport_success |= self.grasp_success and travelled >= c["minimum_transport_m"]

    def finish(self, completed, clearance, speed, xy, supported, touching):
        c = self.config
        placement_error = np.linalg.norm(xy - (self.initial_xy + self.move_xy))
        self.success = bool(completed and self.grasp_success and self.transport_success and not self.dropped
                            and supported and not touching and abs(clearance) <= c["release_clearance_m"]
                            and speed <= c["release_speed_m_s"]
                            and placement_error <= c["release_position_tolerance_m"])
