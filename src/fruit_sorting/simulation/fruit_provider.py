"""MuJoCo ground-truth adapter for the initial simulated planner observation."""

from dataclasses import dataclass

import numpy as np

from fruit_sorting.perception.fruit_observation import FruitObservation


@dataclass
class GroundTruthFruitProvider:
    data: object
    fruit_body_id: int
    fruit_id: str
    fruit_type: str
    semi_axes_m: tuple[float, float, float]
    wrist_offset_m: tuple[float, float, float]
    wrist_quaternion_wxyz: tuple[float, float, float, float]

    def observe(self) -> FruitObservation:
        center = self.data.xpos[self.fruit_body_id].copy()
        return FruitObservation(self.fruit_id, self.fruit_type, center, 2. * np.asarray(self.semi_axes_m),
                                center + self.wrist_offset_m, self.wrist_quaternion_wxyz,
                                1., "world", float(self.data.time))
