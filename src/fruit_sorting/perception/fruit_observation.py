"""Simulator-independent input to a fruit grasp planner."""

from dataclasses import dataclass, replace
from typing import Protocol

import numpy as np


def vector(values, length):
    array = np.asarray(values, dtype=float)
    if array.shape != (length,) or not np.isfinite(array).all():
        raise ValueError(f"Expected {length} finite values")
    return tuple(map(float, array))


def unit_quaternion(values):
    q = vector(values, 4)
    magnitude = np.linalg.norm(q)
    if not np.isclose(magnitude, 1., atol=1e-5, rtol=0.):
        raise ValueError("Expected a unit quaternion in wxyz order")
    return tuple(value / magnitude for value in q)


@dataclass(frozen=True)
class FruitObservation:
    fruit_id: str
    fruit_type: str
    position: tuple[float, float, float]
    size: tuple[float, float, float]
    grasp_position: tuple[float, float, float]
    grasp_quaternion: tuple[float, float, float, float]
    confidence: float
    frame_id: str
    timestamp: float

    def __post_init__(self):
        if not all(isinstance(value, str) and value.strip() for value in
                   (self.fruit_id, self.fruit_type, self.frame_id)):
            raise ValueError("Fruit and frame identifiers must be nonempty")
        for field in ("position", "size", "grasp_position"):
            object.__setattr__(self, field, vector(getattr(self, field), 3))
        object.__setattr__(self, "grasp_quaternion", unit_quaternion(self.grasp_quaternion))
        if (min(self.size) <= 0 or not 0 <= self.confidence <= 1
                or not np.isfinite(self.timestamp) or self.timestamp < 0):
            raise ValueError("Invalid size, confidence, or acquisition timestamp")


class FruitProvider(Protocol):
    def observe(self) -> FruitObservation: ...


@dataclass(frozen=True)
class FixedFruitProvider:
    """Adapter for an already assembled perception result."""

    observation: FruitObservation

    def observe(self) -> FruitObservation:
        return self.observation


@dataclass(frozen=True)
class FrameTransform:
    """Rigid transform from frame_id to world."""

    frame_id: str
    translation: tuple[float, float, float]
    rotation_wxyz: tuple[float, float, float, float]

    def __post_init__(self):
        object.__setattr__(self, "translation", vector(self.translation, 3))
        object.__setattr__(self, "rotation_wxyz", unit_quaternion(self.rotation_wxyz))

    def to_world(self, observation):
        if observation.frame_id != self.frame_id:
            raise ValueError(f"No {observation.frame_id} to world transform")
        w, *v = self.rotation_wxyz
        axes = np.asarray(v)

        def position_in_world(position):
            offset = 2. * np.cross(axes, position)
            return np.asarray(position) + w * offset + np.cross(axes, offset) + self.translation

        g, *direction = observation.grasp_quaternion
        grasp = (w * g - np.dot(axes, direction),
                 *(w * np.asarray(direction) + g * axes + np.cross(axes, direction)))
        return replace(observation, frame_id="world", position=position_in_world(observation.position),
                       grasp_position=position_in_world(observation.grasp_position), grasp_quaternion=grasp)
