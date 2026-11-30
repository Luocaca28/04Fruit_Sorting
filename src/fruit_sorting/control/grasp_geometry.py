"""World-frame point-contact grasp geometry around a declared reference point."""

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class GraspGeometry:
    positions: np.ndarray
    normals: np.ndarray
    fingers: np.ndarray
    center: np.ndarray
    bases: np.ndarray
    matrix: np.ndarray

    def normal_map(self):
        mapping = np.zeros((5, 3 * len(self.fingers)))
        mapping[self.fingers, np.arange(len(self.fingers)) * 3] = 1.
        return mapping

    def world_wrench(self, forces, contact_torques=None):
        forces = np.asarray(forces, dtype=float).reshape(-1, 3)
        if forces.shape != self.positions.shape or not np.isfinite(forces).all():
            raise ValueError("Expected one finite world-frame force per contact")
        moment = np.cross(self.positions - self.center, forces).sum(axis=0)
        if contact_torques is not None:
            moments = np.asarray(contact_torques, dtype=float)
            if moments.shape != forces.shape or not np.isfinite(moments).all():
                raise ValueError("Expected one finite world-frame torque per contact")
            moment += moments.sum(axis=0)
        return np.r_[forces.sum(axis=0), moment]

    @property
    def opposition(self):
        cross_finger = self.fingers[:, None] != self.fingers
        return float(np.max(-(self.normals @ self.normals.T)[cross_finger], initial=0.))

    def rotation_index(self, characteristic_length):
        """Smallest pure-moment singular value for unit local forces, without cone signs."""
        if len(self.fingers) < 2 or characteristic_length <= 0.:
            return 0.
        _, _, vectors = np.linalg.svd(self.matrix[:3], full_matrices=True)
        pure_moment = self.matrix[3:] @ vectors[3:].T / characteristic_length
        singular = np.linalg.svd(pure_moment, compute_uv=False)
        return float(singular[-1]) if len(singular) == 3 else 0.

    def friction_margin(self, local_forces, mu):
        loads = np.asarray(local_forces, dtype=float).reshape(-1, 3)
        return np.asarray(mu) * loads[:, 0] - np.linalg.norm(loads[:, 1:], axis=1)


def build_grasp_geometry(positions, normals, fingers, center):
    points, directions, reference = (np.asarray(values, dtype=float) for values in (positions, normals, center))
    digits = np.asarray(fingers)
    points, directions = points.reshape(-1, 3), directions.reshape(-1, 3)
    if (points.shape != directions.shape or reference.shape != (3,) or digits.shape != (len(points),)
            or not all(np.isfinite(value).all() for value in (points, directions, reference, digits))
            or np.any(digits != np.floor(digits)) or np.any((digits < 0) | (digits >= 5))):
        raise ValueError("Invalid grasp geometry")
    lengths = np.linalg.norm(directions, axis=1)
    if np.any(lengths < 1e-6):
        raise ValueError("Contact normals must have a direction")
    normal = directions / lengths[:, None]
    axis = np.eye(3)[np.argmin(np.abs(normal), axis=1)]
    tangent = np.cross(axis, normal)
    tangent /= np.linalg.norm(tangent, axis=1)[:, None]
    bitangent = np.cross(normal, tangent)
    bases = np.stack((normal, tangent, bitangent), axis=2)
    local_axes = bases.transpose(0, 2, 1)
    moments = np.cross((points - reference)[:, None, :], local_axes)
    matrix = np.vstack((local_axes.reshape(-1, 3).T, moments.reshape(-1, 3).T))
    return GraspGeometry(points, normal, digits.astype(int), reference, bases, matrix)
