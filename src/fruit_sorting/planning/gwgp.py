"""Rank RGB-D grasp candidates by capped contact-wrench capacity."""

from dataclasses import asdict, dataclass

import numpy as np
from scipy.optimize import linprog

from fruit_sorting.control.grasp_geometry import build_grasp_geometry


@dataclass(frozen=True)
class CandidateContact:
    digit: int
    position_world: tuple[float, float, float]
    normal_world: tuple[float, float, float]
    confidence: float
    remaining_closing_progress: float


@dataclass(frozen=True)
class GraspCandidate:
    candidate_id: str
    wrist_center_world_m: tuple[float, float, float]
    wrist_rotation_world: tuple[tuple[float, float, float], ...]
    approach_direction_world: tuple[float, float, float]
    pregrasp_joint_targets_rad: tuple[float, ...]
    contacts: tuple[CandidateContact, ...]
    palm_gap_m: float
    table_gap_m: float
    arm_margin_rad: float
    collision_free: bool
    joint_feasible: bool
    observation_uncertainty_m: float

    def to_dict(self):
        return asdict(self)


@dataclass(frozen=True)
class GraspQuality:
    safe: bool
    score: float | None = None
    nominal_feasible: bool = False
    support_capacity_n: float = 0.
    minimum_peak_n: float | None = None
    lateral_margin_n: float = 0.
    torque_margin_nm: float = 0.
    opposition: float = 0.
    rotation_index: float = 0.
    directional_margins: dict[str, float] | None = None


def _capacity(wrench, membership, caps, goal, direction):
    rays = wrench.shape[1]
    result = linprog(np.r_[np.zeros(rays), -1.],
                     A_eq=np.c_[wrench, -direction], b_eq=goal,
                     A_ub=np.c_[membership, np.zeros(5)], b_ub=caps,
                     bounds=(0., None), method="highs")
    return max(0., float(result.x[-1])) if result.success else 0.


def _peak(wrench, membership, caps, goal):
    rays = wrench.shape[1]
    result = linprog(np.r_[np.zeros(rays), 1.],
                     A_eq=np.c_[wrench, np.zeros(6)], b_eq=goal,
                     A_ub=np.vstack((np.c_[membership, np.zeros(5)], np.c_[membership, -np.ones(5)])),
                     b_ub=np.r_[caps, np.zeros(5)], bounds=(0., None), method="highs")
    return float(result.x[-1]) if result.success else None


def score_candidate(candidate, center_m, load_n, pad_limit_n, friction_prior, *,
                    palm_floor_m=.0075, table_floor_m=.005, moment_arm_m=.04):
    """Evaluate gravity and ten signed disturbances with capped unilateral contact rays.

    The planner uses a conservative friction prior and measured settled table
    load. Capacities describe a frozen contact hypothesis, before any tactile
    confirmation. They are not actuator torque or stability guarantees.
    """
    scalars = (load_n, pad_limit_n, friction_prior, moment_arm_m)
    if not np.isfinite(scalars).all() or min(scalars) <= 0.:
        raise ValueError("Expected positive finite load, cap, friction and moment arm")
    if (not candidate.collision_free or not candidate.joint_feasible
            or not np.isfinite([candidate.palm_gap_m, candidate.table_gap_m, candidate.arm_margin_rad]).all()
            or candidate.palm_gap_m < palm_floor_m or candidate.table_gap_m < table_floor_m
            or candidate.arm_margin_rad < 0.):
        return GraspQuality(False)
    contacts = candidate.contacts
    if len(contacts) < 2:
        return GraspQuality(True, -4.)
    geometry = build_grasp_geometry([p.position_world for p in contacts], [p.normal_world for p in contacts],
                                    [p.digit for p in contacts], center_m)
    confidence = np.clip([p.confidence for p in contacts], 0., 1.)
    room = np.clip((np.asarray([p.remaining_closing_progress for p in contacts]) + .035) / .13, .38, 1.)
    # The eight nonnegative rays use the V2 contact bases and force-to-wrench map.
    # Reduce traction and achievable normal load when a patch is poorly observed.
    angle = np.arange(8) * np.pi / 4.
    rays = np.empty((len(contacts), 3, len(angle)))
    rays[:, 0] = 1.
    mu = friction_prior * (.64 + .36 * confidence)
    rays[:, 1] = mu[:, None] * np.cos(angle)
    rays[:, 2] = mu[:, None] * np.sin(angle)
    scale = np.r_[np.full(3, load_n), np.full(3, load_n * moment_arm_m)]
    wrench = np.einsum("aci,cik->ack", geometry.matrix.reshape(6, -1, 3), rays)
    wrench = wrench.reshape(6, -1) / scale[:, None]
    membership = np.repeat(np.eye(5)[geometry.fingers].T, len(angle), axis=1)
    caps = np.zeros(5)
    np.maximum.at(caps, geometry.fingers, pad_limit_n * room * (.60 + .40 * confidence))
    basis = np.eye(6)
    goal = basis[2]
    support = load_n * _capacity(wrench, membership, caps, np.zeros(6), goal)
    peak = _peak(wrench, membership, caps, goal)
    axes = {"fx": 0, "fy": 1, "tx": 3, "ty": 4, "tz": 5}
    margins = {f"{name}_{label}": scale[i] * _capacity(wrench, membership, caps, goal, sign * basis[i])
               if peak is not None else 0.
               for name, i in axes.items() for label, sign in (("pos", 1.), ("neg", -1.))}
    lateral = min(margins[f"{name}_{s}"] for name in ("fx", "fy") for s in ("pos", "neg"))
    torque = min(margins[f"{name}_{s}"] for name in ("tx", "ty", "tz") for s in ("pos", "neg"))
    roll_pitch = min(margins[f"{name}_{s}"] for name in ("tx", "ty") for s in ("pos", "neg"))
    opposition = geometry.opposition
    rotation = geometry.rotation_index(moment_arm_m)
    vision_uncertainty = np.clip(candidate.observation_uncertainty_m / moment_arm_m, 0., 1.)
    score = (2.8 * min(support / load_n, 1.75) + .75 * opposition + .45 * min(rotation, 1.)
             + 1.5 * min(lateral / load_n, .7) + 1.25 * min(torque / (load_n * moment_arm_m), .55)
             + .65 * min(roll_pitch / (load_n * moment_arm_m), .55)
             + .75 * confidence.mean() + .16 * len(np.unique(geometry.fingers)) - vision_uncertainty
             - 1.2 * (peak / pad_limit_n if peak is not None else 1.5))
    return GraspQuality(True, float(score), peak is not None, support, peak, lateral, torque, opposition,
                        rotation, margins)
