"""Verify and rank V2 mango poses from the same RGB-D planning proxy."""

from time import perf_counter

import mujoco
import numpy as np

from adaptive_planner import _set_scratch, plan_adaptive
from continuous_sorting import APPROACH_PHASES
from single_scan_scene import write_json


def convex_ellipsoid_separation(vertices, center, rotation, axes, directions):
    """Return the best separating-plane lower bound on the gap, in meters."""
    directions = np.asarray(directions, dtype=float)
    lengths = np.linalg.norm(directions, axis=1)
    directions = directions[lengths > 1e-12] / lengths[lengths > 1e-12, None]
    projections = (np.asarray(vertices) - center) @ directions.T
    support = np.linalg.norm((directions @ rotation) * axes, axis=1)
    return float(np.max(np.maximum(projections.min(axis=0), -projections.max(axis=0)) - support))


def opposition_metrics(contacts, long_axis):
    """Measure opposition along thumb-to-finger chords and span on the fruit."""
    usable = {item["digit"]: item for item in contacts if item["reachable_on_proxy"]}
    thumb = usable.pop("thumb", None)
    offsets = []
    alignment = []
    if thumb is not None:
        thumb_normal = np.asarray(thumb["inward_normal"])
        for contact in usable.values():
            chord = np.asarray(contact["xyz_m"]) - thumb["xyz_m"]
            length = np.linalg.norm(chord)
            if length <= 1e-9:
                continue
            unit = chord / length
            inward = np.asarray(contact["inward_normal"])
            match = min(float(thumb_normal @ unit), float(-inward @ unit))
            if match >= .35 and thumb_normal @ inward <= -.35:
                offsets.append(float(chord[:2] @ long_axis))
                alignment.append(match)
    return dict(aligned_opposing_count=len(offsets),
                best_chord_alignment=max(alignment, default=0.),
                long_axis_opposing_span_m=max(offsets)-min(offsets) if len(offsets) >= 2 else 0.)


class MangoWrenchGeometry:
    """Use conservative palm certificates and contact mechanics for V2 candidates."""

    def plan_from_observation(self):
        started = perf_counter()
        self.geometry_replans = 0
        self.geometry_wall_s = 0.
        self.geometry_palm_corrections = 0
        self.geometry_lowest_recovered_gap_m = None
        self.geometry_palm_model = None
        try:
            return plan_adaptive(self, self.measurement, self.episode.cloud, self.episode.adaptive["planner"],
                                 geometry_upgrade=self)
        except RuntimeError as exc:
            self.episode.evidence("ADAPTIVE_CANDIDATE_REJECTED", reason=str(exc))
            raise
        finally:
            self.geometry_planning_wall_s = perf_counter() - started

    def certified_palm_gap(self):
        """Use only the hand hull and RGB-D ellipsoid in scratch, in world coordinates."""
        model, data = self.planning_model, self.scratch
        if getattr(self, "geometry_palm_model", None) is not model:
            self.geometry_palm_hulls = {}
            for geom in self.palm_colliders:
                if model.geom_type[geom] != mujoco.mjtGeom.mjGEOM_MESH:
                    return -np.inf
                mesh = model.geom_dataid[geom]
                start = model.mesh_vertadr[mesh]
                end = start + model.mesh_vertnum[mesh]
                self.geometry_palm_hulls[geom] = np.asarray(model.mesh_vert[start:end], dtype=float)
            self.geometry_palm_model = model
        fruit = self.fruit_geom_ids[0]
        center = data.geom_xpos[fruit]
        rotation = data.geom_xmat[fruit].reshape(3, 3)
        axes = model.geom_size[fruit]
        clearances = []
        for geom, local_hull in self.geometry_palm_hulls.items():
            palm_rotation = data.geom_xmat[geom].reshape(3, 3)
            palm_center = data.geom_xpos[geom]
            hull = local_hull @ palm_rotation.T + palm_center
            directions = np.vstack((np.eye(3), rotation.T, palm_rotation.T, palm_center-center))
            clearances.append(convex_ellipsoid_separation(hull, center, rotation, axes, directions))
        return min(clearances, default=-np.inf)

    def runtime_palm_gap(self):
        gap = super().runtime_palm_gap()
        floor = self.cfg["min_runtime_palm_clearance_m"]
        if self.state in APPROACH_PHASES and gap < floor:
            # MuJoCo can return zero for disjoint mesh/ellipsoid pairs. The
            # independent lower bound must clear the original runtime floor.
            certified = self.certified_palm_gap()
            if certified >= floor:
                self.geometry_palm_corrections += 1
                previous = self.geometry_lowest_recovered_gap_m
                self.geometry_lowest_recovered_gap_m = certified if previous is None else min(previous, certified)
                return certified
        return gap

    def evaluate_wrench_geometry(self, row, surface, pre):
        started = perf_counter()
        try:
            self._evaluate_wrench_geometry(row, surface, pre)
        finally:
            self.geometry_wall_s += perf_counter() - started

    def _evaluate_wrench_geometry(self, row, surface, pre):
        metrics = opposition_metrics(row["contacts"], surface.direction)
        # Sample the combined closure pose. The base planner predicts one digit
        # at a time and checks the passage to grasp using the preshape.
        closed = np.array([item["synergy_contact_progress"] for item in row["contacts"]])
        spread = self.spread
        close_hand = self.hand_pose(closed) + spread
        closure_gap = np.inf
        for fraction in np.linspace(0., 1., 5):
            hand = self.hand_pose(pre) + fraction * (close_hand - self.hand_pose(pre))
            _set_scratch(self, self.grasp_arm, hand)
            closure_gap = min(closure_gap, self.certified_palm_gap())
        path_gap = row["path"].get("min_certified_palm_proxy_gap_m", closure_gap)
        palm_gap = min(closure_gap, path_gap)
        table_gap = row["path"].get("min_hand_table_gap_m", 0.)
        plan_palm_floor = self.cfg["min_runtime_palm_clearance_m"] + .0015
        table_floor = self.cfg["min_table_clearance_m"]
        reserved_shortfalls = [
            item["digit"]
            for item, margin in zip(row["preshape_gap_evidence"], self.adaptive_preshape_margin_m, strict=True)
            if margin >= .0015 and item["achieved_proxy_m"] < .008
        ]
        # The wrench feasibility and torque cases from the base score are
        # complemented by chord alignment, lever arm diversity and clearance.
        bonus = (1.4 * metrics["best_chord_alignment"]
                 + .22 * min(metrics["aligned_opposing_count"], 3)
                 + .6 * min(metrics["long_axis_opposing_span_m"] / .030, 1.)
                 + .14 * np.clip(1000 * (palm_gap - plan_palm_floor), -5., 6.))
        row["wrench_geometry"] = {**metrics, "score_bonus": float(bonus),
                                  "min_certified_combined_closure_palm_gap_m": float(closure_gap),
                                  "min_certified_palm_gap_m": float(palm_gap),
                                  "required_planning_palm_gap_m": plan_palm_floor,
                                  "required_planning_table_gap_m": table_floor,
                                  "reserved_preshape_shortfalls": reserved_shortfalls}
        row["score"] += float(bonus)
        if row["executable"] and palm_gap < plan_palm_floor:
            row["executable"] = False
            row["failure"] = "predicted palm clearance below planning margin"
        elif row["executable"] and table_gap < table_floor:
            row["executable"] = False
            row["failure"] = "predicted hand-to-table clearance below planning floor"
        elif row["executable"] and reserved_shortfalls:
            row["executable"] = False
            row["failure"] = "reserved preshape pads have insufficient clearance before tactile probe"

    def wrench_replan_variants(self, options):
        """Generate at most three neighbors in scratch while the hand is at standby."""
        if self.state != "TARGET_SELECT":
            return []
        self.geometry_replans += 1
        options_by_id = {name: (bias, angles, thumb) for name, bias, angles, thumb in options}
        variants = []
        for label, anchor, lift, delta_angle in (
                ("clearance_raise", "raised_opposition", .004, [0., 0., 0.]),
                ("clearance_roll", "calibrated_prior", .006, [6., 0., 0.]),
                ("clearance_center", "center_low_yaw", .005, [0., 0., 0.])):
            if anchor in options_by_id:
                bias, angles, thumb = options_by_id[anchor]
                variants.append((label, bias + [0., 0., lift],
                                 (np.asarray(angles) + delta_angle).tolist(), thumb))
        return variants

    def save(self, error):
        write_json(self.folder / "wrench_geometry.json", dict(
            physical_regrasp_count=0, first_attempt_success=not bool(error),
            pregrasp_replans=getattr(self, "geometry_replans", 0),
            extra_wall_s=getattr(self, "geometry_wall_s", 0.),
            planning_wall_s=getattr(self, "geometry_planning_wall_s", None),
            palm_clearance_corrections=getattr(self, "geometry_palm_corrections", 0),
            minimum_recovered_palm_clearance_m=getattr(self, "geometry_lowest_recovered_gap_m", None)))
        return super().save(error)
