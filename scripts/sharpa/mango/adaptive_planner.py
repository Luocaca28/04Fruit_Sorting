"""Generate RGB-D-conditioned five-finger grasps in a scratch workcell.

The only target model used for planning is a visible-surface-derived ellipsoid.
Its lower side is unobserved. Width stations and local visible surface evidence
shape candidate generation and rank the ellipsoid's predicted contact patches.
Simulation dynamics and offline scoring retain the original geometry.
"""
from dataclasses import dataclass
from time import perf_counter

import mujoco
import numpy as np
from scipy.optimize import linprog
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation

from fruit_sorting.control.fruit_grasp import open_pose
from fruit_sorting.planning.grasp_target import GraspTarget
from single_scan_grasp import ScanGrasp
from single_scan_scene import bin_centers, write_json
from grasp_approach_scene import geom_bottom
from grasp_roll_v2 import DIGITS, WristIK, home_data


PRESHAPE_GAPS_M = np.array([.016, .008, .008, .008, .006])


@dataclass
class ObservedSurface:
    center: np.ndarray
    direction: np.ndarray
    stations_m: np.ndarray
    width_m: np.ndarray
    midline_m: np.ndarray
    preferred_s_m: float
    points: np.ndarray
    normals: np.ndarray
    roughness_m: np.ndarray
    concavity_m: np.ndarray
    risk: np.ndarray
    index: cKDTree


def surface_profile(observation, cloud):
    points = np.asarray(cloud, dtype=float)
    if points.ndim != 2 or points.shape[1] != 3 or len(points) < 250 or not np.isfinite(points).all():
        raise RuntimeError("D requires at least 250 finite points from the selected RGB-D component")
    center = np.asarray(observation["center_world_m"], dtype=float)
    major = np.array(observation["long_axis_world_xy"], dtype=float)
    major /= np.linalg.norm(major)
    lateral = np.array([-major[1], major[0]])
    length = observation["long_axis_m"]
    coordinates = (points[:, :2] - center[:2]) @ np.column_stack((major, lateral))
    stations = np.linspace(-.44 * length, .44 * length, 11)
    widths, midline = [], []
    for u in stations:
        section = coordinates[np.abs(coordinates[:, 0] - u) < .07 * length, 1]
        if len(section) < 10:
            low, high = 0., 0.
        else:
            low, high = np.quantile(section, [.025, .975])
        widths.append(high - low)
        midline.append((low + high) / 2)
    widths, midline = np.array(widths), np.array(midline)
    central = np.abs(stations) <= .22 * length
    preferred = stations[central][np.argmax((widths - .18 * np.abs(stations))[central])]

    index = cKDTree(points)
    distance, neighbors = index.query(points, k=19)
    neighborhoods = points[neighbors]
    centered = neighborhoods - neighborhoods.mean(axis=1, keepdims=True)
    covariance = np.einsum("nki,nkj->nij", centered, centered) / centered.shape[1]
    eigenvalues, eigenvectors = np.linalg.eigh(covariance)
    normals = eigenvectors[:, :, 0]
    normals[normals[:, 2] < 0] *= -1
    roughness = np.sqrt(np.maximum(0., eigenvalues[:, 0]))
    concavity = np.einsum("ni,ni->n", neighborhoods.mean(axis=1) - points, normals)
    risk = ((roughness > .00075) | (concavity > .0012) | (distance[:, -1] > .007)
            | (eigenvalues[:, 0] > .12 * np.maximum(eigenvalues[:, 1], 1e-12)))
    return ObservedSurface(center, major, stations, widths, midline, float(preferred), points,
                           normals, roughness, concavity, risk, index)


def _support_matrix(contacts, normals, mu):
    angles = np.arange(8) * np.pi / 4
    ridges = []
    for offset, inward in zip(contacts, normals, strict=True):
        reference = np.eye(3)[np.argmin(np.abs(inward))]
        axis = np.cross(inward, reference)
        axis /= np.linalg.norm(axis)
        tangent = np.cross(inward, axis)
        force = inward + mu * (np.cos(angles)[:, None] * axis + np.sin(angles)[:, None] * tangent)
        ridges.append(np.column_stack((force, 25 * np.cross(offset, force))))
    return np.vstack(ridges).T, np.repeat(np.eye(len(contacts)), len(angles), axis=1)


def wrench_metrics(contacts, normals, mu, limit, weight, torque):
    """Static point-contact test with inscribed cones and a cap on each pad's normal."""
    if len(contacts) < 2:
        return dict(upward_capacity_n=0., weighted_support_possible=False, supports_disturbance_cases=0,
                    estimated_peak_share=None, estimated_loads_n=None)
    matrix, membership = _support_matrix(contacts, normals, mu)
    caps = np.full(len(contacts), limit)
    n = matrix.shape[1]
    # Maximize vertical force with horizontal force and the three moments balanced.
    maximum = linprog(-matrix[2], A_eq=matrix[[0, 1, 3, 4, 5]], b_eq=np.zeros(5),
                      A_ub=membership, b_ub=caps, bounds=(0, None), method="highs")
    capacity = max(0., -float(maximum.fun)) if maximum.success else 0.

    # Penalizing maximum pad load estimates concentration without equating all five fingers.
    constraints = np.vstack((np.c_[membership, np.zeros(len(contacts))],
                             np.c_[membership, -np.ones(len(contacts))]))
    eq = np.c_[matrix, np.zeros(6)]
    objective = np.r_[np.full(n, .12), 1.]
    baseline = np.array([0., 0., weight, 0., 0., 0.])
    proposed = linprog(objective, A_eq=eq, b_eq=baseline, A_ub=constraints,
                       b_ub=np.r_[caps, np.zeros(len(contacts))], bounds=(0, None), method="highs")
    loads = membership @ proposed.x[:-1] if proposed.success else None
    robust = 0
    for moment in ([torque, 0, 0], [-torque, 0, 0], [0, torque, 0], [0, -torque, 0]):
        required = baseline.copy()
        required[3:] = np.array(moment)*25
        feasible = linprog(np.ones(n), A_eq=matrix, b_eq=required, A_ub=membership,
                           b_ub=caps, bounds=(0, None), method="highs")
        robust += int(feasible.success)
    return dict(upward_capacity_n=capacity, weighted_support_possible=bool(proposed.success),
                supports_disturbance_cases=robust,
                estimated_peak_share=float(loads.max()/loads.sum()) if loads is not None and loads.sum() > 0 else None,
                estimated_loads_n=loads.tolist() if loads is not None else None)


def _set_scratch(grasp, arm, hand, body_offset=None):
    data = grasp.scratch
    data.qpos[:7] = arm
    data.qpos[7:29] = np.clip(hand, grasp.command_lo, grasp.hi[7:])
    data.qpos[grasp.adaptive_fruit_address:grasp.adaptive_fruit_address+7] = grasp.adaptive_proxy_pose
    if body_offset is not None:
        data.qpos[grasp.adaptive_fruit_address:grasp.adaptive_fruit_address+3] += body_offset
    mujoco.mj_kinematics(grasp.planning_model, data)
    mujoco.mj_comPos(grasp.planning_model, data)


def adaptive_preshape(grasp, radius):
    """Leave extra clearance for the central fingers over a thin, elongated fruit."""
    extra = grasp.adaptive_preshape_margin_m
    if not np.any(extra):
        return ScanGrasp.select_preshape(grasp, radius)

    model, data = grasp.planning_model, grasp.scratch
    original = grasp.original_progress
    progress = original.copy()
    margins = PRESHAPE_GAPS_M + extra
    for index, pad in enumerate(grasp.pad_ids):
        # The tactile feedback progression is already bounded to [-.30, .24].
        # The thin-fruit search may reserve the full opening side of that range.
        values = np.linspace(-.30, .12, 85)
        errors = []
        for value in values:
            proposed = progress.copy()
            proposed[index] = value
            _set_scratch(grasp, grasp.grasp_arm, grasp.hand_pose(proposed))
            gap = mujoco.mj_geomDistance(model, data, pad, grasp.ball, .30, None)
            errors.append(abs(gap-margins[index]) + .002 * abs(original[index]-value))
        progress[index] = values[np.argmin(errors)]
    _set_scratch(grasp, grasp.grasp_arm, grasp.hand_pose(progress))
    regions = {}
    for digit, pad in zip(DIGITS, grasp.pad_ids, strict=True):
        pair = np.zeros(6)
        mujoco.mj_geomDistance(model, data, pad, grasp.ball, .30, pair)
        regions[digit] = (pair[3:] - grasp.grasp_center).tolist()
    return progress, regions


def _contact_predictions(grasp, pre, surface):
    results = []
    model, data = grasp.planning_model, grasp.scratch
    axes = np.asarray(grasp.target.axes_m)
    for i, (digit, pad) in enumerate(zip(DIGITS, grasp.pad_ids, strict=True)):
        best = None
        for fraction in np.linspace(pre[i], .24, 31):
            progress = pre.copy()
            progress[i] = fraction
            unbounded_pose = grasp.hand_pose(progress) + (grasp.spread if digit != "pinky" else 0.)
            _set_scratch(grasp, grasp.grasp_arm, unbounded_pose)
            pair = np.zeros(6)
            gap = mujoco.mj_geomDistance(model, data, pad, grasp.ball, .18, pair)
            if best is None or gap < best[0]:
                best = (gap, fraction, pair.copy(), unbounded_pose)
            if gap <= .00035:
                break
        gap, fraction, pair, unbounded_pose = best
        point = pair[3:]
        rotation = data.geom_xmat[grasp.ball].reshape(3, 3)
        normal = rotation @ ((rotation.T @ (point-surface.center)) / axes**2)
        normal /= max(np.linalg.norm(normal), 1e-9)
        distance, nearest = surface.index.query(point)
        support_visible = distance < .008
        agreement = float(np.dot(normal, surface.normals[nearest]))
        local_risk = bool(surface.risk[nearest]) if support_visible else None
        if support_visible and not local_risk and agreement >= .65:
            normal = .65 * normal + .35 * surface.normals[nearest]
            normal /= np.linalg.norm(normal)
        digit_joints = np.flatnonzero(abs(grasp.plan["dirs"][i]) > .08)
        residual = np.maximum(grasp.command_lo - unbounded_pose, unbounded_pose - grasp.hi[7:])
        clip_peak = float(np.maximum(residual[digit_joints], 0).max())
        travel = .24 - fraction
        results.append(dict(digit=digit, xyz_m=point.tolist(), inward_normal=(-normal).tolist(),
                            proxy_gap_m=float(gap), reachable_on_proxy=bool(gap < .004),
                            synergy_contact_progress=float(fraction), remaining_closing_progress=float(travel),
                            digit_limit_clip_rad=clip_peak, nearest_visible_xyz_m=surface.points[nearest].tolist(),
                            nearest_visible_distance_m=float(distance), visible_evidence=bool(support_visible),
                            visible_normal_agreement=agreement, visible_patch_risk=local_risk))
    return results


def _path_check(grasp, hover, progress, geometry_upgrade=None):
    # Open approach, staggered preshape, lift, carry, lower. The estimated target
    # translates with the wrist for loaded segments; it does not use the live body's pose.
    lift, move, seat = grasp.travel_offsets()
    pre = grasp.hand_pose(progress)
    seed = grasp.data.ctrl[:7].copy()
    model, data = grasp.planning_model, grasp.scratch
    def closest_pose(u):
        return grasp.open_hand + grasp.shape_fraction(u) * (pre-grasp.open_hand)
    segments = (
        ("approach", grasp.start, hover, lambda _: grasp.open_hand, False),
        ("preshape", hover, np.zeros(3), closest_pose, False),
        ("lift", np.zeros(3), lift, lambda _: pre, True),
        ("transport", lift, lift+move, lambda _: pre, True),
        ("place", lift+move, seat+move, lambda _: pre, True),
    )
    margin = np.inf
    table = np.inf
    nonpad = np.inf
    palm = np.inf
    self_penetration = 0.
    stop = None
    count = 0
    for name, start, end, shape, carrying in segments:
        for u in np.linspace(0.07, 1., 8):
            offset = start + u*(end-start)
            try:
                seed = grasp.ik.solve(offset, seed)
            except RuntimeError as exc:
                return dict(passed=False, failure=f"{name}: {exc}", checked_waypoints=count)
            _set_scratch(grasp, seed, shape(u), offset if carrying else None)
            count += 1
            margin = min(margin, float(np.min(np.minimum(seed-grasp.lo[:7], grasp.hi[:7]-seed))))
            table = min(table, min(geom_bottom(model, data, int(geom)) for geom in grasp.hand_colliders)-grasp.top)
            # A positive clearance comes from the proxy, not the archived truth mesh.
            nonpad = min(nonpad, min(grasp.pose_gaps(data, grasp.adaptive_nonpad)))
            if geometry_upgrade is not None:
                checked_at = perf_counter()
                palm = min(palm, geometry_upgrade.certified_palm_gap())
                geometry_upgrade.geometry_wall_s += perf_counter() - checked_at
            mujoco.mj_collision(model, data)
            for pair in data.contact:
                a, b = map(int, pair.geom)
                if grasp.hand[a] and grasp.hand[b]:
                    self_penetration = max(self_penetration, -float(pair.dist))
                forbidden = (grasp.arm[a] or grasp.arm[b]
                             or (grasp.hand[a] and b in grasp.adaptive_unsafe)
                             or (grasp.hand[b] and a in grasp.adaptive_unsafe))
                if forbidden and pair.dist < -.0005:
                    stop = f"{name}: {model.geom(a).name}/{model.geom(b).name}"
                    break
            if stop:
                break
        if stop:
            break
    # Sampled geometry checks reject arm/workcell collisions. A small nonpad
    # clearance is ranked and retained for the on-contact live safety gates.
    result = dict(passed=bool(not stop and table >= -.0005 and nonpad >= -.0015),
                  failure=stop or ("hand intersects table" if table < -.0005 else
                                   "nonpad intersects RGB-D proxy" if nonpad < -.0015 else None),
                  min_arm_joint_margin_rad=float(margin), min_hand_table_gap_m=float(table),
                  min_nonpad_proxy_gap_m=float(nonpad), max_hand_self_penetration_m=self_penetration,
                  checked_waypoints=count)
    if geometry_upgrade is not None:
        result["min_certified_palm_proxy_gap_m"] = float(palm)
    return result


def _prepare(grasp, observation, surface):
    dimensions = [observation[k] for k in ("long_axis_m", "short_axis_m", "thickness_m")]
    axes = tuple(.5 * np.array(dimensions))
    grasp.target = GraspTarget("unknown_cultivar", tuple(surface.center), axes, "fixed-camera RGB-D")
    heading = float(np.arctan2(*surface.direction[::-1]))
    quat = [np.cos(heading/2), 0., 0., np.sin(heading/2)]
    grasp.planning_model = grasp.make_planning_model(surface.center, axes, quat)
    grasp.scratch = home_data(grasp.planning_model)
    grasp.adaptive_fruit_address = grasp.planning_model.jnt_qposadr[
        grasp.planning_model.body_jntadr[grasp.fruit]]
    grasp.adaptive_proxy_pose = np.r_[surface.center, quat]
    grasp.adaptive_nonpad = [int(i) for i in grasp.hand_colliders if int(i) not in grasp.pad_index]
    grasp.adaptive_unsafe = {grasp.table, *grasp.bin_geoms, *grasp.episode.colliders.values()} - {grasp.ball}
    grasp.destination = bin_centers(grasp.experiment)[grasp.decision["bin"]]
    grasp.move = np.r_[grasp.destination - surface.center[:2], 0.]
    grasp.open_hand = open_pose(axes)
    grasp.grasp_center = surface.center.copy()
    gain = .90 + 65.*max(0., observation["short_axis_m"]-.067)
    directions = grasp.reference_plan["dirs"].copy()
    directions[0, grasp.model.joint("wave_left_thumb_MCP_FE").id-7] = gain
    grasp.plan = {**grasp.reference_plan, "dirs": directions, "qf": grasp.reference_plan["qf"].copy()}
    slenderness = observation["long_axis_m"] / observation["short_axis_m"]
    slender = np.clip((slenderness-1.55)/.45, 0., 1.)
    thin = np.clip((.058-observation["thickness_m"])/.010, 0., 1.)
    grasp.adaptive_preshape_margin_m = thin * slender * np.array([0., .003, .006, .003, 0.])
    mount = np.array([0., 0., grasp.cfg["robot_mount_top_m"]])
    base = WristIK(grasp.planning_model, grasp.wrist, grasp.reference_plan["arm"])
    return base.rotation, base.origin - grasp.reference_plan["center"] - mount


def _prior_variants(grasp, surface, settings):
    # Measure the pad opposition direction in the calibrated hand coordinates.
    _set_scratch(grasp, grasp.reference_plan["arm"], grasp.hand_pose(grasp.original_progress))
    tips = grasp.scratch.geom_xpos[grasp.pad_ids]
    opposition = (tips[3:5].mean(axis=0)-tips[0])[:2]
    lateral = np.array([-surface.direction[1], surface.direction[0]])
    if np.dot(opposition, lateral) < 0:
        lateral *= -1
    relative = np.rad2deg(np.arctan2(opposition[0]*lateral[1]-opposition[1]*lateral[0],
                                    opposition@lateral))
    yaw = float(np.clip(relative, -settings["max_yaw_delta_deg"], settings["max_yaw_delta_deg"]))
    u = surface.preferred_s_m
    mid = float(np.interp(u, surface.stations_m, surface.midline_m))
    bias = np.r_[u*surface.direction+mid*np.array([-surface.direction[1], surface.direction[0]]), 0.]
    offset = np.r_[surface.direction*.009, 0.]
    base = np.array([0., 0., .001])
    thin_raise = float(np.clip((.061-2*grasp.target.axes_m[2])*.40, 0., .006))
    return [
        ("calibrated_prior", base, [0., 0., 0.], 0.),
        ("local_center", base+bias+[0, 0, thin_raise], [0., 0., .40*yaw], -.025),
        ("short_axis", base+bias+[0, 0, thin_raise], [0., -5., yaw], -.040),
        ("forward_shoulder", base+bias+offset+[0, 0, thin_raise], [-4., 3., yaw+8], -.065),
        ("rear_shoulder", base+bias-offset+[0, 0, thin_raise], [4., -3., yaw-8], .035),
        ("raised_opposition", base+.50*bias+[0, 0, max(.004, thin_raise)], [6., 1., .5*yaw-8], -.055),
        ("center_low_yaw", base+[0, 0, thin_raise], [0., 0., -.32*yaw-6], .015),
    ]


def _apply_pose(grasp, rot0, lever, bias, angles, thumb):
    rotation = Rotation.from_euler("xyz", angles, degrees=True).as_matrix()
    reference = grasp.reference_plan
    grasp.plan["qf"] = reference["qf"].copy()
    thumb_cmc = grasp.model.joint("wave_left_thumb_CMC_FE").id - 7
    grasp.plan["qf"][thumb_cmc] += thumb
    planner = WristIK(grasp.planning_model, grasp.wrist, reference["arm"])
    planner.rotation = rotation @ rot0
    offset = grasp.grasp_center + rotation @ lever + bias - planner.origin
    grasp.grasp_arm = planner.solve(offset, reference["arm"])
    grasp.ik = WristIK(grasp.planning_model, grasp.wrist, grasp.grasp_arm)
    grasp.start = grasp.data.site_xpos[grasp.wrist] - grasp.ik.origin
    grasp.release_hand = grasp.hand_pose(np.full(5, -.30)) + grasp.spread
    # Carry preflight moves the proxy in scratch. The inherited preshape and
    # feedback routines expect that same scratch body to be seated at infeed.
    _set_scratch(grasp, grasp.grasp_arm, grasp.hand_pose(grasp.original_progress))
    return grasp.ik.origin.copy(), grasp.ik.rotation.copy()


def _score(contacts, geometry, surface, grasp, settings, weight, bias, angles, prior):
    usable = [item for item in contacts if item["reachable_on_proxy"]]
    points = np.asarray([c["xyz_m"] for c in usable]).reshape(-1, 3)
    normals = np.asarray([c["inward_normal"] for c in usable]).reshape(-1, 3)
    wrench = wrench_metrics(points-surface.center, normals, settings["friction_mu"],
                            grasp.cfg["soft_force_n"], weight, settings["disturbance_nm"])
    thumb = next((c for c in usable if c["digit"] == "thumb"), None)
    opposition = (sorted([-float(np.dot(thumb["inward_normal"], c["inward_normal"]))
                          for c in usable if c is not thumb], reverse=True) if thumb else [])
    opposite = sum(dot > .35 for dot in opposition)
    # A curved mango can distribute load asymmetrically; penalize dominance instead of equality.
    share = wrench["estimated_peak_share"]
    prior_fit = (.065 <= 2*grasp.target.axes_m[2] + .002 <= .071
                 and .058 <= 2*grasp.target.axes_m[1] <= .073
                 and 2*grasp.target.axes_m[0] < .102)
    nonpad_mm = 1000 * geometry.get("min_nonpad_proxy_gap_m", -.01)
    table_mm = 1000 * geometry.get("min_hand_table_gap_m", -.01)
    self_mm = 1000 * geometry.get("max_hand_self_penetration_m", 0.)
    # Nominal motion sweeps are kinematic samples. Require score headroom above
    # the live 6 mm palm guard and account for encoder/servo following error.
    clearance_penalty = .32 * max(0., 10.-table_mm) + .24 * max(0., 11.-nonpad_mm)
    self_contact_penalty = .18 * min(6., self_mm)
    score = (
        1.5 * len(usable) + .7 * min(opposite, 3) + 2.0 * min(wrench["upward_capacity_n"]/max(weight, .3), 1.8)
        + .21 * wrench["supports_disturbance_cases"] - 1.7 * max(0., (share or .62)-.40)
        + .35 * sum(c["visible_evidence"] and not c["visible_patch_risk"] for c in usable)
        - .32 * sum(c["visible_patch_risk"] is True for c in usable)
        - 2.0 * sum(min(c["digit_limit_clip_rad"], .2) for c in contacts)
        + np.clip(nonpad_mm, -3., 7.)*.13
        - .16 * float(np.linalg.norm(bias))*1000 / 10
        - .018 * float(np.linalg.norm(angles))
        - clearance_penalty - self_contact_penalty
        + (settings["calibrated_prior_weight"] if prior and prior_fit else 0.)
    )
    return dict(score=float(score), opposing_digit_count=opposite, best_opposition_cosine=opposition[0] if opposition else None,
                closure_possible_digit_count=len(usable), estimated_weight_n=weight,
                clearance_penalty=float(clearance_penalty), self_contact_penalty=float(self_contact_penalty), **wrench)


DEFAULTS = dict(max_yaw_delta_deg=32., calibrated_prior_weight=2.1, friction_mu=.68,
                disturbance_nm=.007, nominal_density_kg_m3=1050., max_candidates=7,
                preferred_candidate=None)


def plan_adaptive(grasp, observation, cloud, settings=None, *, geometry_upgrade=None):
    """Select a pose using observed geometry and the previously calibrated hand model."""
    start = perf_counter()
    settings = {**DEFAULTS, **(settings or {})}
    if grasp.initial_weight <= .3 or observation.get("status") != "ok":
        raise RuntimeError("D requires reliable RGB-D and settled initial support")
    surface = surface_profile(observation, cloud)
    rot0, lever = _prepare(grasp, observation, surface)
    np.savez_compressed(grasp.folder / "observed_surface.npz", points_world_m=surface.points,
                        normals_world=surface.normals, risk_mask=surface.risk,
                        roughness_m=surface.roughness_m, concavity_m=surface.concavity_m)
    # Equivalent ellipsoid mass is a visual estimation proxy, not a mass edit.
    weight = float(4*np.pi/3*np.prod(grasp.target.axes_m)*settings["nominal_density_kg_m3"]*9.81)
    options = _prior_variants(grasp, surface, settings)[:int(settings["max_candidates"])]
    extend = getattr(geometry_upgrade, "extend_candidates", None)
    if extend is not None:
        options.extend(extend(options, surface))
    initial_option_count = len(options)
    candidates = []
    for name, bias, angles, thumb in options:
        started = perf_counter()
        extra_wall_before = geometry_upgrade.geometry_wall_s if geometry_upgrade is not None else 0.
        row = dict(id=name, bias_m=bias.tolist(), rotation_delta_deg=angles,
                   thumb_cmc_bias_rad=thumb, executable=False, contacts=[], failure=None)
        try:
            origin, rotation = _apply_pose(grasp, rot0, lever, bias, angles, thumb)
            row.update(wrist_center_world_m=origin.tolist(), wrist_rotation_world=rotation.tolist(),
                       arm_qpos_rad=grasp.grasp_arm.tolist())
            pre, _ = adaptive_preshape(grasp, grasp.target.axes_m[1])
            row["preshape_progress"] = pre.tolist()
            row["preshape_hand_qpos_rad"] = np.clip(grasp.hand_pose(pre), grasp.command_lo, grasp.hi[7:]).tolist()
            _set_scratch(grasp, grasp.grasp_arm, grasp.hand_pose(pre))
            planned_gaps = grasp.pose_gaps(grasp.scratch, grasp.pad_ids)
            required_gaps = PRESHAPE_GAPS_M + grasp.adaptive_preshape_margin_m
            row["preshape_gap_evidence"] = [
                dict(digit=digit, goal_m=float(goal), achieved_proxy_m=float(gap),
                     unmet_goal_m=float(max(0., goal-gap)))
                for digit, goal, gap in zip(DIGITS, required_gaps, planned_gaps, strict=True)
            ]
            row["contacts"] = _contact_predictions(grasp, pre, surface)
            try:
                hover, hover_info = grasp.plan_hover()
                row["hover"] = hover_info
                geometry = _path_check(grasp, hover, pre, geometry_upgrade)
            except RuntimeError as exc:
                geometry = dict(passed=False, failure=str(exc), checked_waypoints=0)
            row["path"] = geometry
            quality = _score(row["contacts"], geometry, surface, grasp, settings, weight,
                             bias, angles, name == "calibrated_prior")
            row.update(quality)
            row["executable"] = bool(geometry["passed"] and quality["closure_possible_digit_count"] == len(DIGITS)
                                     and quality["opposing_digit_count"] >= 1)
            row["failure"] = (geometry["failure"] if not geometry["passed"] else
                              "insufficient predicted opposition or five-pad reach" if not row["executable"] else None)
            if geometry_upgrade is not None:
                geometry_upgrade.evaluate_wrench_geometry(row, surface, pre)
        except RuntimeError as exc:
            row["failure"] = str(exc)
        row["evaluation_s"] = perf_counter()-started
        candidates.append(row)
        if geometry_upgrade is not None and len(candidates) > initial_option_count:
            geometry_upgrade.geometry_wall_s = extra_wall_before + row["evaluation_s"]
        if (geometry_upgrade is not None and len(candidates) == initial_option_count
                and not settings["preferred_candidate"] and not any(item["executable"] for item in candidates)):
            options.extend(geometry_upgrade.wrench_replan_variants(options))
    executable = [i for i, row in enumerate(candidates) if row["executable"]]
    preferred = settings["preferred_candidate"]
    if preferred:
        executable = [i for i in executable if candidates[i]["id"] == preferred]
    selected = max(executable, key=lambda i: candidates[i]["score"], default=None)
    report = dict(source="selected target's calibrated RGB-D component, visible surface only",
                  proxy="ellipsoid with unobserved lower side; observed contour stations and patch risk inform pose ranking",
                  center_world_m=surface.center.tolist(), direction_world_xy=surface.direction.tolist(),
                  dimensions_m=[2*v for v in grasp.target.axes_m], width_stations_m=surface.stations_m.tolist(),
                  width_profile_m=surface.width_m.tolist(), lateral_midline_m=surface.midline_m.tolist(),
                  preferred_s_m=surface.preferred_s_m, analyzed_points=len(surface.points),
                  risk_points=int(np.count_nonzero(surface.risk)), selected=candidates[selected]["id"] if selected is not None else None,
                  additional_preshape_margin_m=grasp.adaptive_preshape_margin_m.tolist(),
                  assumed_friction_mu=settings["friction_mu"], assumed_disturbance_nm=settings["disturbance_nm"],
                  nominal_density_kg_m3=settings["nominal_density_kg_m3"], visual_proxy_weight_n=weight,
                  online_planning_time_s=perf_counter()-start, candidates=candidates)
    if geometry_upgrade is not None:
        report["pregrasp_replans"] = geometry_upgrade.geometry_replans
    write_json(grasp.folder / "adaptive_candidates.json", report)
    if selected is None:
        raise RuntimeError("D planner found no path- and contact-qualified RGB-D candidate")
    name, bias, angles, thumb = options[selected]
    chosen = candidates[selected]
    _apply_pose(grasp, rot0, lever, bias, angles, thumb)
    # D can consume contact timing hints while preserving the base motion and safety APIs.
    grasp.adaptive_contact_progress = np.asarray([item["synergy_contact_progress"] for item in chosen["contacts"]])
    write_json(grasp.folder / "grasp_target.json",
               dict(center_world_m=surface.center.tolist(), axes_m=grasp.target.axes_m,
                    source=grasp.target.source, long_axis_world_xy=surface.direction.tolist(),
                    wrist_bias_m=bias.tolist(), destination_xy_m=grasp.destination.tolist(),
                    route=grasp.decision, support_weight_N=grasp.initial_weight, candidate=name,
                    wrist_rotation_delta_deg=angles, thumb_cmc_bias_rad=thumb))
    return report
