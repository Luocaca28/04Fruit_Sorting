"""Geometry and bounded feedback for the independent V2 grasp experiment."""

import numpy as np


def contact_wrench(center, contacts):
    """Sum forces on the ball and their moments about its center, in world axes."""
    force = np.zeros(3)
    moment = np.zeros(3)
    for point, applied_force in contacts:
        force += applied_force
        moment += np.cross(point-center, applied_force)
    return force, moment


def push_reduction(displacement_xy, finger_force_world, deadband_m, max_rate):
    """Bound the opening rate of a finger driving ball displacement."""
    distance = np.linalg.norm(displacement_xy)
    if distance <= deadband_m:
        return 0.
    push = np.dot(finger_force_world[:2], displacement_xy/distance)
    return float(np.clip((distance-deadband_m)*12. * max(0., push), 0., max_rate))


def motion_limited(current, requested, previous_rate, dt, speed, acceleration):
    """Apply speed and acceleration bounds to position actuator commands."""
    error = requested-current
    stopping_rate = np.sqrt(2*acceleration*np.abs(error))
    desired_rate = np.sign(error)*np.minimum(speed, stopping_rate)
    rate = previous_rate + np.clip(desired_rate-previous_rate,
                                   -acceleration*dt, acceleration*dt)
    return current+rate*dt, rate


def slip_flags(distance_m, alert_m, abort_m):
    """Return configured relative-slip warning and abort flags."""
    return distance_m > alert_m, distance_m > abort_m
