from pathlib import Path
import sys

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts/sharpa/mango"))

from adaptive_planner import surface_profile, wrench_metrics


def test_width_profile_locates_asymmetric_belly_from_observed_points():
    x, alpha = np.meshgrid(np.linspace(-.056, .056, 100), np.linspace(.04, np.pi-.04, 44))
    width = .014 + .017*np.exp(-((x-.015)/.025)**2)
    points = np.c_[x.ravel(), (width*np.cos(alpha)).ravel(), (.72+width*np.sin(alpha)).ravel()]
    obs = dict(center_world_m=[0, 0, .75], long_axis_world_xy=[1, 0],
               long_axis_m=.112, short_axis_m=.062, thickness_m=.062)
    profile = surface_profile(obs, points)
    assert .006 < profile.preferred_s_m < .024
    assert np.argmax(profile.width_m) > len(profile.width_m)//2
    assert profile.risk.shape == (len(points),)
    assert np.any(~profile.risk)


def test_opposed_contacts_support_more_weight_than_same_side():
    p = np.array([[-.028, 0, 0], [.028, -.018, 0], [.028, -.006, 0],
                  [.028, .006, 0], [.028, .018, 0]])
    n = np.array([[1., 0, 0], [-1, 0, 0], [-1, 0, 0], [-1, 0, 0], [-1, 0, 0]])
    opposed = wrench_metrics(p, n, .7, 2.4, 2.0, .004)
    one_side = wrench_metrics(p, np.repeat(n[:1], 5, axis=0), .7, 2.4, 2.0, .004)
    assert opposed["weighted_support_possible"]
    assert opposed["upward_capacity_n"] > 2.0
    assert opposed["supports_disturbance_cases"] > 0
    assert not one_side["weighted_support_possible"]
    assert one_side["upward_capacity_n"] == pytest.approx(0)
