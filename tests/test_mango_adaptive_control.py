import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts/sharpa/mango"))
from adaptive_control import bounded_rates, choose_probe, support_certificate


def test_rate_control_preserves_opening_and_checks_soft_limit():
    ideal = np.full(5, .04)
    measured = np.array([.2, 2.41, .6, .6, .2])
    filtered_slew = np.array([0., 0., 20., 0., 0.])
    rates = bounded_rates(ideal, measured, filtered_slew, np.zeros(5), False, 2.4, 12.)
    assert rates[1] <= -.16
    assert rates[2] < ideal[2]
    assert rates[3] < ideal[3]
    assert rates[0] == ideal[0]


def test_capacity_depends_on_opposition_and_contact_moment():
    points = np.array([[0., -.025, 0.], [-.018, .025, 0.], [-.007, .025, 0.],
                       [.007, .025, 0.], [.018, .025, 0.]])
    opposed = np.array([[0., 1., 0.], *[[0., -1., 0.]]*4])
    rated = support_certificate(points, opposed, np.zeros(3), .75, np.full(5, 2.2))
    assert rated["support_n"] > 2.5
    unopposed = support_certificate(points, np.tile([0., 1., 0.], (5, 1)),
                                    np.zeros(3), .75, np.full(5, 2.2))
    assert unopposed["support_n"] < .01


def test_planned_probe_reserves_the_thin_fruit_pad_with_largest_clearance_shortfall():
    prior = dict(selected="raised", additional_preshape_margin_m=[0., .003, .006, .003, 0.],
                 candidates=[dict(id="raised", preshape_gap_evidence=[
                     dict(digit="thumb", unmet_goal_m=.008),
                     dict(digit="index", unmet_goal_m=.0035),
                     dict(digit="middle", unmet_goal_m=.00647),
                     dict(digit="ring", unmet_goal_m=.002)])])
    choice = choose_probe(prior)
    assert choice["digit"] == "middle"
    assert choice["unmet_goal_m"] == .00647
    assert choose_probe({**prior, "additional_preshape_margin_m": [0.] * 5})["digit"] == "pinky"

