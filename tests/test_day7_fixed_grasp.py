"""Regression tests for sensor-independent commanded grasp targets."""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts/sharpa/mango"))

from day7_grasp import FixedGrasp


def test_fixed_targets_use_only_preshape_and_phase_time():
    grasp = FixedGrasp.__new__(FixedGrasp)
    grasp.dt = .002
    grasp.data = type("Clock", (), {"time": 1.1})()
    grasp.probe_start = 1.
    grasp.probe_progress = np.zeros(5)
    grasp.wrap_initial = np.zeros(5)
    grasp.wrap_start = 1.
    grasp.state = "WRAP"
    grasp.fixed = {"probe_rate": .1, "probe_travel": .07,
                   "wrap_times_s": [0., 1.], "wrap_progress": [[0.]*5, [.1]*5]}
    grasp.spread = np.zeros(22)
    grasp.plan = {"qf": np.zeros(22), "dirs": np.eye(5, 22)}
    before = grasp.probe_hand(), grasp.wrap_hand()
    grasp.normal = np.full(5, 2.5)
    grasp.filtered = np.full(5, 2.)
    grasp.first = np.zeros(5)
    grasp.progress = np.full(5, .24)
    grasp.contact_torque_world = np.ones((5, 3))
    np.testing.assert_array_equal(before[0], grasp.probe_hand())
    np.testing.assert_array_equal(before[1], grasp.wrap_hand())
    assert before[0][-18] > 0 and before[1][0] > 0
    grasp.data.time = 10.
    np.testing.assert_allclose(grasp.wrap_hand()[:5], .1)
    grasp.data.time = 20.
    np.testing.assert_allclose(grasp.wrap_hand()[:5], .1)


if __name__ == "__main__":
    test_fixed_targets_use_only_preshape_and_phase_time()
