"""Adaptive bench tests for routing authority and support loss evidence."""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts/sharpa/mango"))

from adaptive_grasp import consecutive_spans, fixture_decision, make_config, load, SUITE


def observation(width, status="ok"):
    return dict(status=status, reason="No depth" if status != "ok" else "",
                long_axis_m=.121, short_axis_m=width, thickness_m=.064, uncertainty_m=.003,
                appearance="no_obvious_test_marker", center_world_m=[.512, .10, .750])


def test_fixture_is_explicit_about_nominal_width_and_diagnostic_authority():
    suite = load(SUITE)
    _, _, slender, wide, workspace = suite["cases"]
    for case, width, authorized in ((slender, .057, True), (wide, .087, True), (workspace, .117, False)):
        config = make_config(suite, case)
        decision = fixture_decision(observation(width), config, case)
        assert decision["motion_authorized"] is authorized
        assert config["soft_force_n"] == 2.40 and config["abort_force_n"] == 3.00
        assert not fixture_decision(observation(width, "failed"), config, case)["motion_authorized"]
        if width > .072:
            assert not decision["historical_decision"]["motion_authorized"]


def test_tactile_spans_ignore_transient_losses():
    mask = np.array([False, True, True, False, True, True, True, False, True, True, True, True])
    assert consecutive_spans(mask, 3) == [(4, 7), (8, 12)]
