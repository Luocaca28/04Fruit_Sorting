"""Regression checks for the exported physical playback clocks."""

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts/sharpa/mango"))

from competition_showcase import EDIT, FPS, physical_samples


def test_physical_sampling_preserves_causality_and_endpoint():
    times = np.arange(31810) * .002
    indices = physical_samples(times)
    desired = np.arange(len(indices) - 1) / FPS
    assert len(indices) == 1910
    assert indices[0] == 0 and indices[-1] == len(times) - 1
    assert np.all(np.diff(indices) > 0)
    assert np.all(times[indices[:-1]] <= desired + 1e-9)
    assert np.max(desired - times[indices[:-1]]) <= .002
    assert abs((len(indices)-1) / FPS - times[-1]) < 1 / FPS


def test_competition_edit_retains_the_same_run_order():
    assert sum(section.seconds for section in EDIT) == 90
    selections = [section.source_frames() for section in EDIT if section.first_frame is not None]
    assert all(len(selection) > 0 for selection in selections)
    assert selections[-1][-1] == 1909
    all_frames = np.concatenate(selections)
    assert np.all(np.diff(all_frames) > 0)
