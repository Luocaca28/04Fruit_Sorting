import numpy as np
import pytest

from report_reserve import held_integral


def test_held_integral_counts_only_observed_support_time():
    time = np.array([1., 1.1, 1.2, 1.3])
    load = np.array([0.0, .5, 1.0, 10.0])
    assert held_integral(time, load, 1.15, 1.25) == pytest.approx(.075)
    assert held_integral(time, load, 1.2, 3.0) == pytest.approx(.1)
    assert held_integral(time, np.full(4, np.nan), 1.0, 1.3) is None
