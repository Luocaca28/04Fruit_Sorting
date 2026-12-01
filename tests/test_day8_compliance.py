"""Unit checks for event duration, force moment transport and elastic proxies."""

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts/sharpa/mango"))

from day8_risk import high_events, moment_about
from day8_compliance import elastic_deflection


def test_high_events_distinguish_contiguous_exposure_and_local_slip():
    time = np.arange(7) * .002
    force = np.array([0., 1.9, 2.0, 1.8, 1.9, 0., 2.0])
    relative = np.column_stack((np.arange(7)*.0001, np.zeros((7, 2))))
    events = high_events(time, force, relative, 1.8, .002)
    assert [event["duration_s"] for event in events] == [.004, .002, .002]
    np.testing.assert_allclose([event["relative_path_mm"] for event in events], [.1, 0., 0.])
    assert events[-1]["last_sample_s"] == time[-1]


def test_moment_shift_uses_force_acting_on_fruit():
    np.testing.assert_allclose(moment_about([0, 0, .1], [0, 2, 0], [1, 0, 0], [0, 0, 0]),
                               [0, 0, 2.1])


def test_quasistatic_proxy_has_units_and_recovers_when_unloaded():
    np.testing.assert_allclose(elastic_deflection([-.1, 0., 1.5, 0.], 1500.), [0., 0., .001, 0.])


def test_peak_relief_requires_thumb_loading_and_two_counterparts():
    from day8_peak_limit import relief_target
    cfg = {"engage_filtered_n":1.52,"span_n":.10,"opposition_floor_n":.7,"opposition_span_n":.4,
           "min_opposite_digits":2}
    assert relief_target(1.7, 1, 1.3, cfg) == 0.
    assert relief_target(1.5, 2, 1.3, cfg) == 0.
    assert relief_target(1.7, 2, .5, cfg) == 0.
    assert relief_target(1.7, 2, 1.3, cfg) == 1.


def test_momentum_resultants_for_constant_acceleration_and_spin_up():
    from day8_risk import momentum_resultants
    t = np.arange(101)*.002
    xyz = np.column_stack((.5*3*t**2, np.zeros((len(t), 2))))
    q = np.tile([1.,0.,0.,0.], (len(t),1))
    omega = np.column_stack((2*t,np.zeros((len(t),2))))
    model = dict(mass_kg=.2,inertia_frame_quaternion=[1.,0.,0.,0.],
                 inertia_diagonal_kg_m2=[.1,.2,.3])
    force, torque = momentum_resultants(xyz,q,omega,model,.002,.02)
    np.testing.assert_allclose(force[10:-10,0],.6,atol=1e-10)
    np.testing.assert_allclose(torque[10:-10,0],.2,atol=1e-10)


def test_high_band_normalization_for_bin_aligned_tone():
    from day8_transients import band_rms
    t = np.arange(1000)*.002
    np.testing.assert_allclose(band_rms(.2*np.sin(2*np.pi*40*t),.002),.2/np.sqrt(2),rtol=.003)
