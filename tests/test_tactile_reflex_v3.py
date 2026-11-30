from dataclasses import replace

import numpy as np

from fruit_sorting.control.tactile_reflex import ReflexObservation, TactileReflex


def observation(normal=(1.55, .4, .3, .4, .8), utilization=.9, room=.1):
    normal = np.asarray(normal)
    return ReflexObservation(
        normal, normal * .7 * utilization, np.zeros(5),
        np.ones(5), np.eye(5, 3) * .03,
        np.array([[1, 0, 0], [-1, 0, 0], [-1, -.2, 0], [-1, .2, 0], [-1, 0, 0]]),
        np.zeros(3), np.full(5, room),
    )


def run_quiet(reflex):
    base = np.array([1.4, .45, .30, .40, .80])
    for tick in range(30):
        reflex.observe(tick * .004, observation())
        np.testing.assert_array_equal(reflex.command(base, 1.95), base)
    return base


def test_fast_innovation_and_unload_trigger_bounded_opposing_response():
    reflex = TactileReflex(.7)
    base = run_quiet(reflex)
    for tick in range(30, 34):
        reflex.observe(tick * .004, observation((1.7, .22, .18, .32, .8), 1.30))
        final = reflex.command(base, 1.95)
    assert reflex.activations == 1
    assert reflex.state == 'Reflex'
    assert final[0] > base[0]
    assert np.any(final[1:] > base[1:])
    assert np.all(final <= 1.95)
    assert np.all(final - base <= reflex.options.max_reserve_n)
    reflex.observe(.136, observation((1.95, 0., .18, .32, .8), 1.30))
    final = reflex.command(base, 1.95)
    assert final[1] == 0.
    assert final[0] == base[0]


def test_actuator_room_and_steady_bias_do_not_accumulate_reserve():
    reflex = TactileReflex(.7)
    base = np.array([1., .4, .3, .4, .8])
    for tick in range(60):
        reflex.observe(tick * .004, observation(utilization=1.4, room=0.))
        np.testing.assert_array_equal(reflex.command(base, 1.95), base)
    assert reflex.activations == 0
    for tick in range(60, 70):
        reflex.observe(tick * .004, observation((1.7, .22, .18, .32, .8), 2., room=0.))
        np.testing.assert_array_equal(reflex.command(base, 1.95), base)
    assert reflex.activations == 1


def test_reserve_decay_is_bounded_and_disarms_with_phase():
    reflex = TactileReflex(.7)
    base = run_quiet(reflex)
    for tick in range(30, 39):
        reflex.observe(tick * .004, observation((1.65, .22, .18, .32, .8), 1.30))
        reflex.command(base, 1.95)
    for tick in range(39, 210):
        reflex.observe(tick * .004, observation())
        final = reflex.command(base, 1.95)
    np.testing.assert_array_equal(final, base)
    assert reflex.state == 'Stable'
    reflex.disarm()
    assert reflex.activations == 1
    np.testing.assert_array_equal(reflex.delta_n, np.zeros(5))


def test_support_loss_requires_dwell_after_reflex():
    reflex = TactileReflex(.7)
    base = run_quiet(reflex)
    for tick in range(30, 85):
        reflex.observe(tick * .004, observation((1.6, .22, .18, .24, .8), 1.35)
                       if tick < 37 else observation((1.6, 0., 0., 0., 0.), 1.3))
        reflex.command(base, 1.95)
        if tick == 38:
            assert not reflex.loss_detected
    assert reflex.loss_detected
    assert reflex.state == 'Recovering'
    reflex.observe(.340, observation((1.6, 0., 0., 0., 0.), 1.3), global_residual_severe=True)
    assert reflex.state == 'Infeasible'


def test_repeated_servo_tick_does_not_reapply_reserve_slew():
    reflex = TactileReflex(.7)
    base = run_quiet(reflex)
    for tick in range(30, 34):
        reflex.observe(tick * .004, observation((1.7, .22, .18, .32, .8), 1.30))
        target = reflex.command(base, 1.95)
        np.testing.assert_array_equal(reflex.command(base, 1.95), target)


def test_inactive_pads_cannot_be_used_for_coordination():
    reflex = TactileReflex(.7)
    base = run_quiet(reflex)
    for tick in range(30, 34):
        reflex.observe(tick * .004, observation((1.7, .22, .18, .32, .8), 1.30))
        reflex.command(base, 1.95)
    reflex.observe(.136, observation((0., .22, .18, .32, .8), 1.30))
    result = reflex.command(base, 1.95)
    assert result[0] == 0.
    assert not reflex.loss_detected
    assert np.all(np.isfinite(result))


def test_invalid_fast_observation_preserves_the_slow_reference():
    reflex = TactileReflex(.7)
    base = run_quiet(reflex)
    for tick in range(30, 34):
        reflex.observe(tick * .004, observation((1.7, .22, .18, .32, .8), 1.30))
        reflex.command(base, 1.95)
    assert np.any(reflex.delta_n > 0.)
    invalid = replace(observation((0.,) * 5), valid=False)
    reflex.observe(.136, invalid)
    np.testing.assert_array_equal(reflex.command(base, 1.95), base)
