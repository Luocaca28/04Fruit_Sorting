from dataclasses import replace
import json

import numpy as np
import pytest

from fruit_sorting.planning.gwgp import CandidateContact, GraspCandidate, score_candidate


def antipodal(confidence=.95):
    return (
        CandidateContact(0, (-.035, -.020, 0.), (1., 0., 0.), confidence, .18),
        CandidateContact(1, (.035, -.020, 0.), (-1., 0., 0.), confidence, .18),
        CandidateContact(2, (.035, .020, 0.), (-1., 0., 0.), confidence, .18),
        CandidateContact(3, (-.035, .020, 0.), (1., 0., 0.), confidence, .18),
    )


def candidate(contacts=None):
    return GraspCandidate('safe', (0., 0., .1), tuple(map(tuple, np.eye(3))), (0., 0., -1.), (0.,)*22,
                          antipodal() if contacts is None else contacts, .014, .012, .01, True, True, .002)


def evaluate(proposal):
    return score_candidate(proposal, (0., 0., 0.), 1.4, 1.95, .68)


def test_opposition_gives_load_and_disturbance_capacity():
    quality = evaluate(candidate())
    assert quality.nominal_feasible
    assert quality.support_capacity_n > 1.4
    assert quality.lateral_margin_n > 0.
    assert quality.torque_margin_nm > 0.
    assert 0. < quality.minimum_peak_n < 1.95
    assert len(quality.directional_margins) == 10


def test_one_side_cannot_supply_zero_horizontal_force():
    same_side = tuple(replace(p, normal_world=(1., 0., 0.)) for p in antipodal())
    result = evaluate(candidate(same_side))
    assert not result.nominal_feasible
    assert result.support_capacity_n == pytest.approx(0.)
    assert result.opposition == pytest.approx(0.)


def test_concentrated_or_moment_poor_contact_receives_lower_score():
    normal_contacts = antipodal()
    concentrated = tuple(replace(p, position_world=(p.position_world[0], -.02, 0.))
                         for p in normal_contacts[:2])
    balanced = evaluate(candidate(normal_contacts))
    degenerate = evaluate(candidate(concentrated))
    assert degenerate.torque_margin_nm < balanced.torque_margin_nm
    assert degenerate.score < balanced.score
    assert balanced.minimum_peak_n < evaluate(candidate(normal_contacts[:3])).minimum_peak_n


def test_uncertainty_reduces_available_support_and_score():
    trusted = evaluate(candidate())
    uncertain = evaluate(replace(candidate(antipodal(.25)), observation_uncertainty_m=.011))
    assert uncertain.support_capacity_n < trusted.support_capacity_n
    assert uncertain.score < trusted.score


@pytest.mark.parametrize('changes', [
    dict(collision_free=False), dict(joint_feasible=False), dict(palm_gap_m=.003),
    dict(table_gap_m=-.001), dict(arm_margin_rad=-.1),
])
def test_safety_is_a_hard_gate(changes):
    result = evaluate(replace(candidate(), **changes))
    assert not result.safe
    assert result.score is None
    assert not result.directional_margins


def test_candidate_is_json_serializable():
    payload = json.loads(json.dumps(candidate().to_dict(), allow_nan=False))
    assert payload['candidate_id'] == 'safe'
    assert len(payload['pregrasp_joint_targets_rad']) == 22
    assert payload['contacts'][0]['normal_world'] == [1., 0., 0.]
