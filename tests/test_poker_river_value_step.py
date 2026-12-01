from pathlib import Path
import sys

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
from confirm_poker_river_quarter import SEEDS, STRESS, adoption, pressure_bound
from poker_river_value_step import adjust


def test_step_moves_only_opposite_passive_mass_even_when_one_action_is_missing():
    raise_to = {'kind': 'raise', 'to': 1000}
    reply = dict(action=raise_to, distribution=[
        dict(action=raise_to, probability=.4),
        dict(action={'kind': 'fold'}, probability=.6)])
    assert adjust(reply, 'call', 0., 42) is reply
    result = adjust(reply, 'call', .25, 42)
    assert result['action'] == raise_to
    assert {row['action']['kind']: row['probability'] for row in result['distribution']} == pytest.approx(
        {'raise': .4, 'call': .15, 'fold': .45})
    assert reply['distribution'][1]['probability'] == .6


def test_unobserved_or_rare_decisions_have_positive_risk_on_a_fixed_deal_budget():
    def bounds(events):
        return pressure_bound({(STRESS, s): dict(deals=events, attempted_deals=100_000,
                              observed_contribution_bb_per_100=0.) for s in SEEDS})
    zero, two = bounds(0), bounds(2)
    assert zero['risk_upper_bb_per_100'] == pytest.approx(15_000 * (1 - (.05/3)**(1/100_000)))
    assert 0. < zero['risk_upper_bb_per_100'] < 1. < two['risk_upper_bb_per_100']
    gain = dict(lower=.01, observed_contribution_bb_per_100=.1)
    assert all(adoption(gain, gain, gain, zero).values())
    assert not adoption(gain, gain, gain, two)['pressure_risk_within_limit']
