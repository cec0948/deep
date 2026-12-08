from contextlib import closing
from pathlib import Path
import sys

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
from fullhouse_runtime import BRIDGE, Bridge
from poker_river_checked_bet import CHECK, bet_action, eligible, shift_check
from sample_poker_river_checked_bet import sample


def test_bet_absorbs_only_check_mass_and_preserves_prior_raises():
    target = {'kind': 'raise', 'to': 150}
    other = {'kind': 'raise', 'to': 300}
    parent = dict(action=other, distribution=[dict(action=CHECK, probability=.6),
                  dict(action=target, probability=.3), dict(action=other, probability=.1)])
    updated = shift_check(parent, target, .5, 27)
    assert updated['action'] is other
    assert len(updated['distribution']) == 3
    assert {row['action'].get('to'): row['probability'] for row in updated['distribution']} == pytest.approx(
        {None:.3, 150:.6, 300:.1})
    assert parent['distribution'][0]['probability'] == .6
    assert shift_check(parent, target, 0, 17) is parent
    assert bet_action({'pot': 201, 'raise_bounds': (100, 1000)})['to'] == 101
    assert bet_action({'pot': 1, 'raise_bounds': (100, 1000)})['to'] == 100
    assert bet_action({'pot': 600, 'raise_bounds': (100, 200)})['to'] == 200


class FixturePolicy:
    """One limper and the BB check down. The BB raises over any river opening."""
    def decide(self, state, seed):
        actor = state['seat_to_act']
        if actor not in (2, 3):
            action = {'kind': 'check' if state['can_check'] else 'fold'}
        elif actor == 2 and state['street'] == 'river' and state['amount_owed'] and state['raise_bounds']:
            action = {'kind': 'raise', 'to': state['raise_bounds'][0]}
        else:
            action = {'kind': 'check' if state['can_check'] else 'call'}
        return dict(ok=True, action=action, distribution=[dict(action=action, probability=1.)])


@pytest.mark.skipif(not BRIDGE.is_file(), reason='requires the native poker bridge')
def test_fork_uses_same_deal_and_finishes_after_opponent_reraises():
    with closing(Bridge()) as bridge:
        policy = FixturePolicy()
        row = sample(bridge, policy, policy, 18719, 3)
        assert row is not None
        assert row['check_probability'] == 1
        assert eligible(row['root_observation'])
        assert [m['kind'] for m in row['bet_continuation']] == ['raise', 'call']
        assert sum(row['check_terminal_utilities']) == sum(row['bet_terminal_utilities']) == 0
        assert row['bet_minus_check_chips'] == row['bet_terminal_utilities'][3] - row['check_terminal_utilities'][3]
        assert sample(bridge, policy, policy, 18719, 2) is None
