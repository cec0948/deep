from pathlib import Path
import random
import sys

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
from poker_river_bet_restraint import CHECK, shift_bet_to_check


def test_only_exact_target_mass_and_sampled_bets_are_redirected():
    bet = {'kind': 'raise', 'to': 300}
    other = {'kind': 'raise', 'to': 600}
    rows = [dict(action=bet, probability=.4), dict(action=other, probability=.5),
            dict(action=CHECK, probability=.1)]
    for seed in range(20):
        for sampled in (other, CHECK, bet):
            reply = dict(action=sampled, distribution=rows)
            result = shift_bet_to_check(reply, bet, .5, seed)
            flip = sampled == bet and random.Random(f'river-bet-restraint:{seed}').random() < .5
            assert result['action'] == (CHECK if flip else sampled)
            assert {r['action'].get('to'): r['probability'] for r in result['distribution']} == pytest.approx(
                {300:.2, 600:.5, None:.3})
            assert shift_bet_to_check(reply, bet, 0., seed) is reply
    assert rows[0]['probability'] == .4


def test_shift_can_add_a_missing_check_and_a_missing_bet_is_unchanged():
    bet = {'kind': 'raise', 'to': 101}
    reply = dict(action=bet, distribution=[dict(action=bet, probability=1.)])
    result = shift_bet_to_check(reply, bet, .2, 124)
    assert result['distribution'] == [dict(action=bet, probability=.8), dict(action=CHECK, probability=.2)]
    assert shift_bet_to_check(reply, {'kind':'raise', 'to':100}, .5, 124) is reply
