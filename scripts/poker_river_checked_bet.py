"""Learn a bounded shift from checking back to a legal half-pot river bet."""
from bisect import bisect_right
import math
from pathlib import Path
import random

from controlled_poker_refit import read
from fullhouse_v3_common import digest
from poker_flop_repair import _ref
from poker_river_call_learning import river_events, uniform_equity
from poker_river_dominance import STARTING_STACK
from poker_river_value_step import RiverValueStepPolicy


FORMAT = 'river-checked-bet-v1'
BACKEND = 'river-checked-bet'
PARENT_MODEL = '64ba6b98341806c72ce4f839e60ce1905fa5e2270dd3f6fea7d708bb73625f75'
BINS = ('below_35', '35_to_60', '60_to_80', '80_plus')
EDGES = (.35, .60, .80)
MAX_FRACTION = .50
CHECK = {'kind': 'check'}


def eligible(state):
    """Only the last actor in a heads-up pot after the opponent checks the river."""
    if (state['terminal'] or state['street'] != 'river' or not state['can_check']
            or len(state['community_cards']) != 5 or state['amount_owed'] != 0 or not state['raise_bounds']):
        return False
    players = state['players']
    active = [p for p in players if not p['is_folded']]
    if len(players) != 6 or len(active) != 2 or any(p['stack'] <= 0 for p in active):
        return False
    hero = state['seat_to_act']
    if hero not in [p['seat'] for p in active] or active[0]['stack'] != active[1]['stack']:
        return False
    if (any(p['bet_this_street'] != 0 for p in players)
            or sum(STARTING_STACK - p['stack'] for p in players) != state['pot']):
        return False
    opponent = next(p for p in active if p['seat'] != hero)
    _, river = river_events(state)
    return len(river) == 1 and river[0]['action'] == 'check' and river[0].get('seat') == opponent['seat']


def bet_action(state):
    lo, hi = state['raise_bounds']
    half_pot = (state['pot'] + 1) // 2
    return {'kind': 'raise', 'to': max(lo, min(hi, half_pot))}


def bucket(state):
    equity = uniform_equity(tuple(sorted(state['your_cards'])), tuple(sorted(state['community_cards'])))
    return BINS[bisect_right(EDGES, equity)]


def shift_check(reply, bet, fraction, seed):
    check_mass = sum(row['probability'] for row in reply['distribution'] if row['action'] == CHECK)
    shift = fraction * check_mass
    if not shift:
        return reply
    # Each original bet amount keeps its probability, including the target amount.
    # Accumulate both shifted and original mass before writing a single target row.
    distribution = []
    target_mass = shift
    for row in reply['distribution']:
        action = row['action']
        if action == bet:
            target_mass += row['probability']
        elif action == CHECK:
            distribution.append(dict(action=action, probability=row['probability'] * (1 - fraction)))
        else:
            distribution.append(row)
    distribution.append(dict(action=bet, probability=target_mass))
    chosen = reply['action']
    if chosen == CHECK and random.Random(f'river-checked-bet:{seed}').random() < fraction:
        chosen = bet
    return dict(reply, action=chosen, distribution=distribution, policy_source='learned_checked_river_bet',
                shifted_check_probability=shift)


class CheckedRiverBetPolicy:
    def __init__(self, manifest):
        path = Path(manifest).resolve()
        self.digest = digest(path)
        spec = read(path)
        baseline = _ref(spec['baseline'], path.parent)
        parent_spec = read(baseline)
        self.model = read(_ref(spec['model'], path.parent))
        m = self.model
        if (spec['format'] != FORMAT or m['format'] != FORMAT or spec['seed'] != parent_spec['seed']
                or m['parent_model_sha256'] != PARENT_MODEL or parent_spec['model']['sha256'] != PARENT_MODEL
                or tuple(m['equity_edges']) != EDGES or m['max_fraction'] != MAX_FRACTION
                or set(m['fractions']) != set(BINS)
                or any(type(v) not in (int, float) or not math.isfinite(v) or not 0 <= v <= MAX_FRACTION
                       for v in m['fractions'].values())):
            raise ValueError('Invalid checked river bet parameters or source policy')
        self.parent = RiverValueStepPolicy(baseline)
        self.fractions = m['fractions']

    def decide(self, state, seed):
        before = self.parent.decide(state, seed)
        if not eligible(state):
            return before
        return shift_check(before, bet_action(state), self.fractions[bucket(state)], seed)


if __name__ == '__main__':
    from serve_poker_flop_repair import main
    main(CheckedRiverBetPolicy, BACKEND)
