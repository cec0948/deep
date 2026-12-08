"""Use paired check-back evidence to reduce weak and middling river bets."""
import math
from pathlib import Path
import random

from controlled_poker_refit import read
from fullhouse_v3_common import digest
from poker_flop_repair import _ref
from poker_river_checked_bet import (
    BINS, CHECK, EDGES, MAX_FRACTION, PARENT_MODEL, bet_action, bucket, eligible,
)
from poker_river_value_step import RiverValueStepPolicy


FORMAT = 'river-bet-restraint-v1'
BACKEND = 'river-bet-restraint'


def shift_bet_to_check(reply, bet, fraction, seed):
    """Keep the original sampled action unless it is exactly the target bet."""
    target_mass = sum(row['probability'] for row in reply['distribution'] if row['action'] == bet)
    shift = fraction * target_mass
    if not shift:
        return reply
    distribution = []
    check_mass = shift
    for row in reply['distribution']:
        action = row['action']
        if action == CHECK:
            check_mass += row['probability']
        elif action == bet:
            distribution.append(dict(action=action, probability=row['probability'] * (1 - fraction)))
        else:
            distribution.append(row)
    distribution.append(dict(action=CHECK, probability=check_mass))
    chosen = reply['action']
    if chosen == bet and random.Random(f'river-bet-restraint:{seed}').random() < fraction:
        chosen = CHECK
    return dict(reply, action=chosen, distribution=distribution, policy_source='learned_river_bet_restraint',
                shifted_bet_probability=shift)


class RiverBetRestraintPolicy:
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
                       for v in m['fractions'].values())
                or any(m['fractions'][name] != 0 for name in BINS[2:])):
            raise ValueError('Invalid river bet restraint parameters or baseline')
        self.parent = RiverValueStepPolicy(baseline)
        self.fractions = m['fractions']

    def decide(self, state, seed):
        before = self.parent.decide(state, seed)
        if not eligible(state):
            return before
        bet = bet_action(state)
        if not any(row['action'] == bet and row['probability'] > 0 for row in before['distribution']):
            return before
        return shift_bet_to_check(before, bet, self.fractions[bucket(state)], seed)


if __name__ == '__main__':
    from serve_poker_flop_repair import main
    main(RiverBetRestraintPolicy, BACKEND)
