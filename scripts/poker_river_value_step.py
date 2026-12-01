"""Adjust the size of a selected closing river decision using learned chip values."""
import math
from pathlib import Path
import random

from scipy.special import expit

from controlled_poker_refit import read
from fullhouse_v3_common import digest
from poker_flop_repair import _ref
from poker_river_call_diverse import DiverseRiverCallPolicy, EDGE
from poker_river_call_learning import eligible, features
from poker_river_dominance import closing_call_floor


FORMAT = 'selfplay-river-value-step-v1'
STRONG_EDGE = .15
MAX_FRACTION = .35
BINS = ('call_moderate', 'call_strong', 'fold_moderate', 'fold_strong')


def direction_bin(parent, state):
    if not eligible(state) or closing_call_floor(state) > 0:
        return None
    x = features(state)
    share = expit(x[0] + parent.intercept + parent.coef @ ((x-parent.center)/parent.scale))
    odds = state['amount_owed'] / (state['pot'] + state['amount_owed'])
    if share >= odds + EDGE:
        return 'call_strong' if share >= odds + STRONG_EDGE else 'call_moderate'
    if share <= odds - EDGE:
        return 'fold_strong' if share <= odds - STRONG_EDGE else 'fold_moderate'
    return None


def adjust(reply, prefer, fraction, seed):
    opposite = 'fold' if prefer == 'call' else 'call'
    probs = {row['action']['kind']: row['probability'] for row in reply['distribution']
             if row['action']['kind'] in ('call', 'fold')}
    shift = fraction * probs.get(opposite, 0.)
    if shift == 0.:
        return reply
    probs[opposite] -= shift
    probs[prefer] = probs.get(prefer, 0.) + shift
    dist = [dict(action={'kind': k}, probability=p) for k,p in probs.items() if p > 0.]
    dist.extend(row for row in reply['distribution'] if row['action']['kind'] not in probs)
    action = reply['action']
    if action['kind'] == opposite and random.Random(f'river-value-step:{seed}').random() < fraction:
        action = {'kind': prefer}
    return dict(reply, action=action, distribution=dist, policy_source='river_value_step',
                passive_probability_shift=shift, fitted_fraction=fraction)


class RiverValueStepPolicy:
    def __init__(self, manifest):
        path = Path(manifest).resolve()
        self.digest = digest(path)
        spec = read(path)
        baseline = _ref(spec['baseline'], path.parent)
        parent_spec = read(baseline)
        self.parent = DiverseRiverCallPolicy(baseline)
        self.model = read(_ref(spec['model'], path.parent))
        fractions = self.model['fractions']
        if (spec['format'] != FORMAT or self.model['format'] != FORMAT
                or spec['seed'] != parent_spec['seed']
                or self.model['source_model_sha256'] != parent_spec['model']['sha256']
                or self.model['minimum_edge'] != EDGE or self.model['strong_edge'] != STRONG_EDGE
                or self.model['max_fraction'] != MAX_FRACTION or set(fractions) != set(BINS)
                or any(not math.isfinite(f) or not 0 <= f <= MAX_FRACTION for f in fractions.values())):
            raise ValueError('Invalid river value step model or source policy')
        self.fractions = fractions

    def decide(self, state, seed):
        before = self.parent.decide(state, seed)
        bucket = direction_bin(self.parent, state)
        if bucket is None:
            return before
        return adjust(before, bucket.split('_')[0], self.fractions[bucket], seed)


if __name__ == '__main__':
    from serve_poker_flop_repair import main
    main(RiverValueStepPolicy, 'river-value-step')
