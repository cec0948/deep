"""Use a validated showdown estimator for the first opposing bet in a heads-up river."""
import math
from pathlib import Path

import numpy as np
from scipy.special import expit

from controlled_poker_refit import read
from fullhouse_v3_common import digest
from poker_flop_repair import _ref
from poker_river_call_learning import FEATURES, eligible, features
from poker_river_dominance import closing_call_floor
from poker_river_value_step import RiverValueStepPolicy, adjust

BACKEND = 'river-response'
FORMAT = 'river-showdown-response-v1'


def logits(calibration, x):
    z = (x - calibration['center']) / calibration['scale']
    return x[...,0] + calibration['intercept'] + z @ calibration['coefficients']


class RiverResponsePolicy:
    def __init__(self, manifest):
        path = Path(manifest).resolve()
        self.digest = digest(path)
        spec = read(path)
        base = _ref(spec['baseline'],path.parent)
        baseline = read(base)
        self.parent = RiverValueStepPolicy(base)
        self.model = read(_ref(spec['model'],path.parent))
        model = self.model
        cal = model['calibration']
        if (spec['format'] != FORMAT or model['format'] != FORMAT or spec['seed'] != baseline['seed']
                or model['parent_model_sha256'] != baseline['model']['sha256']
                or model['fraction'] != .5 or model['threshold'] != .05
                or tuple(cal['features']) != FEATURES or not math.isfinite(cal['intercept'])
                or cal['scale'] != self.parent.parent.model['scale']
                or cal['center'] != self.parent.parent.model['center']
                or np.shape(cal['coefficients']) != (len(FEATURES),)
                or not np.isfinite(cal['coefficients']).all()):
            raise ValueError('Invalid river response calibration or parent')

    def decide(self, state, seed):
        original = self.parent.decide(state,seed)
        if not eligible(state) or closing_call_floor(state) > 0:
            return original
        share = float(expit(logits(self.model['calibration'],features(state))))
        price = state['amount_owed'] / (state['pot'] + state['amount_owed'])
        if abs(share - price) <= self.model['threshold']:
            return original
        prefer = 'call' if share > price else 'fold'
        reply = adjust(original,prefer,self.model['fraction'],f'response:{seed}')
        if reply is original:
            return original
        return dict(reply,policy_source=BACKEND,predicted_showdown_share=share)


if __name__ == '__main__':
    from serve_poker_flop_repair import main
    main(RiverResponsePolicy,BACKEND)
