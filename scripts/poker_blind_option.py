"""Bounded policy update for the first big blind decision in an unraised pot."""
from pathlib import Path
import random

import numpy as np

from controlled_poker_refit import read
from fullhouse_v3_common import digest
from poker_flop_repair import _ref
from poker_river_response import RiverResponsePolicy
from poker_river_runtime import action_key, legal_menu

BACKEND = 'blind-option'
FORMAT = 'limped-big-blind-relative-value-v1'
MAX_MOVE = .35
MIN_EDGE, FULL_EDGE = .15, 1.5
BASIC = ('high','low','pair','pair_rank','suited','gap_one','ace','limpers','sb_called','late_limp')
EXTRA = ('high_x_low','high_x_suited','connected_suit','ace_kicker','broadway','premium_pair',
         'high_x_count','pair_x_count','suited_x_count','low_x_count','single_limp','only_sb')


def eligible(state):
    if state.get('terminal') or state['street']!='preflop' or not state['can_check']:
        return False
    dealer = state['dealer']
    players = state['players']
    if (len(players)!=6 or state['seat_to_act']!=(dealer+2)%6 or state['current_bet']!=100
            or state['amount_owed']!=0 or state['your_bet_this_street']!=100
            or state['raise_bounds']!=[200,10000] or state['community_cards']):
        return False
    log = state['action_log']
    if len(log)!=7 or [m['action'] for m in log[:2]]!=['small_blind','big_blind']:
        return False
    if [m['seat'] for m in log]!=[(dealer+i)%6 for i in range(1,8)]:
        return False
    moves = [m['action'] for m in log[2:]]
    return ('call' in moves and set(moves)<= {'call','fold'}
            and all(p['stack']+p['bet_this_street']==10000 for p in players))


def features(state, mode):
    if mode not in ('linear','interactions') or not eligible(state):
        raise ValueError('Invalid blind observation or feature mode')
    cards = state['your_cards']
    h,l = sorted(('23456789TJQKA'.index(c[0])+2 for c in cards),reverse=True)
    suited = cards[0][1]==cards[1][1]
    pair = h==l
    calls = [m['action']=='call' for m in state['action_log'][2:]]
    n = sum(calls)
    values = [h,l,pair,h*pair,suited,h-l==1,h==14,n,calls[-1],calls[-2] or calls[-3]]
    if mode=='interactions':
        values.extend([h*l,h*suited,suited and h-l<=2,(h==14)*l,l>=10,pair and h>=10,
                       h*n,pair*n,suited*n,l*n,n==1,n==1 and calls[-1]])
    return np.array(values,dtype=float)


def probabilities(state, dist):
    menu = list(legal_menu(state).values())
    keys = [action_key(a) for a in menu]
    probs = np.zeros(4)
    if len(keys)!=4 or keys[0]!=('check',None) or keys[-1]!=('raise',10000):
        raise ValueError('Invalid blind menu')
    for row in dist:
        probs[keys.index(action_key(row['action']))] += row['probability']
    if not np.isfinite(probs).all() or min(probs)<0 or abs(probs.sum()-1)>1e-10:
        raise ValueError('Invalid incumbent probabilities')
    return menu,probs


def update(prior, q):
    """Mix with the greedy non-jam action only when it beats the prior in predicted BB."""
    if not np.isfinite(q).all():
        raise ValueError('Nonfinite action values')
    best = int(np.argmax(q))
    mass = float(prior[:3].sum())
    if mass==0.:
        return prior, best, 0.
    margin = float(q[best]-q@prior[:3]/mass)
    rate = float(MAX_MOVE * np.clip((margin-MIN_EDGE)/(FULL_EDGE-MIN_EDGE),0.,1.))
    if prior[best]==mass or not rate:
        return prior, best, 0.
    revised = prior.copy()
    revised[:3] *= 1-rate
    revised[best] += mass*rate
    return revised,best,rate


def predict(model, x):
    z = (x-np.asarray(model['center']))/model['scale']
    return np.r_[0., np.asarray(model['intercept'])+z@model['coef']]


class BlindOptionPolicy:
    def __init__(self, path):
        path = Path(path).resolve()
        self.digest = digest(path)
        policy = read(path)
        base = _ref(policy['baseline'],path.parent)
        self.parent = RiverResponsePolicy(base)
        self.model = model = read(_ref(policy['model'],path.parent))
        fields = BASIC if model['mode']=='linear' else BASIC+EXTRA
        if (policy['format']!=FORMAT or model['format']!=FORMAT or policy['seed']!=read(base)['seed']
                or model['mode'] not in ('linear','interactions') or tuple(model['fields'])!=fields
                or model['limits']!=[MAX_MOVE,MIN_EDGE,FULL_EDGE]):
            raise ValueError('Unexpected blind policy format or seed')
        n = len(fields)
        for key,shape in [('center',(n,)),('scale',(n,)),('coef',(n,2)),('intercept',(2,))]:
            if np.shape(model[key])!=shape or not np.isfinite(model[key]).all():
                raise ValueError('Invalid fitted parameters')
        if min(model['scale'])<=0:
            raise ValueError('Invalid feature scale')

    def decide(self, state, seed):
        old = self.parent.decide(state,seed)
        if not eligible(state):
            return old
        menu,prior = probabilities(state,old['distribution'])
        q = predict(self.model,features(state,self.model['mode']))
        revised,best,rate = update(prior,q)
        if rate==0.:
            return old
        dist = [dict(action=a,probability=float(p)) for a,p in zip(menu,revised,strict=True) if p>0.]
        action = old['action']
        if action!=menu[-1] and random.Random(f'blind-option:{seed}').random()<rate:
            action = menu[best]
        return dict(old,action=action,distribution=dist,policy_source=BACKEND,
                    blind_option_rate=rate,estimated_bb_over_check=q.tolist())


if __name__=='__main__':
    from serve_poker_flop_repair import main
    main(BlindOptionPolicy,BACKEND)
