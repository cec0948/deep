"""Use only the public first orbit of earlier hands when adapting the big blind."""
import argparse
from contextlib import closing
import json
from pathlib import Path
import random
import sys

import numpy as np

from controlled_poker_refit import read
from fullhouse_runtime import Bridge, validate_request
from fullhouse_v3_common import digest
from poker_blind_option import (BASIC, EXTRA, FULL_EDGE, MAX_MOVE, MIN_EDGE, eligible,
                                features, predict, probabilities, update)
from poker_flop_repair import _ref
from poker_river_response import RiverResponsePolicy

BACKEND = 'blind-history'
FORMAT = 'limped-big-blind-public-history-v1'
ACTIONS = ('fold','call','raise')
MIN_OBS, MAX_HANDS = 32, 96
PRIOR = (6,2,2)
RATES = tuple(f'{stat}_{a}' for stat in ('mean','max') for a in ACTIONS)
CROSSES = tuple(f'{k}_x_{r}' for k in ('high','low','pair','suited','limpers') for r in RATES)
FIELDS = dict(pooled=BASIC+EXTRA,context=BASIC+EXTRA+RATES,cross=BASIC+EXTRA+RATES+CROSSES)


def _players(ids):
    if (not isinstance(ids,list) or len(ids)!=6 or
            not all(isinstance(p,str) and 0<len(p)<=128 for p in ids) or len(set(ids))!=6):
        raise ValueError('Need six distinct player IDs')
    return ids


def profile(history):
    """Use pseudonyms only for matching seats, never as model inputs."""
    counts = np.zeros((6,3),dtype=int)
    if history is None:
        return counts
    if not isinstance(history,dict) or set(history)!={'hand_id','player_ids','hands'}:
        raise ValueError('Invalid opponent history')
    ids = _players(history['player_ids'])
    hands,now = history['hands'],history['hand_id']
    if type(now) is not int or now<0 or not isinstance(hands,list) or len(hands)>MAX_HANDS:
        raise ValueError('Invalid history length or hand ID')
    last = -1
    for hand in hands:
        if not isinstance(hand,dict) or set(hand)!={'hand_id','player_ids','button','first_actions'}:
            raise ValueError('Only public first actions are accepted')
        players = _players(hand['player_ids'])
        button,moves,num = hand['button'],hand['first_actions'],hand['hand_id']
        if (type(num) is not int or not last<num<now or type(button) is not int or not 0<=button<6
                or not isinstance(moves,list) or len(moves)!=5 or any(a not in ACTIONS for a in moves)):
            raise ValueError('Require ordered earlier hands and five actions from UTG through SB')
        last = num
        for i,move in enumerate(moves):
            p = players[(button+3+i)%6]
            if p in ids:
                counts[ids.index(p),ACTIONS.index(move)] += 1
    return counts


def upper(hits, n):
    """Wilson upper endpoint at 95%, before smoothing."""
    z = 1.96
    return (hits+.5*z*z+z*np.sqrt(hits*(1-hits/n)+.25*z*z))/(n+z*z)


def observation(state, counts):
    x = features(state,'interactions')
    limpers = [m['seat'] for m in state['action_log'][2:] if m['action']=='call']
    raw = counts[limpers]
    n = raw.sum(axis=1)
    guard = bool(min(n)>=MIN_OBS and np.any((upper(raw[:,2],n)<.15) | (upper(raw[:,0],n)<.35)))
    freq = (raw+PRIOR)/(n[:,None]+sum(PRIOR))
    rates = np.r_[freq.mean(axis=0),freq.max(axis=0)]
    return np.r_[x,rates,np.outer(x[[0,1,2,4,7]],rates).ravel()],guard


def adjustment(model, x, prior):
    q = predict(model,x[:len(model['fields'])])
    return (*update(prior,q),q)


class BlindHistoryPolicy:
    def __init__(self,path):
        path = Path(path).resolve()
        self.digest = digest(path)
        policy = read(path)
        base = _ref(policy['baseline'],path.parent)
        self.parent = RiverResponsePolicy(base)
        self.model = model = read(_ref(policy['model'],path.parent))
        if (policy['format']!=FORMAT or model['format']!=FORMAT or policy['seed']!=read(base)['seed']
                or model['mode'] not in ('context','cross') or tuple(model['fields'])!=FIELDS[model['mode']]
                or model['limits']!=[MAX_MOVE,MIN_EDGE,FULL_EDGE]):
            raise ValueError('Unexpected blind history policy')
        n = len(model['fields'])
        for key,shape in [('center',(n,)),('scale',(n,)),('coef',(n,2)),('intercept',(2,))]:
            if np.shape(model[key])!=shape or not np.isfinite(model[key]).all():
                raise ValueError('Invalid fitted parameters')
        if min(model['scale'])<=0:
            raise ValueError('Invalid feature scale')

    def decide(self,state,seed,counts=None):
        old = self.parent.decide(state,seed)
        if counts is None or not eligible(state):
            return old
        x,allowed = observation(state,counts)
        if not allowed:
            return old
        menu,prior = probabilities(state,old['distribution'])
        revised,best,rate,q = adjustment(self.model,x,prior)
        if not rate:
            return old
        dist = [dict(action=a,probability=float(p)) for a,p in zip(menu,revised,strict=True) if p>0.]
        action = old['action']
        if action!=menu[-1] and random.Random(f'blind-history:{seed}').random()<rate:
            action = menu[best]
        return dict(old,action=action,distribution=dist,policy_source=BACKEND,
                    blind_history_rate=rate,estimated_bb_over_check=q.tolist())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('policy',type=Path)
    policy = BlindHistoryPolicy(parser.parse_args().policy)
    with closing(Bridge()) as engine:
        for line in sys.stdin:
            try:
                if len(line)>1048576:
                    raise ValueError('Request exceeds 1 MiB')
                request = json.loads(line)
                if not isinstance(request,dict):
                    raise ValueError('Invalid request')
                counts = profile(request.pop('opponent_history',None))
                validate_request(request)
                state = engine.call(dict(request,op='replay'))
                reply = policy.decide(state,request.get('seed',0),counts)
                reply.update(backend=BACKEND,policy_manifest_sha256=policy.digest)
            except (ValueError,TypeError,KeyError,FloatingPointError) as err:
                reply = dict(ok=False,error=str(err))
            print(json.dumps(reply,allow_nan=False),flush=True)


if __name__=='__main__':
    main()
