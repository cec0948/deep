from pathlib import Path
import sys

import numpy as np
import pytest

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from poker_blind_history import (BlindHistoryPolicy, FIELDS, observation, profile, upper)
from score_poker_blind_history import assess, paired_stats
from train_poker_blind_history import public_history
from test_poker_blind_option import root


def past():
    return public_history({'past':[['call','fold','raise','fold','call'] for _ in range(96)]})


def test_relocates_and_ignores_unmatched_players():
    log = past()
    assert np.all(profile(log)==[32,32,16])
    log['hands'] = log['hands'][:1]
    log['player_ids'] = ['p3','unseen','p2','p4','p1','p5']
    assert profile(log).tolist()==[[0,1,0],[0,0,0],[0,0,0],[1,0,0],[0,1,0],[0,0,1]]
    assert not profile(None).any()


@pytest.mark.parametrize('case',['future','repeat','extra','extra_move','invalid','duplicate','overlong'])
def test_bad_history(case):
    h = past()
    hand = h['hands'][-1]
    if case=='future':
        hand['hand_id']=h['hand_id']
    elif case=='repeat':
        hand['hand_id']-=1
    elif case=='extra':
        hand['cards']=['Ad','Jd']
    elif case=='extra_move':
        hand['first_actions'].append('fold')
    elif case=='invalid':
        hand['first_actions'][0]='check'
    elif case=='duplicate':
        hand['player_ids']=['p1']*6
    else:
        h['hands'].append(hand)
    with pytest.raises(ValueError):
        profile(h)


def test_uses_only_limpers_and_requires_support_for_each():
    counts = np.tile([40,20,20],(6,1))
    x,guard = observation(root(),counts)
    assert not guard and len(x)==len(FIELDS['cross'])
    counts[3] = [80,0,0]
    assert np.array_equal(x,observation(root(),counts)[0])
    counts[4] = [80,0,0]
    assert observation(root(),counts)[1]
    counts[1] = [20,10,1]
    assert not observation(root(),counts)[1]
    counts[1,0]+=1
    assert observation(root(),counts)[1]
    assert upper(0,32)==pytest.approx(1.96**2/(32+1.96**2))
    counts[4] = [8,24,48]
    assert observation(root(),counts)[1]


def test_empty_or_short_or_ineligible_passes_through_unchanged():
    bot = object.__new__(BlindHistoryPolicy)
    unchanged = object()
    class Parent:
        def decide(self,state,seed):
            return unchanged
    bot.parent = Parent()
    for counts in (None,profile(None),np.tile([0,30,1],(6,1)),np.tile([40,20,20],(6,1))):
        assert bot.decide(root(),1,counts) is unchanged
    assert bot.decide(dict(root(),street='flop'),1,np.tile([80,0,0],(6,1))) is unchanged


def test_cluster_denominator_and_empty_blocks():
    stats = paired_stats([0.,3.,-1.],[0,2,2])
    assert stats['mean']==pytest.approx(.5)
    assert stats['variance_of_mean']==pytest.approx(4/3/(4/3)**2)
    assert stats['observed_contribution_bb_per_100']==pytest.approx(2*100/(6*256*3))
    assert stats['contribution_variance']==pytest.approx(np.var([0,3,-1],ddof=1)/3*(100/1536)**2)
    with pytest.raises(ValueError):
        paired_stats([0.,0.],[0,0])


def test_gate_cannot_be_overridden_by_mixed_wins():
    from score_poker_blind_history import CONTRASTS
    names = ['a','b','c','d']
    spec = dict(parent_policies={},adoption=dict(primary=names[:2],mixed=names[2:],
                primary_lower_95_bb_per_decision_above=0,primary_dealt_bb_per_100_above=0,
                mixed_dealt_bb_per_100_at_least=0,four_field_dealt_bb_per_100_above=0))
    fit = dict(positive_validation=True,policy_sha256={})
    cells = [dict(group=g,seed=s,scanned=512,eligible=8,changed=6,guard_passed=6,independent_blocks=2,
                  old_probabilities=[1,0,0,0],new_probabilities=[0,1,0,0],raise_minus_check_bb=[1,2],
                  **paired_stats([1,1] if g in names[2:] else [0,0],[4,4]),
                  controls={k:paired_stats([0,0],[4,4]) for k in CONTRASTS})
             for g in names for s in [342,343,344]]
    assert assess(spec,fit,cells)['selected']=='parent'
    for c in cells:
        c.update(paired_stats([1,1],[4,4]))
    assert assess(spec,fit,cells)['backend']=='blind-history'
    assert assess(spec,dict(fit,positive_validation=False),cells)['selected']=='parent'


def test_guard_weights_reuse_control_without_unintended_interactions():
    from confirm_poker_blind_guard import guarded
    from poker_blind_option import predict
    from train_poker_blind_history import fit_model

    counts = np.tile([75,4,1],(6,1))
    a,on = observation(root(),counts)
    b,other = observation(root(),np.tile([4,30,46],(6,1)))
    c,_ = observation(dict(root(),your_cards=['2c','8d']),counts)
    assert on and other
    model = fit_model(np.stack([a,c]),np.array([[1.,3.],[-2.,-3.]]),np.array([.5,.5]),'pooled',.08)
    guard = guarded(model)
    for v in (a,b,c):
        assert predict(guard,v[:len(guard['fields'])])==pytest.approx(predict(model,v[:len(model['fields'])]))
    assert predict(guard,a[:len(guard['fields'])])==pytest.approx(predict(guard,b[:len(guard['fields'])]))
    with pytest.raises(ValueError):
        guarded(guard)


def test_guard_only_full_passthrough_and_optional_change():
    from poker_blind_history import adjustment
    from poker_blind_option import probabilities
    from poker_river_runtime import legal_menu

    state = root()
    menu = list(legal_menu(state).values())
    dist = [dict(action=move,probability=.25) for move in menu]
    class Parent:
        def decide(self,state,seed):
            return dict(action=menu[-1],distribution=dist)
    bot = object.__new__(BlindHistoryPolicy)
    bot.parent = Parent()
    n = len(FIELDS['context'])
    bot.model = dict(fields=FIELDS['context'],center=[0.]*n,scale=[1.]*n,
                     intercept=[3.,-.2],coef=[[0.,0.]]*n)
    old = bot.parent.decide(state,0)
    assert bot.decide(state,0,profile(None))==old
    counts = np.tile([80,0,0],(6,1))
    new = bot.decide(state,0,counts)
    assert new['action']==menu[-1] and new['distribution']!=dist
    _,p = probabilities(state,new['distribution'])
    assert p[-1]==.25 and p[1]>.25
    assert p==pytest.approx(adjustment(bot.model,observation(state,counts)[0],np.full(4,.25))[0])


def test_hand_reordering_and_rotating_seats():
    h = past()
    for i,hand in enumerate(h['hands']):
        hand['player_ids'] = [f'alias{(j-i)%6}' for j in range(6)]
    h['player_ids'] = [f'alias{j}' for j in range(6)]
    assert profile(h).tolist()==[[96,0,0],[0,96,0],[0,0,0],[0,96,0],[96,0,0],[0,0,96]]
    h['hands'].reverse()
    with pytest.raises(ValueError):
        profile(h)
