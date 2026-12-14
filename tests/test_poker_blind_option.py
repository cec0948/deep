from pathlib import Path
import sys

import numpy as np
import pytest

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from poker_blind_option import eligible, features, predict, probabilities, update
from score_poker_blind_option import aggregate
from train_poker_blind_option import fit_model


def root(dealer=0):
    actions = ['small_blind','big_blind','fold','call','fold','fold','call']
    log = [dict(seat=(dealer+i)%6,action=a) for i,a in enumerate(actions,1)]
    return dict(terminal=False,dealer=dealer,seat_to_act=(dealer+2)%6,street='preflop',can_check=True,
                amount_owed=0,current_bet=100,raise_bounds=[200,10000],pot=300,your_bet_this_street=100,
                action_log=log,community_cards=[],your_cards=['Ad','Jd'],
                players=[dict(stack=9900,bet_this_street=100) for _ in range(6)])


@pytest.mark.parametrize('dealer',range(6))
def test_rotation_and_private_cards(dealer):
    s = root(dealer)
    assert eligible(s)
    changed = dict(s,opponent_cards=['As','Ah'],your_cards=['Jc','Ac'])
    assert np.array_equal(features(changed,'interactions'),features(root(),'interactions'))


def test_no_change_when_raised_unopened_or_later():
    s = root()
    assert not eligible(dict(s,street='flop'))
    assert not eligible(dict(s,amount_owed=100))
    assert not eligible(dict(s,seat_to_act=1))
    assert not eligible(dict(s,action_log=s['action_log']+[dict(seat=2,action='check')]))
    s['action_log'][3]['action']='raise'
    assert not eligible(s)
    s['action_log'][3]['action']=s['action_log'][-1]['action']='fold'
    assert not eligible(s)


def test_update_has_bounded_transfer_no_change_to_all_in():
    a = np.array([.1,.3,.4,.2])
    assert update(a,np.array([0.,.13,0.]))[2]==0
    b,i,rate = update(a,np.array([0.,-10.,-8.]))
    assert i==0 and rate==.35 and b[3]==a[3]
    assert b==pytest.approx([.345,.195,.26,.2])
    assert a.tolist()==[.1,.3,.4,.2]
    assert update(np.array([0.,0.,0.,1.]),np.zeros(3))[2]==0
    with pytest.raises(ValueError):
        update(a,np.array([0.,np.nan,0.]))


def test_invalid_distribution_rejected():
    with pytest.raises(ValueError):
        probabilities(root(),[dict(action=dict(kind='check'),probability=.9)])


def test_fit_learns_which_action_beats_check():
    observations = np.stack([features(root(),'linear'),features(dict(root(),your_cards=['2c','7d']),'linear')])
    odds = np.array([[3.,4.],[-1.,-4.]])
    model = fit_model(observations,odds,np.array([.5,.5]),'linear',.025)
    assert np.argmax(predict(model,observations[0]))==2
    assert np.argmax(predict(model,observations[1]))==0


def test_equal_weight_independent_of_coverage():
    def cell(n,gain):
        return dict(scanned=100,eligible=n,changed=n,mean=gain,variance_of_mean=1.,
                    observed_contribution_bb_per_100=gain*n/6.,contribution_variance=4.,
                    old_probabilities=[1,0,0,0],new_probabilities=[0,1,0,0],raise_minus_check_bb=[1,0])
    r = aggregate([cell(5,2.),cell(50,-1.)])
    assert r['mean']==pytest.approx(.5)
    assert r['observed_contribution_bb_per_100']==pytest.approx(-40./12)
    assert r['lower']==pytest.approx(.5-1.96/np.sqrt(2))
