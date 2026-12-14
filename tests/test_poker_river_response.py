from pathlib import Path
import sys

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
import poker_river_response as response
from train_poker_river_response import log_loss, weights


def test_old_and_new_receive_equal_total_weight_with_large_pots():
    small = (None, 0, 100)
    large = (None, 1, 900)
    old = [[small, large], [large]]
    fresh = [[small, large]]
    assert weights(old, fresh, 'uniform') == pytest.approx([.125, .125, .25, .25, .25])
    assert weights(old, fresh, 'sqrt_pot') == pytest.approx([.0625, .1875, .25, .125, .375])


def test_validation_uses_same_visible_estimator_as_play():
    model = dict(center=[0., 2.], scale=[2., 1.], coefficients=[.5, -.5], intercept=-.25)
    x = np.asarray([[1., 2.], [-1., 1.]])
    assert [response.logits(model, row) for row in x] == pytest.approx([1., -1.])
    assert log_loss(model, x, np.asarray([1., 0.])) == pytest.approx(np.log1p(np.exp(-1)))


def test_response_respects_close_decisions_and_protected_calls(monkeypatch):
    original = dict(action={'kind':'fold'}, distribution=[
        dict(action={'kind':'fold'}, probability=.6),dict(action={'kind':'raise','to':850}, probability=.4)])
    policy = response.RiverResponsePolicy.__new__(response.RiverResponsePolicy)
    policy.parent = type('Fixed', (), {'decide': lambda *_: original})()
    policy.model = dict(fraction=.5,threshold=.05,calibration={})
    monkeypatch.setattr(response, 'eligible', lambda _: True)
    monkeypatch.setattr(response, 'closing_call_floor', lambda _: 0)
    monkeypatch.setattr(response, 'features', lambda _: None)
    monkeypatch.setattr(response, 'logits', lambda *_: 0.)
    state = dict(pot=110,amount_owed=100)
    assert policy.decide(state, 13) is original
    state['pot'] = 400
    result = policy.decide(state, 13)
    assert {r['action']['kind']:r['probability'] for r in result['distribution']} == pytest.approx(
        {'fold':.3, 'call':.3, 'raise':.4})
    monkeypatch.setattr(response, 'closing_call_floor', lambda _: 1)
    assert policy.decide(state, 13) is original


def test_unfavorable_price_moves_call_mass_to_fold_without_touching_the_parent(monkeypatch):
    original = dict(action={'kind':'call'}, distribution=[
        dict(action={'kind':'call'}, probability=.8), dict(action={'kind':'raise','to':850}, probability=.2)])
    policy = response.RiverResponsePolicy.__new__(response.RiverResponsePolicy)
    policy.parent = type('Fixed', (), {'decide': lambda *_: original})()
    policy.model = dict(fraction=.5, threshold=.05, calibration={})
    monkeypatch.setattr(response, 'eligible', lambda state: state.get('river'))
    monkeypatch.setattr(response, 'closing_call_floor', lambda _: 0)
    monkeypatch.setattr(response, 'features', lambda _: None)
    monkeypatch.setattr(response, 'logits', lambda *_: -3.)
    assert policy.decide({}, 17) is original
    state = dict(river=True, pot=300, amount_owed=100)
    changed = policy.decide(state, 17)
    assert changed == policy.decide(state, 17)
    assert {r['action']['kind']:r['probability'] for r in changed['distribution']} == pytest.approx(
        {'fold':.4, 'call':.4, 'raise':.2})
    assert original['distribution'][0]['probability'] == .8


def test_gates_do_not_allow_one_favorable_field_to_override_a_failed_check():
    from score_poker_river_response import gates

    def accepted(primary=1., lower=.01, mixed=0., overall=.5):
        def effect(x):
            return dict(observed_contribution_bb_per_100=x)
        return all(gates(dict(effect(primary), lower=lower), effect(mixed), effect(overall)).values())

    assert accepted()
    assert not accepted(lower=0.)
    assert not accepted(mixed=-.0001)
    assert not accepted(primary=0.)
    assert not accepted(overall=0.)
