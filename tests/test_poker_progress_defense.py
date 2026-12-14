from pathlib import Path
import sys

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
from diagnose_poker_progress_defense import exposure, responses


@pytest.mark.parametrize(('actions', 'bucket'), [
    (['fold'] * 5, 'walk'),
    (['fold', 'call', 'fold', 'call', 'fold'], 'limped'),
    (['fold', 'raise', 'fold', 'fold', 'fold'], 'one_raise_alone'),
    (['call', 'raise', 'fold', 'fold', 'fold'], 'one_raise_multiway'),
    (['fold', 'raise', 'call', 'fold', 'fold'], 'one_raise_multiway'),
    (['fold', 'raise', 'call', 'raise', 'fold'], 'multiple_raises'),
])
def test_only_opponents_actions_define_exposure(actions, bucket):
    prefix = [dict(seat=s, kind=a) for s, a in zip([3, 4, 5, 0, 1], actions, strict=True)]
    assert exposure(prefix) == bucket
    with pytest.raises(ValueError):
        exposure(prefix + [dict(seat=2, kind='check')])


def test_unraised_pot_has_no_fold_baseline():
    assert responses('limped') == ('check', 'raise')
    assert 'fold' in responses('one_raise_alone')
