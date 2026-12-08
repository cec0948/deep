"""Fit chip-return-based river bet probabilities from new training hands."""
import argparse
from contextlib import closing
import gzip
import json
import math
import os
from pathlib import Path
import tempfile

from collect_poker_river_checked_bet import PRIOR, REPORT, SEEDS, STUDY, design
from controlled_poker_refit import read, utc, verify_files
from evaluate_average_baseline import semantic_seed
from fullhouse_runtime import Bridge
from fullhouse_v3_common import atomic_json, digest
from poker_preflop_specialist import file_ref
from poker_river_checked_bet import (
    BINS, EDGES, FORMAT, MAX_FRACTION, CheckedRiverBetPolicy, bet_action, bucket, eligible,
)
from poker_river_value_step import RiverValueStepPolicy
from score_poker_river_continuation import equal_cell_summary


FIELDS = ('pressure', 'tight-value', 'snapshot-420')
BB_SCALE = 2.
CHIPS_PER_BB = 100


def replay_root(engine, row):
    state = engine.call(dict(op='reset', seed=row['deal_seed'], button=0))
    for action in row['prefix']:
        if state['seat_to_act'] != action['seat'] or state['terminal']:
            raise ValueError('Incorrect betting sequence in training hand')
        state = engine.call(dict(op='step', action=action))
    if state != row['root_observation'] or not eligible(state):
        raise ValueError('Training observation differs from the replayed river')
    return state


def check_outcomes(engine, row, hero):
    root = replay_root(engine, row)
    if root['seat_to_act'] != hero:
        raise ValueError('Training observation belongs to a different hero')
    action = bet_action(root)
    if action != row['bet_action']:
        raise ValueError('Training bet differs from the registered public sizing')
    check = engine.call(dict(op='step', action=dict(kind='check', seat=hero)))
    replay_root(engine, row)
    bet = engine.call(dict(op='step', action=dict(action, seat=hero)))
    for move in row['bet_continuation']:
        if bet['terminal'] or bet['seat_to_act'] != move['seat']:
            raise ValueError('Continuation action after termination or out of turn')
        bet = engine.call(dict(op='step', action=move))
    for name, state in (('check', check), ('bet', bet)):
        utilities = state.get('utilities')
        if (not state['terminal'] or not isinstance(utilities, list) or len(utilities) != 6
                or sum(utilities) != 0 or utilities != row[f'{name}_terminal_utilities']
                or utilities[hero] != row[f'{name}_utility_chips']):
            raise ValueError(f'Invalid native {name} settlement')
    difference = bet['utilities'][hero] - check['utilities'][hero]
    if difference != row['bet_minus_check_chips']:
        raise ValueError('Training difference is not the paired terminal chip gain')
    return root, difference


def training_cell(engine, sha, spec, group, seed, parent, seen):
    sid = str(seed)
    panel = spec['collection']['train']
    start, stop = panel['ranges'][group][sid]
    count = panel['positions_per_cell'][group]
    directory = STUDY / 'train' / group / f'seed-{seed}'
    ledger = directory / 'positions.jsonl.gz'
    receipt_path = directory / 'collection-complete.json'
    receipt = read(receipt_path)
    if (not receipt['complete'] or receipt['positions'] != count or receipt['native_settlements'] != 2 * count
            or receipt['design_sha256'] != sha or receipt['first_card'] != start
            or receipt['group'] != group or receipt['split'] != 'train' or receipt['seed'] != seed
            or receipt['parent_policy_sha256'] != spec['parent_policy_sha256'][sid]
            or receipt['opponent_sha256'] != spec['opponents']['train'][group][sid]):
        raise ValueError(f'Invalid provenance for training cell {group}/{seed}')
    verify_files({ledger: receipt['position_ledger_sha256']})
    groups = {key: [] for key in BINS}
    last = start - 1
    with gzip.open(ledger, 'rt') as stream:
        for row in map(json.loads, stream):
            deal, hero = row['deal_seed'], row['hero']
            if (row['split'] != 'train' or row['group'] != group or row['seed'] != seed
                    or not last < deal < stop or deal in seen or hero != (deal - start) % 6):
                raise ValueError('Incorrect seed, seat or group in training ledger')
            seen.add(deal)
            last = deal
            state, chips = check_outcomes(engine, row, hero)
            key = bucket(state)
            answer = parent.decide(state, semantic_seed(deal, hero, state))
            check_prob = math.fsum(item['probability'] for item in answer['distribution']
                                   if item['action']['kind'] == 'check')
            if (key != row['bucket'] or answer['distribution'] != row['parent_distribution']
                    or not math.isclose(check_prob, row['check_probability'], abs_tol=1.e-12, rel_tol=0.)
                    or not 0 <= check_prob <= 1.):
                raise ValueError('Training public bucket or parent action probabilities changed')
            groups[key].append(check_prob * chips / CHIPS_PER_BB)
    if (sum(map(len, groups.values())) != count or last != receipt['last_card']
            or last - start + 1 != receipt['attempted_deals']):
        raise ValueError('Training root count or range does not match the cell receipt')
    return groups, dict(receipt_sha256=digest(receipt_path), ledger_sha256=receipt['position_ledger_sha256'])


def save_model(spec, refs, fractions):
    model = dict(format=FORMAT, parent_model_sha256=spec['parent_model_sha256'],
                 equity_edges=EDGES, max_fraction=MAX_FRACTION, fractions=fractions)
    destination = STUDY / 'models'
    with tempfile.TemporaryDirectory(dir=STUDY) as temporary:
        staged = Path(temporary) / 'models'
        staged.mkdir()
        atomic_json(staged / 'model.json', model)
        checksum = digest(staged / 'model.json')
        for seed in SEEDS:
            directory = staged / f'seed-{seed}'
            directory.mkdir()
            parent = refs[str(seed)]
            baseline = dict(path=os.path.relpath(parent['path'], destination/directory.name),
                            sha256=parent['sha256'])
            atomic_json(directory/'policy.json', dict(format=FORMAT, seed=seed, baseline=baseline,
                        model=dict(path='../model.json', sha256=checksum)))
        os.rename(staged, destination)
    policies = {str(s): file_ref(destination/f'seed-{s}'/'policy.json') for s in SEEDS}
    for policy in policies.values():
        CheckedRiverBetPolicy(policy['path'])
    return file_ref(destination/'model.json'), policies


def fit(sha):
    spec = design(sha)
    cfg = spec['fit']
    panel = spec['collection']['train']
    if (tuple(cfg['bins']) != BINS or tuple(cfg['equity_edges']) != EDGES
            or cfg['max_fraction'] != MAX_FRACTION or cfg['bb_scale'] != BB_SCALE
            or cfg['confidence_z'] != 1.96 or cfg['minimum_stratum_rows'] != 2
            or set(panel['ranges']) != set(FIELDS) or tuple(spec['seeds']) != tuple(SEEDS)
            or any(panel['positions_per_cell'][g] != 256 for g in FIELDS)):
        raise ValueError('Training implementation differs from the registered design')
    verify_files({PRIOR/'selection.json': spec['parent_selection_sha256']})
    parent = read(PRIOR/'selection.json')
    if (not parent['complete'] or not parent['evaluation_complete'] or parent['selected'] != 'candidate'
            or parent['backend'] != 'river-value-step' or parent['model_sha256'] != spec['parent_model_sha256']
            or parent['policy_sha256'] != spec['parent_policy_sha256']):
        raise ValueError('Incorrect source policy for river betting')
    refs = parent['policies']
    verify_files({ref['path']: spec['parent_policy_sha256'][sid] for sid, ref in refs.items()})
    cells, receipts, seen = {}, {}, set()
    with closing(Bridge()) as engine:
        for seed in SEEDS:
            policy = RiverValueStepPolicy(refs[str(seed)]['path'])
            for group in FIELDS:
                name = f'{group}/{seed}'
                cells[name], receipts[name] = training_cell(engine, sha, spec, group, seed, policy, seen)
    if len(seen) != 2304:
        raise ValueError('Incomplete set of independent training hands')
    fractions, estimates = {}, {}
    for key in BINS:
        strata = [g[key] for g in cells.values()]
        estimate = equal_cell_summary(strata) if min(map(len, strata)) >= 2 else None
        fractions[key] = min(MAX_FRACTION, max(0., estimate['lower'] / BB_SCALE)) if estimate else 0.
        estimates[key] = dict(per_cell_counts={n: len(g[key]) for n, g in cells.items()},
                              full_step_gain_bb=estimate, fraction=fractions[key])
    model, policies = save_model(spec, refs, fractions)
    source = Path(__file__)
    result = dict(complete=True, frozen_utc=utc(), design_sha256=sha,
                  parent_model_sha256=spec['parent_model_sha256'], model_sha256=model['sha256'],
                  policy_sha256={s: p['sha256'] for s,p in policies.items()},
                  training_positions=len(seen), training_strata=len(cells), native_settlements=2*len(seen),
                  new_selfplay_iterations=0, fractions=fractions, bins=estimates, training_sources=receipts,
                  sources={p.name: digest(p) for p in (source, source.with_name('poker_river_checked_bet.py'))})
    atomic_json(REPORT/'candidate.json', result)
    atomic_json(STUDY/'candidate.json', dict(result, model=model, policies=policies))
    return dict(model_sha256=model['sha256'], training_positions=len(seen), fractions=fractions)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--design-sha', required=True)
    args = parser.parse_args()
    with (STUDY/'fit.lock').open('x'):
        print(json.dumps(fit(args.design_sha), allow_nan=False))
