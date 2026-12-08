"""Learn when to check instead of an existing half-pot bet, on frozen training hands."""
import argparse
from contextlib import closing
import gzip
import json
import math
import os
from pathlib import Path
import tempfile

from collect_poker_river_bet_restraint import PRIOR, REPORT, SOURCE, STUDY, design
from controlled_poker_refit import read, utc, verify_files
from evaluate_average_baseline import semantic_seed
from fit_poker_river_checked_bet import BB_SCALE, CHIPS_PER_BB, FIELDS, check_outcomes
from fullhouse_runtime import Bridge
from fullhouse_v3_common import atomic_json, digest
from poker_preflop_specialist import file_ref
from poker_river_bet_restraint import FORMAT, RiverBetRestraintPolicy
from poker_river_checked_bet import BINS, EDGES, MAX_FRACTION, bet_action, bucket
from poker_river_value_step import RiverValueStepPolicy
from score_poker_river_continuation import equal_cell_summary


SEEDS = (342, 343, 344)
ACTIVE_BINS = BINS[:2]


def train_cell(engine, spec, original, group, seed, parent, seen):
    sid = str(seed)
    name = f'{group}/{seed}'
    panel = original['collection']['train']
    start, stop = panel['ranges'][group][sid]
    count = panel['positions_per_cell'][group]
    folder = SOURCE/'train'/group/f'seed-{seed}'
    ledger = folder/'positions.jsonl.gz'
    receipt_file = folder/'collection-complete.json'
    source = spec['training_sources'][name]
    verify_files({receipt_file: source['receipt_sha256'], ledger: source['ledger_sha256']})
    receipt = read(receipt_file)
    if (not receipt['complete'] or receipt['positions'] != count or count != 256 or receipt['split'] != 'train'
            or receipt['group'] != group or receipt['seed'] != seed or receipt['first_card'] != start
            or receipt['position_ledger_sha256'] != source['ledger_sha256']
            or receipt['native_settlements'] != 2*count or receipt['design_sha256'] != spec['source_design_sha256']
            or receipt['opponent_sha256'] != original['opponents']['train'][group][sid]
            or receipt['parent_policy_sha256'] != spec['parent_policy_sha256'][sid]):
        raise ValueError(f'Unverified training inputs for {name}')

    values = {key: [] for key in BINS}
    with_target = {key: 0 for key in BINS}
    last = start-1
    with gzip.open(ledger, 'rt') as stream:
        for row in map(json.loads, stream):
            deal, hero = row['deal_seed'], row['hero']
            if (not last < deal < stop or deal in seen or hero != (deal-start)%6 or row['seed'] != seed
                    or row['split'] != 'train' or row['group'] != group):
                raise ValueError('Incorrect original deal, seat or stratum')
            seen.add(deal)
            last = deal
            state, bet_minus_check = check_outcomes(engine, row, hero)
            key = bucket(state)
            answer = parent.decide(state, semantic_seed(deal, hero, state))
            distribution = answer['distribution']
            if key != row['bucket'] or distribution != row['parent_distribution']:
                raise ValueError('Public equity bin or deployed policy changed')
            target = bet_action(state)
            # Other legal bet sizes and checks must contribute exactly zero source mass.
            mass = math.fsum(action['probability'] for action in distribution if action['action'] == target)
            if not 0. <= mass <= 1.:
                raise ValueError('Invalid parent half-pot bet probability')
            values[key].append(-mass * bet_minus_check / CHIPS_PER_BB)
            with_target[key] += int(mass > 0.)
    if (sum(map(len, values.values())) != count or last != receipt['last_card']
            or last - start + 1 != receipt['attempted_deals']):
        raise ValueError('Incomplete training cell')
    return values, with_target


def freeze_policies(spec, refs, fractions):
    dest = STUDY/'models'
    model = dict(format=FORMAT, equity_edges=EDGES, max_fraction=MAX_FRACTION,
                 fractions=fractions, parent_model_sha256=spec['parent_model_sha256'])
    with tempfile.TemporaryDirectory(dir=STUDY) as tmp:
        staged = Path(tmp)/'models'
        staged.mkdir()
        atomic_json(staged/'model.json', model)
        checksum = digest(staged/'model.json')
        for seed in SEEDS:
            sid = str(seed)
            folder = staged/f'seed-{seed}'
            folder.mkdir()
            parent = refs[sid]
            baseline = dict(path=os.path.relpath(parent['path'], dest/folder.name), sha256=parent['sha256'])
            atomic_json(folder/'policy.json', dict(format=FORMAT, seed=seed, baseline=baseline,
                                                   model=dict(path='../model.json', sha256=checksum)))
        os.rename(staged, dest)
    policies = {str(s): file_ref(dest/f'seed-{s}'/'policy.json') for s in SEEDS}
    for ref in policies.values():
        if RiverBetRestraintPolicy(ref['path']).fractions != fractions:
            raise ValueError('Reloaded deployment policy has different learned fractions')
    return file_ref(dest/'model.json'), policies


def fit(sha):
    spec = design(sha)
    cfg = spec['fit']
    sources = {f'{g}/{s}' for g in FIELDS for s in SEEDS}
    if (tuple(spec['seeds']) != SEEDS or set(spec['training_sources']) != sources
            or tuple(cfg['bins']) != BINS or tuple(cfg['active_bins']) != ACTIVE_BINS
            or tuple(cfg['equity_edges']) != EDGES or cfg['max_fraction'] != MAX_FRACTION
            or cfg['bb_scale'] != BB_SCALE or cfg['confidence_z'] != 1.96 or cfg['minimum_stratum_rows'] != 2):
        raise ValueError('Design and implemented training plan differ')
    verify_files({PRIOR/'selection.json': spec['parent_selection_sha256'],
                  SOURCE/'design.json': spec['source_design_sha256']})
    original = read(SOURCE/'design.json')
    parent = read(PRIOR/'selection.json')
    if (not parent['complete'] or not parent['evaluation_complete'] or parent['backend'] != 'river-value-step'
            or parent['selected'] != 'candidate' or parent['model_sha256'] != spec['parent_model_sha256']
            or parent['policy_sha256'] != spec['parent_policy_sha256']
            or original['parent_selection_sha256'] != spec['parent_selection_sha256']):
        raise ValueError('Incorrect or changed deployed parent')
    refs = parent['policies']
    verify_files({ref['path']: spec['parent_policy_sha256'][sid] for sid, ref in refs.items()})

    cells, positive_mass, seen = {}, {}, set()
    with closing(Bridge()) as engine:
        for seed in SEEDS:
            policy = RiverValueStepPolicy(refs[str(seed)]['path'])
            for group in FIELDS:
                name = f'{group}/{seed}'
                cells[name], positive_mass[name] = train_cell(engine, spec, original, group, seed, policy, seen)
    if len(seen) != 2304:
        raise ValueError('Incomplete set of training hands')
    fractions, estimates = {}, {}
    for key in BINS:
        rows = [cell[key] for cell in cells.values()]
        estimated = key in ACTIVE_BINS and min(map(len, rows)) >= 2
        stats = equal_cell_summary(rows) if estimated else None
        fractions[key] = min(MAX_FRACTION, max(0., stats['lower']/BB_SCALE)) if estimated else 0.
        estimates[key] = dict(eligible_for_fit=key in ACTIVE_BINS, fraction=fractions[key], full_step_gain_bb=stats,
                              rows=sum(map(len, rows)), with_half_pot_bet=sum(v[key] for v in positive_mass.values()),
                              per_cell_counts={n: len(cell[key]) for n, cell in cells.items()})
    model, manifests = freeze_policies(spec, refs, fractions)
    source = Path(__file__)
    files = (source, source.with_name('fit_poker_river_checked_bet.py'),
             source.with_name('poker_river_bet_restraint.py'), source.with_name('poker_river_checked_bet.py'))
    record = dict(complete=True, frozen_utc=utc(), design_sha256=sha, source_design_sha256=spec['source_design_sha256'],
                  model_sha256=model['sha256'], parent_model_sha256=spec['parent_model_sha256'],
                  policy_sha256={s: p['sha256'] for s,p in manifests.items()}, training_positions=len(seen),
                  training_strata=len(cells), native_settlements=2*len(seen), new_training_deals=0,
                  new_selfplay_iterations=0, fractions=fractions, bins=estimates, training_sources=spec['training_sources'],
                  sources={p.name: digest(p) for p in files})
    atomic_json(REPORT/'candidate.json', record)
    atomic_json(STUDY/'candidate.json', dict(record, model=model, policies=manifests))
    return dict(model_sha256=model['sha256'], training_positions=len(seen), fractions=fractions)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--design-sha', required=True)
    args = parser.parse_args()
    with (STUDY/'fit.lock').open('x'):
        print(json.dumps(fit(args.design_sha), allow_nan=False))
