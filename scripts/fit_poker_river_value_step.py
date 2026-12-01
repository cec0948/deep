"""Fit four bounded action amounts on pre-registered river training decisions."""
import argparse
import gzip
import json
import os
from pathlib import Path
import tempfile

from audit_poker_river_call_learning import payouts
from collect_poker_river_value_step import PRIOR, REPORT, STUDY, design
from controlled_poker_refit import read, utc, verify_files
from evaluate_average_baseline import semantic_seed
from fullhouse_v3_common import atomic_json, digest
from poker_preflop_specialist import file_ref
from poker_river_call_diverse import DiverseRiverCallPolicy, EDGE
from poker_river_call_learning import eligible
from poker_river_value_step import BINS, FORMAT, MAX_FRACTION, STRONG_EDGE, RiverValueStepPolicy, direction_bin
from score_poker_river_call_learning import CALL, FOLD, distribution
from score_poker_river_continuation import equal_cell_summary


RECALIBRATION = 'river-call-recalibration-20261127'
GROUPS = {PRIOR.name: ('tight-value', 'pressure', 'snapshot-420'),
          RECALIBRATION: ('mixed-price-pressure', 'snapshot-420')}
VALUE_SCALE_BB = 5.


def collect_bin_values(source, group, seed, pinned, policy, seen):
    study = PRIOR.parent/source
    folder = study/'train'/group/f'seed-{seed}'
    receipt_path = folder/'collection-complete.json'
    ledger = folder/'positions.jsonl.gz'
    verify_files({study/'design.json': pinned['design_sha256'], receipt_path: pinned['receipt_sha256'],
                  ledger: pinned['ledger_sha256']})
    spec = read(study/'design.json')
    receipt = read(receipt_path)
    config = spec['collection']['train']
    if source == PRIOR.name:
        bounds = config['by_group'][group][str(seed)]
        start, stop = bounds['start'], bounds['limit']
        native_actions = receipt['forced_terminal_actions']
        n = config['positions_per_seed_group']
    else:
        start, stop = config['ranges'][group][str(seed)]
        native_actions = receipt['native_settlements']
        n = config['positions_per_cell']
    if (not receipt['complete'] or n != 256 or receipt['positions'] != n or native_actions != 2*n
            or receipt['split'] != 'train' or receipt['group'] != group or receipt['seed'] != seed
            or receipt['design_sha256'] != pinned['design_sha256'] or receipt['first_card'] != start
            or receipt['parent_policy_sha256'] != spec['parent_policy_sha256'][str(seed)]
            or receipt['position_ledger_sha256'] != pinned['ledger_sha256']):
        raise ValueError(f'Invalid source receipt for {folder}')
    values = {bucket: [] for bucket in BINS}
    count, previous = 0, start-1
    with gzip.open(ledger, 'rt') as stream:
        for row in map(json.loads, stream):
            state, deal = row['root_observation'], row['deal_seed']
            if (row['split'] != 'train' or row['group'] != group or row['seed'] != seed
                    or not previous < deal < stop or deal in seen or not eligible(state)
                    or state['seat_to_act'] != row['hero'] or row['hero'] != (deal-start)%6):
                raise ValueError(f'Invalid or duplicate training decision at {deal}')
            count += 1
            seen.add(deal)
            previous = deal
            # Independently reconstruct both utilities from the actual ranked
            # hands and pot contributions, including ties and odd chips.
            payouts(row)
            bucket = direction_bin(policy, state)
            if bucket is None:
                continue
            nonce = semantic_seed(deal, row['hero'], state)
            reply = policy.decide(state, nonce)
            probs = distribution(state, reply)
            chips = row['call_minus_fold_chips']
            if bucket.startswith('call'):
                gain_bb = probs.get(FOLD, 0.) * chips / 100.
            else:
                gain_bb = -probs.get(CALL, 0.) * chips / 100.
            values[bucket].append(gain_bb)
    if count != n or previous != receipt['last_card'] or previous-start+1 != receipt['attempted_deals']:
        raise ValueError(f'Incomplete training cell {folder}')
    return values


def write_manifests(spec, refs, fractions):
    model = dict(format=FORMAT, source_model_sha256=spec['parent_model_sha256'], minimum_edge=EDGE,
                 strong_edge=STRONG_EDGE, max_fraction=MAX_FRACTION, fractions=fractions)
    target = STUDY/'models'
    with tempfile.TemporaryDirectory(dir=STUDY) as tmp:
        staged = Path(tmp)/'models'
        staged.mkdir()
        atomic_json(staged/'model.json', model)
        checksum = digest(staged/'model.json')
        for seed in spec['seeds']:
            folder = staged/f'seed-{seed}'
            folder.mkdir()
            parent = refs[str(seed)]
            baseline = dict(path=os.path.relpath(parent['path'], target/folder.name), sha256=parent['sha256'])
            atomic_json(folder/'policy.json', dict(format=FORMAT, seed=seed, baseline=baseline,
                                                    model=dict(path='../model.json', sha256=checksum)))
        os.rename(staged, target)
    manifests = {str(seed): file_ref(target/f'seed-{seed}'/'policy.json') for seed in spec['seeds']}
    for ref in manifests.values():
        if RiverValueStepPolicy(ref['path']).digest != ref['sha256']:
            raise ValueError('Frozen value steps failed to restore')
    return file_ref(target/'model.json'), manifests


def fit(sha):
    spec = design(sha)
    config = spec['fit']
    if (config['moderate_edge'] != EDGE or config['strong_edge'] != STRONG_EDGE
            or config['max_fraction'] != MAX_FRACTION or config['bb_scale'] != VALUE_SCALE_BB
            or config['confidence_z'] != 1.96 or tuple(config['bins']) != BINS
            or config['rows'] != 3840 or config['strata'] != 15 or config['minimum_stratum_rows'] != 2):
        raise ValueError('Learner differs from the registered training design')
    selection = PRIOR/'selection.json'
    verify_files({selection: spec['parent_selection_sha256']})
    chosen = read(selection)
    if (chosen['backend'] != 'river-call-continuation' or chosen['selected'] != 'candidate'
            or not chosen['complete'] or chosen['model_sha256'] != spec['parent_model_sha256']
            or chosen['policy_sha256'] != spec['parent_policy_sha256'] or spec['seeds'] != [342,343,344]):
        raise ValueError('Selected baseline provenance mismatch')
    refs = chosen['policies']
    verify_files({ref['path']: spec['parent_policy_sha256'][sid] for sid,ref in refs.items()})
    policies = {sid: DiverseRiverCallPolicy(ref['path']) for sid,ref in refs.items()}
    sources = {f'{source}/train/{group}/seed-{seed}/positions.jsonl.gz': (source,group,seed)
               for source,groups in GROUPS.items() for group in groups for seed in spec['seeds']}
    if set(sources) != set(spec['training_ledgers']):
        raise ValueError('Expected exactly the fifteen pre-registered training cells')
    seen = set()
    cells = {}
    for rel,(source,group,seed) in sources.items():
        cells[rel] = collect_bin_values(source, group, seed, spec['training_ledgers'][rel],
                                        policies[str(seed)], seen)
    if len(seen) != 3840:
        raise ValueError('Wrong number of unique original training deals')
    fractions, estimates = {}, {}
    for bucket in BINS:
        strata = [cell[bucket] for cell in cells.values()]
        estimate = equal_cell_summary(strata) if min(map(len, strata)) >= 2 else None
        fractions[bucket] = max(0., min(MAX_FRACTION, estimate['lower']/VALUE_SCALE_BB)) if estimate else 0.
        estimates[bucket] = dict(per_cell_counts={name: len(cell[bucket]) for name,cell in cells.items()},
                                 full_step_gain_bb=estimate, fraction=fractions[bucket])
    model, manifests = write_manifests(spec, refs, fractions)
    record = dict(complete=True, frozen_utc=utc(), design_sha256=sha, parent_model_sha256=spec['parent_model_sha256'],
                  model_sha256=model['sha256'], policy_sha256={sid: ref['sha256'] for sid,ref in manifests.items()},
                  training_positions=len(seen), training_strata=len(cells), bins=estimates,
                  sources={p.name: digest(p) for p in (Path(__file__), Path(__file__).with_name('poker_river_value_step.py'))})
    atomic_json(REPORT/'candidate.json', record)
    atomic_json(STUDY/'candidate.json', dict(record, model=model, policies=manifests))
    return dict(model_sha256=model['sha256'], training_positions=len(seen), fractions=fractions)


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--design-sha', required=True)
    args = cli.parse_args()
    with (STUDY/'fit.lock').open('x'):
        print(json.dumps(fit(args.design_sha), allow_nan=False))
