"""Register a payoff-based river learning run and collect fresh full-table test deals."""
import argparse
from contextlib import closing
import gzip
import json
from pathlib import Path

from collect_poker_river_call_continuation import Table, field
from collect_poker_river_calls import sample
from controlled_poker_refit import read, utc, verify_files
from fullhouse_runtime import BRIDGE, Bridge
from fullhouse_v3_common import PYTHON, ROOT, atomic_json, digest
from poker_river_call_diverse import DiverseRiverCallPolicy
from run_poker_preflop_confirmation import run_jobs

REL = Path('preflop-followup/480-v1/river-value-step-20261201')
STUDY, REPORT = ROOT / 'artifacts' / REL, ROOT / 'reports' / REL
PRIOR = STUDY.parent / 'river-call-continuation-20261127'
RECALIBRATION = STUDY.parent / 'river-call-recalibration-20261127'
SEEDS = (342, 343, 344)
FIELDS = ('public-fullhouse', 'solverlike', 'pressure')
SCRIPT = Path(__file__).resolve()


def register():
    training = {}
    for source, groups in ((PRIOR, ('pressure', 'snapshot-420', 'tight-value')),
                           (RECALIBRATION, ('mixed-price-pressure', 'snapshot-420'))):
        for group in groups:
            for seed in SEEDS:
                ledger = source / 'train' / group / f'seed-{seed}' / 'positions.jsonl.gz'
                receipt = ledger.with_name('collection-complete.json')
                row = read(receipt)
                design_sha = digest(source / 'design.json')
                if (not row['complete'] or row['positions'] != 256 or row['split'] != 'train'
                        or row['group'] != group or row['seed'] != seed or row['design_sha256'] != design_sha):
                    raise ValueError('Training provenance differs from fixed panel')
                verify_files({ledger: row['position_ledger_sha256']})
                training[str(ledger.relative_to(STUDY.parent))] = dict(
                    ledger_sha256=digest(ledger), receipt_sha256=digest(receipt), design_sha256=design_sha)

    refs = read(PRIOR / 'selection.json')['policies']
    parent_model = digest(PRIOR / 'models/model.json')
    if (parent_model != 'd3d97fa79158dbc09d0a561505bc23970673db2204a68bdce1f3283a7ae1677d'
            or read(PRIOR / 'play-ready.json')['backend'] != 'river-call-continuation'):
        raise ValueError('Unexpected selected parent')
    verify_files({v['path']: v['sha256'] for v in refs.values()})
    pins = [SCRIPT.name, 'collect_poker_river_call_continuation.py', 'collect_poker_river_calls.py',
            'poker_river_call_diverse.py', 'poker_river_call_learning.py', 'poker_river_dominance.py',
            'poker_reference_opponents.py', 'poker_solverlike_opponent.py']
    ranges = {}
    start = 2140000000
    for group in FIELDS:
        ranges[group] = {}
        for seed in SEEDS:
            ranges[group][str(seed)] = [start, start + 250000]
            start += 250000
    spec = dict(study=REL.name, registered_utc=utc(), seeds=list(SEEDS), training_ledgers=training,
                parent_selection_sha256=digest(PRIOR / 'selection.json'), parent_model_sha256=parent_model,
                parent_policy_sha256={s: p['sha256'] for s, p in refs.items()},
                parent_backup_sha256=read(PRIOR / 'backup-ready.json')['sha256'],
                collection_source_sha256={n: digest(SCRIPT.with_name(n)) for n in pins},
                native_engine_sha256=digest(BRIDGE), opponents={g: field(g, SEEDS[0])[1] for g in FIELDS},
                collection={'holdout': dict(positions_per_cell=256, ranges=ranges,
                                            original_deals='Disjoint per seed and opponent, rotating hero seat')},
                fit=dict(rows=3840, strata=15, confidence_z=1.96, moderate_edge=.05, strong_edge=.15,
                         bins=['call_moderate', 'call_strong', 'fold_moderate', 'fold_strong'],
                         max_fraction=.35, bb_scale=5, minimum_stratum_rows=2,
                         objective='Fraction of remaining opposite passive mass. Within each direction/edge bin,'
                         ' learn from directional call-minus-fold BB times opposite probability under the selected'
                         ' parent. Equal weights per training stratum. Clip the stratified lower bound / 5 to'
                         ' [0,.35]. Set zero if any stratum has fewer than two bin observations.'),
                adoption=dict(primary_fields=list(FIELDS[:2]), stress_field=FIELDS[2],
                              primary_lower_95_bb_per_eligible_above=0,
                              primary_bb_per_100_dealt_above=0, stress_mean_bb_per_eligible_at_least=0,
                              stress_training_overlap='Same river pressure rules, different pre-river lineup',
                              attribution='Also score a fixed .25 residual shift in the same direction and gate.'
                              ' Diagnostic only; never used to choose candidate.'),
                scope='Only first heads-up river closing call/fold; preserve sampled raises and guaranteed calls.')
    for directory in (STUDY, REPORT):
        directory.mkdir(parents=True, exist_ok=False)
        atomic_json(directory / 'design.json', spec)
    return digest(STUDY / 'design.json')


def design(sha):
    verify_files({STUDY / 'design.json': sha, REPORT / 'design.json': sha})
    spec = read(STUDY / 'design.json')
    verify_files({SCRIPT.with_name(n): h for n, h in spec['collection_source_sha256'].items()})
    verify_files({BRIDGE: spec['native_engine_sha256']})
    return spec


def collect(sha, group, seed):
    spec = design(sha)
    cfg = spec['collection']['holdout']
    start, stop = cfg['ranges'][group][str(seed)]
    verify_files({PRIOR / 'selection.json': spec['parent_selection_sha256']})
    ref = read(PRIOR / 'selection.json')['policies'][str(seed)]
    verify_files({ref['path']: spec['parent_policy_sha256'][str(seed)]})
    parent = DiverseRiverCallPolicy(ref['path'])
    opponent, opponent_sha = field(group, seed)
    if opponent_sha != spec['opponents'][group]:
        raise ValueError('Incorrect holdout opponent')
    table = Table('holdout', parent, opponent, None)
    folder = STUDY / 'holdout' / group / f'seed-{seed}'
    folder.mkdir(parents=True)
    partial = folder / 'positions.partial.gz'
    n = 0
    with closing(Bridge()) as engine, gzip.open(partial, 'xt', compresslevel=1) as stream:
        for offset, deal in enumerate(range(start, stop)):
            hero = offset % 6
            table.start_hand(deal, hero, seed)
            row = sample(engine, table, parent, table, deal, hero)
            if row is not None:
                if row.pop('v1_distribution') != row['parent_distribution']:
                    raise ValueError('Collector changed the selected policy')
                row.update(split='holdout', group=group, seed=seed)
                stream.write(json.dumps(row, separators=(',', ':'), allow_nan=False) + '\n')
                n += 1
                if n == cfg['positions_per_cell']:
                    break
            if (offset + 1) % 2000 == 0:
                atomic_json(folder / 'progress.json', dict(utc=utc(), attempted_deals=offset+1, positions=n))
    if n != cfg['positions_per_cell']:
        raise ValueError(f'Insufficient observations at end of {group}/{seed} range')
    design(sha)
    raw = folder / 'positions.jsonl.gz'
    partial.rename(raw)
    atomic_json(folder / 'collection-complete.json', dict(
        complete=True, completed_utc=utc(), design_sha256=sha, seed=seed, split='holdout', group=group,
        positions=n, attempted_deals=offset+1, first_card=start, last_card=deal,
        native_settlements=2*n, opponent_sha256=opponent_sha, parent_policy_sha256=ref['sha256'],
        position_ledger_sha256=digest(raw)))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('operation', choices=['register', 'collect'])
    parser.add_argument('--design-sha')
    parser.add_argument('--cell', nargs=2, metavar=('FIELD', 'SEED'))
    args = parser.parse_args()
    if args.operation == 'register':
        print(register())
        return
    spec = design(args.design_sha)
    if args.cell:
        collect(args.design_sha, args.cell[0], int(args.cell[1]))
        return
    jobs = {f'{g}-{s}': [str(PYTHON), str(SCRIPT), 'collect', '--design-sha', args.design_sha,
                          '--cell', g, str(s)] for g in FIELDS for s in spec['seeds']}
    with (STUDY / 'collection.lock').open('x'):
        run_jobs(STUDY, jobs, 3, 'collection')
    receipts = [read(STUDY / 'holdout' / g / f'seed-{s}' / 'collection-complete.json')
                for g in FIELDS for s in spec['seeds']]
    for folder in (STUDY, REPORT):
        atomic_json(folder / 'collection-summary.json', dict(complete=True, completed_utc=utc(),
                    design_sha256=args.design_sha, cells=receipts))


if __name__ == '__main__':
    main()
