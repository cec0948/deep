"""Register and collect paired river checks and bets using the actual December play route."""
import argparse
from contextlib import closing
import gzip
import hashlib
import json
from pathlib import Path

from collect_poker_river_call_continuation import Table, field
from collect_poker_river_quarter import opponent_for as quarter_opponent
from controlled_poker_refit import read, utc, verify_files
from fullhouse_runtime import BRIDGE, Bridge
from fullhouse_v3_common import PYTHON, ROOT, atomic_json, digest
from poker_river_checked_bet import BINS, EDGES, MAX_FRACTION, PARENT_MODEL
from poker_river_value_step import RiverValueStepPolicy
from run_poker_preflop_confirmation import run_jobs
from sample_poker_river_checked_bet import sample
from train_poker_flop_repair import sources

REL = Path('preflop-followup/480-v1/river-checked-bet-20261208')
STUDY, REPORT = ROOT/'artifacts'/REL, ROOT/'reports'/REL
PRIOR = STUDY.parent/'river-quarter-confirmation-20261201'
SCRIPT = Path(__file__).resolve()
SEEDS = (342, 343, 344)
TARGETS = {
    'train': {'pressure': 256, 'tight-value': 256, 'snapshot-420': 256},
    'holdout': {'public-fullhouse': 192, 'solverlike': 192,
                'fullhouse-river-pressure': 128, 'solverlike-river-tight-value': 128},
}


def opponent_for(split, group, seed):
    if group not in TARGETS[split]:
        raise ValueError(f'Unknown field {split}/{group}')
    if split == 'holdout':
        return quarter_opponent(group, seed)
    history, base, _, _, pool = sources(seed)
    opponent, river_sha = field(group, seed)
    reference = dict(river_sha256=river_sha, history=history['historical_selfplay_sha256'],
                     baseline=base['sha256'], router=digest(SCRIPT.with_name('collect_poker_river_call_continuation.py')))
    identity = hashlib.sha256(json.dumps(reference, sort_keys=True).encode()).hexdigest()
    return Table('train', None, opponent, pool), identity


def register():
    parent = read(PRIOR/'selection.json')
    play = read(PRIOR/'play-ready.json')
    backup = read(PRIOR/'backup-verification.json')
    if not (parent['complete'] and parent['evaluation_complete'] and parent['selected'] == 'candidate'
            and parent['backend'] == play['backend'] == 'river-value-step'
            and parent['model_sha256'] == PARENT_MODEL and play['selection_sha256'] == digest(PRIOR/'selection.json')
            and backup['restoration_verified'] and backup['verified_remote_size'] and backup['verified_owner_only']):
        raise ValueError('Deployed December 1 source or recovery receipt differs')
    for sid, ref in parent['policies'].items():
        verify_files({PRIOR/'play'/f'seed-{sid}'/'policy.json':ref['sha256'], ref['path']:ref['sha256']})
    files = [SCRIPT.name, 'poker_river_checked_bet.py', 'sample_poker_river_checked_bet.py',
             'fit_poker_river_checked_bet.py', 'poker_river_value_step.py', 'poker_river_call_learning.py',
             'collect_poker_river_call_continuation.py', 'collect_poker_river_quarter.py',
             'evaluate_poker_river_value_step_coverage.py', 'poker_reference_opponents.py',
             'poker_solverlike_opponent.py', 'train_poker_flop_repair.py']
    collection, opponents = {}, {}
    start = 2200000000
    for split, groups in TARGETS.items():
        ranges, opponents[split] = {}, {}
        for group in groups:
            ranges[group], opponents[split][group] = {}, {}
            for seed in SEEDS:
                ranges[group][str(seed)] = [start, start + 500000]
                start += 500000
                opponents[split][group][str(seed)] = opponent_for(split, group, seed)[1]
        collection[split] = dict(positions_per_cell=groups, ranges=ranges)
    spec = dict(study=REL.name, registered_utc=utc(), seeds=list(SEEDS),
                parent_selection_sha256=digest(PRIOR/'selection.json'), parent_model_sha256=PARENT_MODEL,
                parent_policy_sha256=parent['policy_sha256'], parent_backup_sha256=backup['sha256'],
                collection=collection, opponents=opponents, native_engine_sha256=digest(BRIDGE),
                sources={n:digest(SCRIPT.with_name(n)) for n in files},
                fit=dict(bins=list(BINS), equity_edges=list(EDGES), max_fraction=MAX_FRACTION,
                         bb_scale=2., confidence_z=1.96, minimum_stratum_rows=2,
                         objective='Per visible equity bin, learn from terminal bet minus check BB times the'
                                   ' incumbent check mass. Equal training field/seed strata. Set fraction to'
                                   ' clip((mean - 1.96*stratified_SE)/2,0,.5), or zero for a sparse bin.'),
                adoption=dict(primary_fields=['public-fullhouse','solverlike'],
                              mixed_fields=['fullhouse-river-pressure','solverlike-river-tight-value'],
                              primary_lower_95_bb_per_decision_above=0, primary_dealt_bb_per_100_above=0,
                              mixed_equal_field_dealt_bb_per_100_at_least=0, four_field_dealt_bb_per_100_above=0,
                              diagnostic='Uniform 25% shift to same legal bet, no role in adoption.'),
                unit='One original unique deal; deterministic seed and rotating hero; equal field/seed weights.',
                changes='Adjust original check mass only after opponent checks and hero can close the river.'
                        ' Bet is half current pot, rounded to a legal target. Evaluate all legal responses to'
                        ' terminal, respecting re-raises. Alternative actions use the same original cards.',
                limitations='Training includes river pressure/tight-value rules under historical earlier streets;'
                            'mixed holdout fields measure transfer to different pre-river distributions.')
    for folder in (STUDY, REPORT):
        folder.mkdir(parents=True, exist_ok=False)
        atomic_json(folder/'design.json',spec)
    return digest(STUDY/'design.json')


def design(sha):
    verify_files({STUDY/'design.json':sha, REPORT/'design.json':sha})
    spec = read(STUDY/'design.json')
    verify_files({SCRIPT.with_name(n):v for n,v in spec['sources'].items()})
    verify_files({BRIDGE:spec['native_engine_sha256'], PRIOR/'selection.json':spec['parent_selection_sha256']})
    return spec


def collect(sha, split, group, seed):
    spec = design(sha)
    sid = str(seed)
    opponent, identity = opponent_for(split, group, seed)
    if identity != spec['opponents'][split][group][sid]:
        raise ValueError('Opponent differs from registered field')
    ref = read(PRIOR/'selection.json')['policies'][sid]
    verify_files({ref['path']:spec['parent_policy_sha256'][sid]})
    parent = RiverValueStepPolicy(ref['path'])
    panel = spec['collection'][split]
    start, end = panel['ranges'][group][sid]
    target = panel['positions_per_cell'][group]
    folder = STUDY/split/group/f'seed-{sid}'
    folder.mkdir(parents=True)
    partial = folder/'positions.partial.gz'
    positions = 0
    with closing(Bridge()) as engine, gzip.open(partial,'xt',compresslevel=1) as stream:
        for offset, deal in enumerate(range(start, end)):
            hero = offset % 6
            if split == 'train':
                opponent.start_hand(deal,hero,seed)
            row = sample(engine, parent, opponent, deal, hero)
            if row is not None:
                row.update(group=group,split=split,seed=seed)
                stream.write(json.dumps(row,separators=(',',':'), allow_nan=False)+'\n')
                positions += 1
                if positions == target:
                    break
            if (offset+1)%5000 == 0:
                atomic_json(folder/'progress.json',dict(utc=utc(),attempted_deals=offset+1,positions=positions))
    if positions != target:
        atomic_json(folder/'range-exhausted.json',dict(attempted_deals=offset+1,positions=positions,target=target))
        raise ValueError(f'Final registered card reached with {positions}/{target} in {split}/{group}/{seed}')
    design(sha)
    raw = folder/'positions.jsonl.gz'
    partial.rename(raw)
    atomic_json(folder/'collection-complete.json',dict(
        complete=True,completed_utc=utc(),design_sha256=sha,split=split,group=group,seed=seed,
        first_card=start,last_card=deal,attempted_deals=offset+1,positions=positions,native_settlements=2*positions,
        opponent_sha256=identity,parent_policy_sha256=ref['sha256'],position_ledger_sha256=digest(raw)))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('action',choices=['register','collect'])
    p.add_argument('--design-sha')
    p.add_argument('--cell',nargs=3,metavar=('SPLIT','GROUP','SEED'))
    args = p.parse_args()
    if args.action == 'register':
        print(register())
        return
    spec = design(args.design_sha)
    if args.cell:
        split,group,seed = args.cell
        collect(args.design_sha,split,group,int(seed))
        return
    cells = [(split,group,str(s)) for split,groups in TARGETS.items() for group in groups for s in SEEDS]
    jobs = {'-'.join(cell):[str(PYTHON),str(SCRIPT),'collect','--design-sha',args.design_sha,'--cell',*cell]
            for cell in cells}
    with (STUDY/'collection.lock').open('x'):
        run_jobs(STUDY,jobs,4,'collection')
    receipts = [read(STUDY/part/group/f'seed-{s}'/'collection-complete.json') for part,group,s in cells]
    for folder in (STUDY,REPORT):
        atomic_json(folder/'collection-summary.json',dict(complete=True,completed_utc=utc(),cells=receipts,
                                                        design_sha256=args.design_sha))


if __name__ == '__main__':
    main()
