"""Register the river bet-restraint fit and collect a new, independently dealt holdout."""
import argparse
from contextlib import closing
import gzip
import json
from pathlib import Path

from collect_poker_river_checked_bet import PRIOR, SEEDS, STUDY as SOURCE, opponent_for
from controlled_poker_refit import read, utc, verify_files
from fullhouse_runtime import BRIDGE, Bridge
from fullhouse_v3_common import PYTHON, ROOT, atomic_json, digest
from poker_river_value_step import RiverValueStepPolicy
from run_poker_preflop_confirmation import run_jobs
from sample_poker_river_checked_bet import sample

REL = Path('preflop-followup/480-v1/river-bet-restraint-20261208')
STUDY, REPORT = ROOT/'artifacts'/REL, ROOT/'reports'/REL
SCRIPT = Path(__file__).resolve()
TARGETS = {'public-fullhouse': 256, 'solverlike': 256,
           'fullhouse-river-pressure': 160, 'solverlike-river-tight-value': 160}


def register():
    earlier = read(SOURCE/'design.json')
    result = read(SOURCE/'selection.json')
    if result['selected'] != 'parent' or not result['evaluation_complete']:
        raise ValueError('This follow-up presupposes the previous candidate was not selected.')
    parent = read(PRIOR/'selection.json')
    verify_files({PRIOR/'selection.json': earlier['parent_selection_sha256'],
                  BRIDGE: earlier['native_engine_sha256']})
    verify_files({SCRIPT.with_name(name):sha for name,sha in earlier['sources'].items()})
    train_sources = {}
    for field in earlier['collection']['train']['ranges']:
        for seed in SEEDS:
            folder = SOURCE/'train'/field/f'seed-{seed}'
            receipt = folder/'collection-complete.json'
            ledger = folder/'positions.jsonl.gz'
            ref = read(receipt)
            if ref['positions'] != 256 or not ref['complete']:
                raise ValueError('Incomplete original training cell')
            verify_files({ledger:ref['position_ledger_sha256']})
            train_sources[f'{field}/{seed}'] = dict(receipt_sha256=digest(receipt),ledger_sha256=digest(ledger))
    start = 2220000000
    if any(hi > start for panel in earlier['collection'].values() for group in panel['ranges'].values()
           for _,hi in group.values()):
        raise ValueError('The two studies must use nonoverlapping holdout cards')
    ranges, opponents = {}, {}
    for group in TARGETS:
        ranges[group], opponents[group] = {}, {}
        for seed in SEEDS:
            ranges[group][str(seed)] = [start,start+500000]
            start += 500000
            opponents[group][str(seed)] = opponent_for('holdout',group,seed)[1]
    fit = dict(earlier['fit'],active_bins=earlier['fit']['bins'][:2],
               objective='Move original exact half-pot bet mass to check only for first two equity bins. '
                         'Fit lower 95% per-stratum mean original target probability times (check-bet) BB / 2, '
                         'clipped to [0,.5]. Other bins remain zero.')
    adop = dict(earlier['adoption'],diagnostic='Move a fixed .25 of original exact bet mass to check in the two weak bins; diagnostic only.')
    files = (SCRIPT.name,'poker_river_bet_restraint.py','fit_poker_river_bet_restraint.py')
    spec = dict(study=REL.name,registered_utc=utc(),seeds=list(SEEDS),
                source_design_sha256=digest(SOURCE/'design.json'),source_selection_sha256=digest(SOURCE/'selection.json'),
                parent_model_sha256=parent['model_sha256'],parent_selection_sha256=digest(PRIOR/'selection.json'),
                parent_policy_sha256=parent['policy_sha256'],parent_backup_sha256=earlier['parent_backup_sha256'],
                native_engine_sha256=digest(BRIDGE),training_sources=train_sources,
                collection=dict(holdout=dict(positions_per_cell=TARGETS,ranges=ranges)),
                opponents=dict(holdout=opponents),sources={**earlier['sources'],**{n:digest(SCRIPT.with_name(n)) for n in files}},
                fit=fit,adoption=adop,unit=earlier['unit'],limitations=earlier['limitations'],
                changes='Adjust the exact half-pot bet after the opponent checks and hero closes the river. '
                        'Two decisions have independently computable terminal returns on one deal. '
                        'Previous test cards are excluded from fitting and all adoption estimates.')
    for folder in (STUDY,REPORT):
        folder.mkdir(parents=True,exist_ok=False)
        atomic_json(folder/'design.json',spec)
    return digest(STUDY/'design.json')


def design(sha):
    verify_files({STUDY/'design.json':sha,REPORT/'design.json':sha})
    spec = read(STUDY/'design.json')
    verify_files({SCRIPT.with_name(n):v for n,v in spec['sources'].items()})
    verify_files({PRIOR/'selection.json':spec['parent_selection_sha256'],BRIDGE:spec['native_engine_sha256'],
                  SOURCE/'design.json':spec['source_design_sha256'],SOURCE/'selection.json':spec['source_selection_sha256']})
    return spec


def collect(sha,group,seed):
    spec = design(sha)
    model = read(STUDY/'candidate.json')
    sid = str(seed)
    if not model['complete'] or model['design_sha256'] != sha:
        raise ValueError('Candidate must already be frozen')
    verify_files({model['model']['path']:model['model_sha256']})
    opp, identity = opponent_for('holdout',group,seed)
    if identity != spec['opponents']['holdout'][group][sid]:
        raise ValueError('Opponent differs from design')
    parent = read(PRIOR/'selection.json')['policies'][sid]
    verify_files({parent['path']:spec['parent_policy_sha256'][sid]})
    policy = RiverValueStepPolicy(parent['path'])
    panel = spec['collection']['holdout']
    start,end = panel['ranges'][group][sid]
    target = panel['positions_per_cell'][group]
    folder = STUDY/'holdout'/group/f'seed-{seed}'
    folder.mkdir(parents=True)
    partial = folder/'positions.partial.gz'
    positions = 0
    with closing(Bridge()) as engine,gzip.open(partial,'xt',compresslevel=1) as out:
        for offset,deal in enumerate(range(start,end)):
            row = sample(engine,policy,opp,deal,offset%6)
            if row is not None:
                row.update(split='holdout',group=group,seed=seed)
                out.write(json.dumps(row,separators=(',',':'),allow_nan=False)+'\n')
                positions += 1
                if positions == target:
                    break
    if positions != target:
        raise ValueError('Insufficient eligible decisions in registered envelope')
    raw = folder/'positions.jsonl.gz'
    partial.rename(raw)
    atomic_json(folder/'collection-complete.json',dict(complete=True,completed_utc=utc(),design_sha256=sha,
        split='holdout',group=group,seed=seed,first_card=start,last_card=deal,attempted_deals=offset+1,
        positions=positions,native_settlements=2*positions,opponent_sha256=identity,
        parent_policy_sha256=parent['sha256'],position_ledger_sha256=digest(raw)))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('action',choices=['register','collect'])
    p.add_argument('--design-sha')
    p.add_argument('--cell',nargs=2,metavar=('GROUP','SEED'))
    args = p.parse_args()
    if args.action == 'register':
        print(register())
    elif args.cell:
        collect(args.design_sha,args.cell[0],int(args.cell[1]))
    else:
        design(args.design_sha)
        cells = [(g,str(s)) for g in TARGETS for s in SEEDS]
        jobs = {f'{g}-{s}':[str(PYTHON),str(SCRIPT),'collect','--design-sha',args.design_sha,'--cell',g,s] for g,s in cells}
        with (STUDY/'collection.lock').open('x'):
            run_jobs(STUDY,jobs,4,'collection')
        receipts = [read(STUDY/'holdout'/g/f'seed-{s}'/'collection-complete.json') for g,s in cells]
        record = dict(complete=True,completed_utc=utc(),cells=receipts,design_sha256=args.design_sha)
        for folder in (STUDY,REPORT):
            atomic_json(folder/'collection-summary.json',record)


if __name__ == '__main__':
    main()
