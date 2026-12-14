"""Freeze train/validation/test populations and collect naturally reached closing river bets."""
import argparse
from contextlib import closing
import gzip
import json
from pathlib import Path

from collect_poker_river_calls import sample
from collect_poker_river_call_continuation import Table
from collect_poker_river_checked_bet import PRIOR, SEEDS, opponent_for
from controlled_poker_refit import read, utc, verify_files
from fullhouse_runtime import BRIDGE, Bridge
from fullhouse_v3_common import ROOT, PYTHON, atomic_json, digest
from poker_river_value_step import RiverValueStepPolicy
from run_poker_preflop_confirmation import run_jobs


REL = Path('preflop-followup/480-v1/river-response-20261214')
STUDY, REPORT = ROOT/'artifacts'/REL, ROOT/'reports'/REL
SCRIPT = Path(__file__).resolve()
ARCHIVED = PRIOR.parent/'river-value-step-20261201'/'design.json'
PANELS = {
    'train': {'tight-value': 160, 'pressure': 160, 'snapshot-420': 160},
    'holdout': {'public-fullhouse': 384, 'solverlike': 384,
                'fullhouse-river-pressure': 384, 'solverlike-river-tight-value': 384},
}


def register():
    parent = read(PRIOR/'selection.json')
    backup = read(PRIOR/'backup-verification.json')
    if (parent['backend'] != 'river-value-step' or parent['selected'] != 'candidate'
            or not parent['evaluation_complete'] or not backup['restoration_verified']
            or not backup['verified_remote_size'] or not backup['verified_owner_only']):
        raise ValueError('Unverified parent policy')
    for sid,ref in parent['policies'].items():
        verify_files({ref['path']:ref['sha256'], PRIOR/'play'/f'seed-{sid}'/'policy.json':ref['sha256']})
    verify_files({ROOT/'reports'/ARCHIVED.relative_to(ROOT/'artifacts'):digest(ARCHIVED)})
    sources = [SCRIPT.name, 'collect_poker_river_calls.py', 'collect_poker_river_checked_bet.py',
               'collect_poker_river_quarter.py','collect_poker_river_call_continuation.py',
               'poker_river_call_learning.py','poker_river_call_diverse.py','poker_river_dominance.py',
               'poker_river_value_step.py','fit_poker_diverse_river_calls.py',
               'evaluate_poker_river_value_step_coverage.py','train_poker_flop_repair.py']
    collection, opponents = {}, {}
    start = 2_270_000_000
    for split, groups in PANELS.items():
        panel, identities = {}, {}
        for group in groups:
            panel[group], identities[group] = {}, {}
            for seed in SEEDS:
                panel[group][str(seed)] = [start, start+500_000]
                identities[group][str(seed)] = opponent_for(split,group,seed)[1]
                start += 500_000
        collection[split] = dict(positions_per_cell=groups, ranges=panel)
        opponents[split] = identities
    spec = dict(study=REL.name, registered_utc=utc(), seeds=list(SEEDS), parent_backup_sha256=backup['sha256'],
                parent_model_sha256=parent['model_sha256'], parent_policy_sha256=parent['policy_sha256'],
                parent_selection_sha256=digest(PRIOR/'selection.json'), native_engine_sha256=digest(BRIDGE),
                sources={name:digest(SCRIPT.with_name(name)) for name in sources},
                collection=collection, opponents=opponents, training_reference_sha256=digest(ARCHIVED),
                fit=dict(archive_rows=3840, new_fit_rows_per_cell=96, validation_rows_per_cell=64,
                         base='Warm start from the showdown equity estimator of the December 1 policy.',
                         candidates=['uniform','sqrt_pot'], fraction=.5,threshold=.05,
                         weighting='Half old training, half fresh fit. Equal cells within each. Uniform or square '
                                   'root of final pot inside cell. Same residual logistic objective as November 27.',
                         selection='Smallest mean binary cross entropy over the last 64 fresh hands per training '
                                   'cell. First in list wins ties. Do not refit after selection.',
                         policy='Move half the opposite passive probability if absolute equity edge exceeds .05. '
                                'Preserve raises, provably profitable calls, earlier decisions and other pots.'),
                adoption=dict(primary_fields=list(PANELS['holdout'])[:2], mixed_fields=list(PANELS['holdout'])[2:],
                              primary_lower_95_bb_per_decision_above=0, primary_dealt_bb_per_100_above=0,
                              mixed_equal_field_dealt_bb_per_100_at_least=0, four_field_dealt_bb_per_100_above=0,
                              diagnostic='Same 50% step with incumbent equity estimates. No selection on final cards.'),
                unit='Unique original deal. Equal weights for fields and seeds, fixed eligible counts.',
                scope='Heads-up first river wager in a six-seat game. Mixed tables reuse training river rules '
                      'with new earlier streets. No new global self-play iterations.')
    for folder in (STUDY,REPORT):
        folder.mkdir(parents=True)
        atomic_json(folder/'design.json',spec)
    return digest(STUDY/'design.json')


def design(sha):
    verify_files({STUDY/'design.json':sha,REPORT/'design.json':sha})
    spec = read(STUDY/'design.json')
    verify_files({SCRIPT.with_name(n):v for n,v in spec['sources'].items()})
    verify_files({BRIDGE:spec['native_engine_sha256'], PRIOR/'selection.json':spec['parent_selection_sha256'],
                  ARCHIVED:spec['training_reference_sha256']})
    return spec


def collect(sha, split, group, seed):
    spec = design(sha)
    if split == 'holdout':
        frozen = read(STUDY/'candidate.json')
        if frozen['design_sha256'] != sha or not frozen['complete']:
            raise ValueError('Candidate must be frozen before final evaluation')
        verify_files({frozen['model']['path']:frozen['model_sha256']})
        verify_files({SCRIPT.with_name(n):v for n,v in frozen['sources'].items()})
    ref = read(PRIOR/'selection.json')['policies'][str(seed)]
    verify_files({ref['path']:spec['parent_policy_sha256'][str(seed)]})
    incumbent = RiverValueStepPolicy(ref['path'])
    opponent, identity = opponent_for(split,group,seed)
    if identity != spec['opponents'][split][group][str(seed)]:
        raise ValueError('Unregistered opponent')
    if split == 'train':
        table = opponent
        table.hero_policy = incumbent
    else:
        table = Table(split,incumbent,opponent,None)
    panel = spec['collection'][split]
    start, stop = panel['ranges'][group][str(seed)]
    count = panel['positions_per_cell'][group]
    folder = STUDY/split/group/f'seed-{seed}'
    folder.mkdir(parents=True)
    partial = folder/'positions.partial.gz'
    positions = 0
    with closing(Bridge()) as engine, gzip.open(partial,'xt',compresslevel=1) as stream:
        for offset,deal in enumerate(range(start,stop)):
            hero = offset%6
            table.start_hand(deal,hero,seed)
            row = sample(engine,table,incumbent,table,deal,hero)
            if row is not None:
                if row.pop('v1_distribution') != row['parent_distribution']:
                    raise ValueError('Parent distribution changed on repeated protection')
                row.update(seed=seed,split=split,group=group)
                stream.write(json.dumps(row,separators=(',',':'),allow_nan=False)+'\n')
                positions += 1
                if positions == count:
                    break
            if (offset+1)%5000 == 0:
                atomic_json(folder/'progress.json',dict(utc=utc(),positions=positions,attempted_deals=offset+1))
    if positions != count:
        raise ValueError('Registered envelope exhausted')
    raw = folder/'positions.jsonl.gz'
    partial.rename(raw)
    atomic_json(folder/'collection-complete.json',dict(complete=True,completed_utc=utc(),design_sha256=sha,
        group=group,seed=seed,split=split,positions=positions,native_settlements=2*positions,
        first_card=start,last_card=deal,attempted_deals=offset+1,position_ledger_sha256=digest(raw),
        parent_policy_sha256=ref['sha256'],opponent_sha256=identity))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action',choices=['register',*PANELS])
    parser.add_argument('--design-sha')
    parser.add_argument('--workers',type=int,choices=(1,2,3,4),default=2)
    parser.add_argument('--cell',nargs=2)
    args = parser.parse_args()
    if args.action == 'register':
        print(register())
        return
    if args.cell:
        collect(args.design_sha,args.action,args.cell[0],int(args.cell[1]))
        return
    spec = design(args.design_sha)
    split = args.action
    cells = [(g,str(s)) for s in SEEDS for g in spec['collection'][split]['ranges']]
    jobs = {f'{g}-{s}':[str(PYTHON),str(SCRIPT),split,'--design-sha',args.design_sha,'--cell',g,s] for g,s in cells}
    with (STUDY/f'{split}.lock').open('x'):
        run_jobs(STUDY,jobs,args.workers,split)
    design(args.design_sha)
    splits = list(PANELS) if split=='holdout' else ['train']
    records = [read(STUDY/part/g/f'seed-{s}'/'collection-complete.json')
               for part in splits for g in PANELS[part] for s in SEEDS]
    result = dict(complete=True,completed_utc=utc(),cells=records,design_sha256=args.design_sha)
    for folder in (STUDY,REPORT):
        atomic_json(folder/('collection-summary.json' if split=='holdout' else 'train-summary.json'),result)


if __name__ == '__main__':
    main()
