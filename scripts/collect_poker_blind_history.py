"""Separate earlier public observations from fresh blind-option returns by table block."""
import argparse
from contextlib import closing
import gzip
import json
from pathlib import Path

from collect_poker_blind_option import (BB, PARENT_SHA, PRIOR, SEEDS, act, alternatives, opening,
                                        parent_path, replay, require, rollout, step)
from controlled_poker_refit import read, utc, verify_files
from evaluate_average_baseline import semantic_seed
from fullhouse_runtime import Bridge, Fullhouse
from fullhouse_v3_common import ROOT, PYTHON, atomic_json, digest
from poker_reference_opponents import ReferenceOpponent
from poker_river_response import RiverResponsePolicy
from poker_solverlike_opponent import SolverLikeOpponent
from run_poker_preflop_confirmation import run_jobs

NAME = 'blind-history-20261214'
STUDY, REPORT = (ROOT/d/'preflop-followup/480-v1'/NAME for d in ('artifacts','reports'))
LAST = STUDY.with_name('blind-option-20261214')
OBS, DEALS = 96, 256
PANELS = {'train':{'self':36,'self-pressure':36,'tight-self':40,'tight-pressure':32},
          'holdout':{'public-fullhouse':72,'tight-value':36,'public-solverlike':48,'public-pressure':48}}
PAIRS = ((1,3),(3,5),(1,5))
SCRIPT = Path(__file__).resolve()


def register():
    prior = read(LAST/'design.json')
    play = read(LAST/'play-ready.json')
    require(play['complete'] and play['selected']=='parent' and play['backend']=='river-response'
            and play['policy_sha256']==prior['parent_policies']
            and play['selection_sha256']==digest(LAST/'selection.json')
            and prior['parent_backup_sha256']==PARENT_SHA,'Prior play changed')
    sources = dict(prior['sources'])
    for path in (SCRIPT,SCRIPT.with_name('poker_blind_option.py'),SCRIPT.with_name('run_poker_preflop_confirmation.py'),
                 LAST/'design.json',LAST/'play-ready.json',LAST/'selection.json'):
        sources[str(path.relative_to(ROOT))] = digest(path)
    verify_files({ROOT/n:v for n,v in sources.items()})
    verify_files({parent_path(s):play['policy_sha256'][str(s)] for s in SEEDS})
    ranges = {}
    start = 2_350_000_000
    for part,groups in PANELS.items():
        ranges[part] = {}
        for g,count in groups.items():
            ranges[part][g] = {}
            for s in SEEDS:
                ranges[part][g][str(s)] = [start,start+count*(OBS+DEALS)]
                start += 100000
    design = dict(registered_utc=utc(),study=NAME,seeds=list(SEEDS),parent_backup_sha256=PARENT_SHA,
                  parent_policies=play['policy_sha256'],sources=sources,ranges=ranges,blocks=PANELS,
                  history_deals=OBS,test_deals_per_block=DEALS,training_pair=[0,4],test_pairs=PAIRS,
                  history='First preflop decision by each non-BB player in earlier hands with rotating button',
                  independent_unit='Separate table block. History fixed before drawing 256 fresh BB deals.',
                  fit=dict(modes=['context','cross'],control='pooled',ridge=.08,train_fraction=.75,
                           selection='Higher equal-cell validation BB/eligible decision. First mode wins ties.',
                           min_observations=32,prior_counts=[6,2,2],max_history=96,
                           guard='At least one limper has Wilson 95% upper raise < .15 or fold < .35',
                           max_move=.35,min_margin_bb=.15,full_margin_bb=1.5),
                  adoption=prior['adoption'],require_positive_validation=True,
                  comparisons='Paired candidate minus deployed policy. Pooled and gated controls for attribution only.',
                  denominator='100/6 times mean change per original BB deal; other seats unchanged')
    STUDY.mkdir(parents=True,exist_ok=False)
    REPORT.mkdir(parents=True,exist_ok=False)
    for d in (STUDY,REPORT):
        atomic_json(d/'design.json',design)
    return digest(STUDY/'design.json')


def verified(sha):
    verify_files({d/'design.json':sha for d in (STUDY,REPORT)})
    spec = read(STUDY/'design.json')
    verify_files({ROOT/n:v for n,v in spec['sources'].items()})
    verify_files({parent_path(s):spec['parent_policies'][str(s)] for s in SEEDS})
    spans = sorted(x for panel in spec['ranges'].values() for group in panel.values() for x in group.values())
    require(spec['blocks']==PANELS and len(spans)==24 and all(x<y for x,y in spans)
            and all(a[1]<=b[0] for a,b in zip(spans,spans[1:])),'Invalid sampling plan')
    return spec


def bots(group, seed):
    hero = RiverResponsePolicy(parent_path(seed))
    main = Fullhouse() if group.startswith('public-') else (hero if group.startswith('self')
            else ReferenceOpponent('tight-value'))
    special = (ReferenceOpponent('pressure') if group.endswith('-pressure') else
               SolverLikeOpponent() if group.endswith('-solverlike') else hero if group=='tight-self' else main)
    return hero,main,special


def lineup(group, i, policies):
    hero,main,special = policies
    if group=='self-pressure':
        seats = (0,4)
    elif group.startswith('tight-'):
        seats = (0,) if i%2==0 else (4,)
    else:
        seats = PAIRS[i%len(PAIRS)]
    return [hero if s==BB else special if s in seats else main for s in range(6)]


def history(engine, table, start):
    hands = []
    for offset in range(OBS):
        card,button = start+offset,offset%6
        state = engine.call(dict(op='reset',seed=card,button=button))
        actions = []
        for j in range(5):
            require(state['seat_to_act']==(button+3+j)%6 and state['street']=='preflop','Bad first orbit')
            move = act(table,state,card)
            require(move['kind'] in ('raise','call','fold'),'Not a paid decision')
            actions.append(move['kind'])
            state = step(engine,move)
        # Subsequent betting cannot affect the five observations. No cards, chip
        # returns, simulated alternatives or policy identities enter this log.
        hands.append(actions)
    return hands


def block_start(spec, part, group, seed, block):
    a,b = spec['ranges'][part][group][str(seed)]
    require(b-a==(OBS+DEALS)*PANELS[part][group] and 0<=block<PANELS[part][group],'Bad block index')
    return a+(OBS+DEALS)*block


def collect(sha,part,group,seed):
    spec = verified(sha)
    policies = bots(group,seed)
    folder = STUDY/part/group/f'seed-{seed}'
    folder.mkdir(parents=True,exist_ok=False)
    raw = folder/'blocks.jsonl.gz'
    reached = 0
    count = PANELS[part][group]
    with closing(Bridge()) as engine, gzip.open(raw,'xt') as out:
        for i in range(count):
            first = block_start(spec,part,group,seed,i)
            table = lineup(group,i,policies)
            past = history(engine,table,first)
            rows = []
            for card in range(first+OBS,first+OBS+DEALS):
                state,prefix = opening(engine,table,card)
                if state is None:
                    continue
                reply = table[BB].decide(state,semantic_seed(card,BB,state))
                paths = []
                for k,move in enumerate(alternatives(state)):
                    if k:
                        require(replay(engine,card,prefix)==state,'Blind state changed')
                    paths.append(rollout(engine,table,card,move))
                rows.append(dict(card=card,state=state,prefix=prefix,distribution=reply['distribution'],paths=paths))
            record = dict(block=i,first=first,past=past,positions=rows)
            out.write(json.dumps(record,separators=(',',':'),allow_nan=False)+'\n')
            reached += len(rows)
            atomic_json(folder/'progress.json',dict(utc=utc(),blocks=i+1,eligible=reached))
    require(reached>0,'No exposure')
    atomic_json(folder/'receipt.json',dict(complete=True,utc=utc(),design_sha256=sha,part=part,group=group,
                seed=seed,blocks=count,history_deals=OBS*count,scanned=DEALS*count,eligible=reached,
                ledger_sha256=digest(raw)))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('part',choices=['register',*PANELS])
    parser.add_argument('--sha')
    parser.add_argument('--cell',nargs=2)
    args = parser.parse_args()
    part = args.part
    if part=='register':
        print(register())
        return
    if args.cell:
        collect(args.sha,part,args.cell[0],int(args.cell[1]))
        return
    verified(args.sha)
    if part=='holdout':
        fit = read(STUDY/'candidate.json')
        require(fit['design_sha256']==args.sha and fit['complete'],'Freeze training first')
    order = sorted(PANELS[part],key=PANELS[part].get,reverse=True)
    jobs = {f'{g}-{s}':[str(PYTHON),str(SCRIPT),part,'--sha',args.sha,'--cell',g,str(s)]
            for g in order for s in SEEDS}
    with (STUDY/f'{part}.lock').open('x'):
        run_jobs(STUDY,jobs,4,part)
    verified(args.sha)
    cells = [read(STUDY/part/g/f'seed-{s}'/'receipt.json') for g in PANELS[part] for s in SEEDS]
    result = dict(complete=True,completed_utc=utc(),cells=cells,design_sha256=args.sha)
    for folder in (STUDY,REPORT):
        atomic_json(folder/f'{part}-summary.json',result)


if __name__=='__main__':
    main()
