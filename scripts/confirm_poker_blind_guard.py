"""Independent confirmation of the previously diagnostic, history-gated pooled model."""
import argparse
from contextlib import closing
import gzip
import json
from pathlib import Path

import numpy as np

import collect_poker_blind_history as source
from collect_poker_blind_history import (BB, DEALS, OBS, SEEDS, alternatives, bots, history, lineup,
                                        opening, parent_path, replay, require, rollout)
from controlled_poker_refit import read, utc, verify_files
from evaluate_average_baseline import semantic_seed
from fullhouse_runtime import Bridge
from fullhouse_v3_common import ROOT, PYTHON, atomic_json, digest
from poker_blind_history import FIELDS, FORMAT, BlindHistoryPolicy, observation
from poker_preflop_specialist import file_ref
from run_poker_preflop_confirmation import run_jobs
from score_poker_blind_history import frozen
from train_poker_blind_history import blocks, gain, receipts

NAME = 'blind-guard-20261214'
STUDY, REPORT = (d.with_name(NAME) for d in (source.STUDY,source.REPORT))
SCRIPT = Path(__file__).resolve()
PANEL = dict(source.PANELS['holdout'])
PANEL['tight-value'] = 108


def model_path(seed):
    return STUDY/f'models/seed-{seed}/policy.json'


def guarded(pooled):
    """Express the pooled predictor in the same runtime with zero history coefficients."""
    require(pooled['mode']=='pooled' and tuple(pooled['fields'])==FIELDS['pooled'],'Not the frozen control')
    padding = len(FIELDS['context'])-len(FIELDS['pooled'])
    return dict(pooled,mode='context',fields=list(FIELDS['context']),guard_only=True,
                center=pooled['center']+[0.]*padding,scale=pooled['scale']+[1.]*padding,
                coef=pooled['coef']+[[0.,0.]]*padding)


def validation(spec,sha,model):
    scores = {}
    for item in receipts(sha,'train'):
        gains = []
        for block,counts,records in blocks(spec,sha,item):
            if block['block']<int(item['blocks']*spec['fit']['train_fraction']):
                continue
            for row,prior,pay in records:
                x,active = observation(row['state'],counts)
                gains.append(gain(model,x,prior,pay,active))
        scores[f"{item['group']}/{item['seed']}"] = float(np.mean(gains))
    return scores


def register():
    sha = digest(source.STUDY/'design.json')
    original,fit = frozen(sha)
    pooled = read(source.STUDY/'models/pooled.json')
    model = guarded(pooled)
    validation_scores = validation(original,sha,model)
    score = float(np.mean(list(validation_scores.values())))
    require(score>0,'Validation must be positive before confirmation')
    STUDY.mkdir()
    REPORT.mkdir()
    target = STUDY/'models/guard.json'
    target.parent.mkdir()
    atomic_json(target,model)
    hashes = {}
    for seed in SEEDS:
        dest = model_path(seed)
        dest.parent.mkdir()
        atomic_json(dest,dict(format=FORMAT,seed=seed,baseline=file_ref(parent_path(seed)),model=file_ref(target)))
        require(BlindHistoryPolicy(dest).model==model,'Model changed')
        hashes[str(seed)] = digest(dest)
    start = 2_360_000_000
    require(start>max(end for p in original['ranges'].values() for g in p.values() for _,end in g.values()),
            'Overlaps previous cards')
    ranges = {}
    for group,count in PANEL.items():
        ranges[group] = {}
        for seed in SEEDS:
            ranges[group][str(seed)] = [start,start+count*(OBS+DEALS)]
            start += 100000
    design = dict(registered_utc=utc(),study=NAME,seeds=list(SEEDS),source_design_sha256=sha,
                  source_selection_sha256=digest(source.STUDY/'selection.json'),
                  source_pooled_sha256=fit['coefficients_sha256']['pooled'],
                  collector_sha256=digest(SCRIPT),scoring_rules_sha256=digest(SCRIPT.with_name('score_poker_blind_history.py')),
                  source_parent_sha256=source.PARENT_SHA,parent_policies=original['parent_policies'],
                  adoption=original['adoption'],positive_validation=score>0,validation_mean=score,
                  validation_by_cell=validation_scores,policy_sha256=hashes,model_sha256=digest(target),
                  hypothesis='History controls activation only. Fixed pooled coefficients from the prior training split.',
                  new_fit_steps=0,new_selfplay_iterations=0,blocks=PANEL,ranges=ranges,
                  history_deals=OBS,test_deals_per_block=DEALS,test_pairs=source.PAIRS,
                  independent_unit=original['independent_unit'],denominator=original['denominator'],
                  protocol='One independent panel. All five existing gates vs incumbent. No model selection on this panel.')
    for folder in (STUDY,REPORT):
        atomic_json(folder/'design.json',design)
    return digest(STUDY/'design.json')


def verify(sha):
    verify_files({d/'design.json':sha for d in (STUDY,REPORT)})
    spec = read(STUDY/'design.json')
    verify_files({SCRIPT:spec['collector_sha256'],SCRIPT.with_name('score_poker_blind_history.py'):spec['scoring_rules_sha256'],
                  source.STUDY/'selection.json':spec['source_selection_sha256'],
                  source.STUDY/'models/pooled.json':spec['source_pooled_sha256'],
                  STUDY/'models/guard.json':spec['model_sha256']})
    verify_files({model_path(s):spec['policy_sha256'][str(s)] for s in SEEDS})
    original,fit = frozen(spec['source_design_sha256'])
    intervals = sorted(span for g in spec['ranges'].values() for span in g.values())
    require(spec['blocks']==PANEL and spec['adoption']==original['adoption']
            and spec['parent_policies']==original['parent_policies'] and spec['positive_validation']
            and fit['coefficients_sha256']['pooled']==spec['source_pooled_sha256']
            and guarded(read(source.STUDY/'models/pooled.json'))==read(STUDY/'models/guard.json')
            and len(intervals)==12 and all(a[1]<=b[0] for a,b in zip(intervals,intervals[1:])),
            'Incorrect confirmation inputs')
    return spec


def collect(spec,sha,group,seed):
    start,stop = spec['ranges'][group][str(seed)]
    folder = STUDY/group/f'seed-{seed}'
    folder.mkdir(parents=True)
    raw = folder/'blocks.jsonl.gz'
    policies = bots(group,seed)
    count = 0
    with closing(Bridge()) as engine,gzip.open(raw,'xt') as stream:
        for i,first in enumerate(range(start,stop,OBS+DEALS)):
            table = lineup(group,i,policies)
            past = history(engine,table,first)
            positions = []
            for card in range(first+OBS,first+OBS+DEALS):
                state,prefix = opening(engine,table,card)
                if state is None:
                    continue
                parent = table[BB].decide(state,semantic_seed(card,BB,state))
                paths = []
                for j,move in enumerate(alternatives(state)):
                    if j:
                        require(replay(engine,card,prefix)==state,'Blind state changed')
                    paths.append(rollout(engine,table,card,move))
                positions.append(dict(card=card,state=state,prefix=prefix,distribution=parent['distribution'],paths=paths))
            count += len(positions)
            block = dict(block=i,first=first,past=past,positions=positions)
            stream.write(json.dumps(block,separators=(',',':'),allow_nan=False)+'\n')
            atomic_json(folder/'progress.json',dict(utc=utc(),blocks=i+1,eligible=count))
    require(count>0 and i+1==PANEL[group] and first+OBS+DEALS==stop,'Invalid range or no exposure')
    atomic_json(folder/'receipt.json',dict(group=group,seed=seed,design_sha256=sha,blocks=i+1,
                scanned=(i+1)*DEALS,history_deals=(i+1)*OBS,eligible=count,ledger_sha256=digest(raw)))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('phase',choices=['register','collect'])
    parser.add_argument('--sha')
    parser.add_argument('--cell',nargs=2)
    args = parser.parse_args()
    if args.phase=='register':
        print(register())
        return
    spec = verify(args.sha)
    if args.cell:
        collect(spec,args.sha,args.cell[0],int(args.cell[1]))
        return
    jobs = {f'{g}-{s}':[str(PYTHON),str(SCRIPT),'collect','--sha',args.sha,'--cell',g,str(s)]
            for g in sorted(PANEL,key=PANEL.get,reverse=True) for s in SEEDS}
    with (STUDY/'collect.lock').open('x'):
        run_jobs(STUDY,jobs,4,'collect')
    verify(args.sha)
    items = [read(STUDY/g/f'seed-{s}/receipt.json') for g in PANEL for s in SEEDS]
    for folder in (STUDY,REPORT):
        atomic_json(folder/'summary.json',dict(complete=True,utc=read(STUDY/'collect-status.json')['observed_utc'],
                    design_sha256=args.sha,cells=items))


if __name__=='__main__':
    main()
