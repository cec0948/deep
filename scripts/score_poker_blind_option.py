"""Evaluate the frozen big blind response on held-out deals, then expose the selected CLI."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import gzip
import json
import math
import os
from pathlib import Path
import tempfile

import numpy as np

from collect_poker_blind_option import (BB, PANELS, REPORT, SEEDS, STUDY, parent_path,
                                       require, verified)
from controlled_poker_refit import read, utc, verify_files
from evaluate_average_baseline import semantic_seed
from fullhouse_v3_common import ROOT, atomic_json, digest
from poker_blind_option import BACKEND, BlindOptionPolicy, features, probabilities
from poker_river_response import BACKEND as INCUMBENT, RiverResponsePolicy
from snapshot_poker_river_value_step import same_decision, serve_restored
from train_poker_blind_option import ledger, receipts


def model_path(seed):
    return STUDY/f'models/seed-{seed}/policy.json'


def frozen(sha):
    spec, fit = verified(sha),read(STUDY/'candidate.json')
    verify_files({REPORT/'candidate.json':digest(STUDY/'candidate.json'),
                  STUDY/'train-summary.json':fit['train_sha256']})
    verify_files({ROOT/'scripts'/n:v for n,v in fit['source_sha256'].items()})
    verify_files({model_path(s):fit['policy_sha256'][str(s)] for s in SEEDS})
    for seed in SEEDS:
        ref = read(model_path(seed))
        require(ref['baseline']['sha256']==spec['parent_policies'][str(seed)]
                and ref['model']['sha256']==fit['model_sha256'] and ref['seed']==seed,'Wrong policy source')
    names = spec['fit']['candidates']
    verify_files({STUDY/f'models/{k}.json':fit['coefficients_sha256'][k] for k in names})
    winner = max(names,key=lambda n:fit['candidates'][n]['mean_bb_per_decision'])
    require(fit['complete'] and fit['design_sha256']==sha and fit['validation_winner']==winner
            and fit['coefficients_sha256'][winner]==fit['model_sha256']
            and fit['positive_validation']==(fit['candidates'][winner]['mean_bb_per_decision']>0),
            'Frozen selection differs')
    for part in PANELS:
        audit_path = STUDY/f'{part}-audit.json'
        verify_files({REPORT/audit_path.name:digest(audit_path)})
        audit = read(audit_path)
        require(audit['complete'] and audit['design_sha256']==sha
                and audit['summary_sha256']==digest(STUDY/f'{part}-summary.json')
                and audit['auditor_sha256']==digest(ROOT/'scripts/audit_poker_blind_option.py')
                and audit['verified_terminals']==sum(c['terminal_paths'] for c in receipts(sha,part)),
                'Missing or inconsistent settlement audit')
    return spec,fit


def check_update(model, state, prior, actual):
    x = features(state,model['mode'])
    q = [0.]
    for j,intercept in enumerate(model['intercept']):
        q.append(intercept + math.fsum((u-a)/s*w[j] for u,a,s,w in
                                      zip(x,model['center'],model['scale'],model['coef'],strict=True)))
    best = max(range(3),key=q.__getitem__)
    mass = sum(prior[:3])
    edge = q[best]-sum(p*v for p,v in zip(prior[:3],q))/mass if mass else 0.
    rate = .35*min(1.,max(0.,(edge-.15)/1.35))
    expected = [p*(1.-rate)+(mass*rate if i==best else 0.) for i,p in enumerate(prior[:3])]
    require(np.allclose(expected,actual[:3],rtol=0.,atol=1.e-12) and prior[3]==actual[3],
            'Actual policy differs from independent calculation')


def score_cell(job):
    spec, sha, item = job
    bot = BlindOptionPolicy(model_path(item['seed']))
    gains, paired, old, new = [],[],[],[]
    for row,before,pay in ledger(spec,sha,item):
        state = row['state']
        nonce = semantic_seed(row['card'],BB,state)
        parent = bot.parent.decide(state,nonce)
        require(parent['distribution']==row['distribution'],'Wrong parent strategy')
        reply = bot.decide(state,nonce)
        _,after = probabilities(state,reply['distribution'])
        require(any(reply['action']==d['action'] for d in reply['distribution']),'Sampled outside support')
        check_update(bot.model,state,before,after)
        gains.append(float((after[:3]-before[:3])@pay))
        paired.append(pay[1:]-pay[0])
        old.append(before)
        new.append(after)
    scores = np.array(gains)
    n = len(scores)
    require(n>1 and np.isfinite(scores).all(),'Invalid returns')
    mean = float(scores.mean())
    attempts = item['scanned']
    # BB is one of six seats. Other seats, walks and previously raised pots
    # have paired difference zero. Each hand contributes one independent value.
    zeros_included = np.pad(scores, (0,attempts-n))*(100./6.)
    return dict(group=item['group'],seed=item['seed'],scanned=attempts,eligible=n,
                changed=int(np.sum(np.max(np.abs(np.subtract(old,new)),axis=1)>1.e-12)),
                mean=mean,variance_of_mean=float(scores.var(ddof=1)/n),
                observed_contribution_bb_per_100=float(zeros_included.mean()),
                contribution_variance=float(zeros_included.var(ddof=1)/attempts),
                old_probabilities=np.mean(old,axis=0).tolist(),new_probabilities=np.mean(new,axis=0).tolist(),
                raise_minus_check_bb=np.mean(paired,axis=0).tolist())


def aggregate(cells):
    n = len(cells)
    mean = sum(c['mean'] for c in cells)/n
    width = 1.96*math.sqrt(sum(c['variance_of_mean'] for c in cells))/n
    delta = sum(c['observed_contribution_bb_per_100'] for c in cells)/n
    spread = 1.96*math.sqrt(sum(c['contribution_variance'] for c in cells))/n
    return dict(scanned=sum(c['scanned'] for c in cells),eligible=sum(c['eligible'] for c in cells),
                changed=sum(c['changed'] for c in cells),mean=mean,lower=mean-width,upper=mean+width,
                observed_contribution_bb_per_100=delta,contribution_lower=delta-spread,contribution_upper=delta+spread,
                **{k:np.mean([c[k] for c in cells],axis=0).tolist()
                   for k in ('old_probabilities','new_probabilities','raise_minus_check_bb')})


def assess(spec, fit, cells):
    cfg = spec['adoption']
    primary,mixed = cfg['primary'],cfg['mixed']
    require([(c['group'],c['seed']) for c in cells]==[(g,s) for g in primary+mixed for s in SEEDS],
            'Incomplete coverage')
    def subset(names):
        return aggregate([c for c in cells if c['group'] in names])
    main,other,all_fields = subset(primary),subset(mixed),aggregate(cells)
    tests = dict(validation_positive=fit['positive_validation'],
                 primary_lower_positive=main['lower']>cfg['primary_lower_95_bb_per_decision_above'],
                 primary_dealt_positive=main['observed_contribution_bb_per_100']>cfg['primary_dealt_bb_per_100_above'],
                 mixed_dealt_nonnegative=other['observed_contribution_bb_per_100']>=cfg['mixed_dealt_bb_per_100_at_least'],
                 four_table_dealt_positive=all_fields['observed_contribution_bb_per_100']>cfg['four_field_dealt_bb_per_100_above'])
    chosen = all(tests.values())
    return dict(selected='candidate' if chosen else 'parent',backend=BACKEND if chosen else INCUMBENT,
                policy_sha256=fit['policy_sha256'] if chosen else spec['parent_policies'], gates=tests,
                primary=main,mixed=other,four_fields=all_fields,by_field={g:subset([g]) for g in primary+mixed},
                by_seed={str(s):aggregate([c for c in cells if c['seed']==s]) for s in SEEDS})


def cli_fixture(row):
    return dict(root_observation=row['state'],hero=BB,prefix=row['prefix'])


def publish(sha):
    spec,fit = frozen(sha)
    selection = read(STUDY/'selection.json')
    summary = assess(spec,fit,selection['cells'])
    verify_files({REPORT/'selection.json':digest(STUDY/'selection.json')})
    require(selection['complete'] and selection['candidate_sha256']==digest(STUDY/'candidate.json')
            and selection['design_sha256']==sha and selection['scorer_sha256']==digest(Path(__file__))
            and all(selection[k]==v for k,v in summary.items()),'Inconsistent play selection')
    chosen = selection['selected']=='candidate'
    factory = BlindOptionPolicy if chosen else RiverResponsePolicy
    target = STUDY/'play'
    tests = {}
    with tempfile.TemporaryDirectory(dir=STUDY) as tmp:
        folder = Path(tmp)/'play'
        for s in SEEDS:
            path = model_path(s) if chosen else parent_path(s)
            sub = f'seed-{s}'
            relative = Path(sub)/'policy.json'
            (folder/sub).mkdir(parents=True)
            (folder/relative).symlink_to(os.path.relpath(path.resolve(),target/sub))
            verify_files({path:selection['policy_sha256'][str(s)]})
            bot,trial = factory(path),BlindOptionPolicy(model_path(s))
            raw = STUDY/f'holdout/public-fullhouse/{sub}/paired.jsonl.gz'
            with gzip.open(raw,'rt') as stream:
                for row in map(json.loads,stream):
                    state = row['state']
                    nonce = semantic_seed(row['card'],BB,state)
                    if trial.decide(state,nonce)['distribution']!=row['distribution']:
                        break
                else:
                    raise ValueError('No test fixture with changed probabilities')
            fixture = cli_fixture(row)
            serve_restored(model_path(s),BACKEND,fixture,nonce,trial.decide(state,nonce))
            serve_restored(path,selection['backend'],fixture,nonce,bot.decide(state,nonce))
            tests[str(s)] = row,nonce
        if not target.exists():
            os.rename(folder,target)
    for s in SEEDS:
        path = target/f'seed-{s}/policy.json'
        verify_files({path:selection['policy_sha256'][str(s)]})
        row,nonce = tests[str(s)]
        expected = factory(model_path(s) if chosen else parent_path(s)).decide(row['state'],nonce)
        require(same_decision(expected,factory(path).decide(row['state'],nonce)),'Wrong alias')
    proof = dict(complete=True,utc=utc(),selection_sha256=digest(STUDY/'selection.json'),evaluation_complete=True,
                 selected=selection['selected'],backend=selection['backend'],policy_sha256=selection['policy_sha256'],
                 verified_cli_routes=6,verified_play_aliases=3)
    for folder in (STUDY,REPORT):
        atomic_json(folder/'play-ready.json',proof)
    return proof


def score(sha):
    spec,fit = frozen(sha)
    with ProcessPoolExecutor(max_workers=4) as pool:
        cells = list(pool.map(score_cell,[(spec,sha,item) for item in receipts(sha,'holdout')]))
    result = dict(complete=True,utc=utc(),design_sha256=sha,scorer_sha256=digest(Path(__file__)),
                  candidate_sha256=digest(STUDY/'candidate.json'),cells=cells,evaluation_complete=True,
                  probability_order=['check','half_pot_raise','pot_raise','all_in'],
                  measure='incremental return on original deals, not absolute win rate',
                  **assess(spec,fit,cells))
    for folder in (STUDY,REPORT):
        atomic_json(folder/'selection.json',result)
    return result['four_fields']


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('phase',choices=['score','publish'])
    parser.add_argument('design_sha')
    args = parser.parse_args()
    if args.phase=='score':
        with (STUDY/'score.lock').open('x'):
            print(score(args.design_sha))
    else:
        print(publish(args.design_sha))
