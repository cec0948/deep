"""Evaluate the frozen big blind response on held-out deals, then expose the selected CLI."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import gzip
import json
import math
import os
from pathlib import Path
import tempfile
import subprocess
import sys

import numpy as np

from collect_poker_blind_history import (BB, DEALS, PANELS, REPORT, SEEDS, STUDY, parent_path,
                                       require, verified)
from controlled_poker_refit import read, utc, verify_files
from evaluate_average_baseline import semantic_seed, _validate_reply
from fullhouse_v3_common import ROOT, atomic_json, digest
from poker_blind_option import probabilities
from poker_blind_history import BACKEND, BlindHistoryPolicy, adjustment, observation, profile
from poker_river_response import BACKEND as INCUMBENT
from snapshot_poker_river_value_step import same_decision, serve_restored
from train_poker_blind_history import blocks, receipts, public_history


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
    names = spec['fit']['modes']
    verify_files({STUDY/f'models/{k}.json':fit['coefficients_sha256'][k] for k in names+[spec['fit']['control']]})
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
                and audit['auditor_sha256']==digest(ROOT/'scripts/audit_poker_blind_history.py')
                and audit['verified_terminals']==3*sum(c['eligible'] for c in receipts(sha,part)),
                'Missing or inconsistent settlement audit')
    return spec,fit


def check_update(model, x, prior, actual):
    x = x[:len(model['fields'])]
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


CONTRASTS = ('pooled_minus_parent','gated_pooled_minus_parent','candidate_minus_pooled',
             'candidate_minus_gated_pooled')


def effect(values):
    # One independent observation per table block. All deals outside the
    # eligible set have zero paired difference. Only one seat is affected.
    per_block = np.asarray(values)*100./(6.*DEALS)
    return dict(observed_contribution_bb_per_100=float(per_block.mean()),
                contribution_variance=float(per_block.var(ddof=1)/len(per_block)))


def paired_stats(totals, exposure):
    x,n = np.asarray(totals),np.asarray(exposure)
    require(len(x)==len(n)>1 and n.sum()>0 and np.isfinite(x).all(),'Invalid block totals')
    mean = float(x.sum()/n.sum())
    variance = float((x-mean*n).var(ddof=1)/len(x)/n.mean()**2)
    return dict(mean=mean,variance_of_mean=variance,**effect(x))


def score_cell(job):
    spec,sha,item = job
    bot = BlindHistoryPolicy(model_path(item['seed']))
    pooled = read(STUDY/'models/pooled.json')
    totals,exposures,paired,old,new = [],[],[],[],[]
    active = 0
    for _,counts,records in blocks(spec,sha,item):
        exposures.append(len(records))
        gains = np.zeros(3)
        for row,before,pay in records:
            state = row['state']
            nonce = semantic_seed(row['card'],BB,state)
            parent = bot.parent.decide(state,nonce)
            require(parent['distribution']==row['distribution'],'Wrong parent strategy')
            reply = bot.decide(state,nonce,counts)
            _validate_reply(state,reply)
            require(any(d['action']==reply['action'] and d['probability']>0 for d in reply['distribution']),
                    'Sampled action outside policy support')
            _,after = probabilities(state,reply['distribution'])
            x,guard = observation(state,counts)
            if guard:
                active += 1
                check_update(bot.model,x,before,after)
            else:
                require(same_decision(parent,reply),'Changed decision outside guard')
            control = adjustment(pooled,x,before)[0]
            pooled_gain = (control[:3]-before[:3])@pay
            gains += [(after[:3]-before[:3])@pay,pooled_gain,pooled_gain if guard else 0.]
            paired.append(pay[1:]-pay[0])
            old.append(before)
            new.append(after)
        totals.append(gains)
    cand,plain,gated = np.array(totals).T
    controls = dict(zip(CONTRASTS,map(effect,[plain,gated,cand-plain,cand-gated]),strict=True))
    return dict(group=item['group'],seed=item['seed'],scanned=item['scanned'],eligible=sum(exposures),
                independent_blocks=len(totals),guard_passed=active,controls=controls,
                changed=int(np.sum(np.max(np.abs(np.subtract(old,new)),axis=1)>1.e-12)),
                **paired_stats(cand,exposures),
                old_probabilities=np.mean(old,axis=0).tolist(),new_probabilities=np.mean(new,axis=0).tolist(),
                raise_minus_check_bb=np.mean(paired,axis=0).tolist())


def contrast(cells,key):
    items = [c['controls'][key] for c in cells]
    avg = sum(v['observed_contribution_bb_per_100'] for v in items)/len(items)
    half = 1.96*math.sqrt(sum(v['contribution_variance'] for v in items))/len(items)
    return dict(bb_per_100=avg,lower=avg-half,upper=avg+half)


def aggregate(cells):
    n = len(cells)
    mean = sum(c['mean'] for c in cells)/n
    width = 1.96*math.sqrt(sum(c['variance_of_mean'] for c in cells))/n
    delta = sum(c['observed_contribution_bb_per_100'] for c in cells)/n
    spread = 1.96*math.sqrt(sum(c['contribution_variance'] for c in cells))/n
    return dict(independent_blocks=sum(c['independent_blocks'] for c in cells),
                guard_passed=sum(c['guard_passed'] for c in cells),
                controls={k:contrast(cells,k) for k in CONTRASTS},
                scanned=sum(c['scanned'] for c in cells),eligible=sum(c['eligible'] for c in cells),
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


def cli_check(path,row,past,nonce,warm,cold):
    """Test stateless play, including a malformed input between valid ones."""
    state = row['state']
    request = dict(seed=nonce,hero=BB,button=state['dealer'],board=state['community_cards'],
                   hole=state['your_cards'],actions=row['prefix'])
    examples = [past,dict(past,hands=past['hands'][:31]),dict(past,hand_id=0),None]
    payload = ''.join(json.dumps(dict(request,opponent_history=p) if p else request)+'\n' for p in examples)
    proc = subprocess.run([sys.executable,str(ROOT/'scripts/run_poker.py'),'--backend',BACKEND,
                           '--policy',str(path)],input=payload,text=True,capture_output=True,check=True,timeout=60)
    for expected,reply in zip([warm,cold,None,cold],map(json.loads,proc.stdout.splitlines()),strict=True):
        if expected is None:
            require(reply.get('ok') is False,'Accepted future history')
        else:
            require(reply.get('ok') and reply['backend']==BACKEND and reply['policy_manifest_sha256']==digest(path)
                    and same_decision(expected,reply),'CLI action differs')


def examples(seed):
    for group in ('tight-value','public-pressure','public-fullhouse','public-solverlike'):
        raw = STUDY/f'holdout/{group}/seed-{seed}/blocks.jsonl.gz'
        with gzip.open(raw,'rt') as stream:
            for block in map(json.loads,stream):
                past = public_history(block)
                counts = profile(past)
                for row in block['positions']:
                    yield row,past,counts,semantic_seed(row['card'],BB,row['state'])


def publish(sha):
    spec,fit = frozen(sha)
    selection = read(STUDY/'selection.json')
    summary = assess(spec,fit,selection['cells'])
    verify_files({REPORT/'selection.json':digest(STUDY/'selection.json')})
    require(selection['complete'] and selection['candidate_sha256']==digest(STUDY/'candidate.json')
            and selection['design_sha256']==sha and selection['scorer_sha256']==digest(Path(__file__))
            and all(selection[k]==v for k,v in summary.items()),'Inconsistent play selection')
    chosen = selection['selected']=='candidate'
    target = STUDY/'play'
    tests = {}
    with tempfile.TemporaryDirectory(dir=STUDY) as tmp:
        folder = Path(tmp)/'play'
        for s in SEEDS:
            path = model_path(s) if chosen else parent_path(s)
            sub = f'seed-{s}'
            (folder/sub).mkdir(parents=True)
            (folder/sub/'policy.json').symlink_to(os.path.relpath(path.resolve(),target/sub))
            verify_files({path:selection['policy_sha256'][str(s)]})
            trial = BlindHistoryPolicy(model_path(s))
            for row,past,counts,nonce in examples(s):
                warm = trial.decide(row['state'],nonce,counts)
                if warm['distribution']!=row['distribution']:
                    break
            else:
                raise ValueError('No test fixture with changed probabilities')
            cold = trial.parent.decide(row['state'],nonce)
            cli_check(model_path(s),row,past,nonce,warm,cold)
            tests[s] = row,past,nonce,warm,cold
        if not target.exists():
            os.rename(folder,target)
    for s in SEEDS:
        path = target/f'seed-{s}/policy.json'
        verify_files({path:selection['policy_sha256'][str(s)]})
        row,past,nonce,warm,cold = tests[s]
        if chosen:
            cli_check(path,row,past,nonce,warm,cold)
        else:
            serve_restored(path,INCUMBENT,cli_fixture(row),nonce,cold)
    proof = dict(complete=True,utc=utc(),selection_sha256=digest(STUDY/'selection.json'),evaluation_complete=True,
                 selected=selection['selected'],backend=selection['backend'],policy_sha256=selection['policy_sha256'],
                 verified_cli_routes=6,verified_play_aliases=3,checked_cold_sparse_and_future_history=True)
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
                  independent_unit="table block of 96 earlier observations and 256 fresh BB deals",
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
