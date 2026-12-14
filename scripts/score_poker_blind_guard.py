"""Re-settle the confirmation ledger and score the actual guard-only route."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from contextlib import closing
import gzip
import json
import os
from pathlib import Path
import tempfile

import numpy as np

from collect_poker_blind_history import act, step
from confirm_poker_blind_guard import (BB, DEALS, OBS, PANEL, REPORT, SEEDS, STUDY, bots, history, lineup,
                                       model_path, opening, parent_path, replay, require, source, verify)
from controlled_poker_refit import read, utc, verify_files
from evaluate_average_baseline import semantic_seed, _validate_reply
from fullhouse_runtime import Bridge
from fullhouse_v3_common import atomic_json, digest
from poker_blind_history import BACKEND, BlindHistoryPolicy, adjustment, observation, profile
from poker_blind_option import probabilities
from score_poker_blind_history import (CONTRASTS, INCUMBENT, assess, check_update, cli_check,
                                      cli_fixture, effect, examples, paired_stats, same_decision, serve_restored)
from train_poker_blind_history import public_history


def settle(engine,table,row,menu,inspect):
    card,state,prefix = row['card'],row['state'],row['prefix']
    returns,board = [],{}
    for move,path in zip(menu[:3],row['paths'],strict=True):
        s = replay(engine,card,prefix)
        require(s==state and path['moves'][0]==dict(move,seat=BB),'Incorrect initial state or action')
        for j,action in enumerate(path['moves']):
            require(not s['terminal'] and s['seat_to_act']==action['seat'],'Invalid actor')
            for i,c in enumerate(s['community_cards']):
                require(board.setdefault(i,c)==c,'Mismatched community cards')
            if inspect and j:
                require(act(table,s,card)==action,'Continuation changed')
            s = step(engine,action)
        require(s['terminal'] and s['utilities']==path['utilities'] and sum(s['utilities'])==0,
                'Incorrect terminal settlement')
        returns.append(s['utilities'][BB]/100.)
    return np.asarray(returns)


def check_cell(job):
    spec,item = job
    group,seed = item['group'],item['seed']
    start,stop = spec['ranges'][group][str(seed)]
    folder = STUDY/group/f'seed-{seed}'
    raw = folder/'blocks.jsonl.gz'
    verify_files({raw:item['ledger_sha256']})
    n = PANEL[group]
    require(item['blocks']==n and item['history_deals']==n*OBS and item['scanned']==n*DEALS
            and stop-start==n*(OBS+DEALS),'Incorrect card range')
    policies = bots(group,seed)
    bot = BlindHistoryPolicy(model_path(seed))
    pooled = read(source.STUDY/'models/pooled.json')
    totals,exposures,old,new,paired = [],[],[],[],[]
    active = sampled = 0
    with closing(Bridge()) as engine,gzip.open(raw,'rt') as stream:
        for i,block in zip(range(n),map(json.loads,stream),strict=True):
            first = start+i*(OBS+DEALS)
            table = lineup(group,i,policies)
            require(block['first']==first and block['block']==i and len(block['past'])==OBS,'Incorrect block')
            if i in (0,n-1):
                require(history(engine,table,first)==block['past'],'History not reproducible')
            counts = profile(public_history(block))
            for seat,actual in enumerate(counts):
                actions = [moves[(seat-j-3)%6] for j,moves in enumerate(block['past']) if (seat-j-3)%6!=5]
                require(actual.tolist()==[actions.count(a) for a in ('fold','call','raise')],'Invalid counts')
            previous = first+OBS-1
            reached = set()
            gains = np.zeros(2)
            for j,row in enumerate(block['positions']):
                card,state = row['card'],row['state']
                require(previous<card<first+OBS+DEALS,'Out-of-range or duplicate card')
                previous = card
                reached.add(card)
                nonce = semantic_seed(card,BB,state)
                before = bot.parent.decide(state,nonce)
                require(before['distribution']==row['distribution'],'Parent policy changed')
                menu,prior = probabilities(state,before['distribution'])
                if j<2:
                    require(opening(engine,table,card)==(state,row['prefix']),'Wrong first orbit')
                    sampled += 1
                pay = settle(engine,table,row,menu,j<2)
                reply = bot.decide(state,nonce,counts)
                _validate_reply(state,reply)
                require(any(d['action']==reply['action'] and d['probability']>0 for d in reply['distribution']),
                        'Sampled outside support')
                _,after = probabilities(state,reply['distribution'])
                x,allowed = observation(state,counts)
                plain = adjustment(pooled,x,prior)[0]
                if allowed:
                    check_update(pooled,x,prior,after)
                    active += 1
                else:
                    require(same_decision(before,reply),'Updated without support')
                gains += [(after[:3]-prior[:3])@pay,(plain[:3]-prior[:3])@pay]
                paired.append(pay[1:]-pay[0])
                old.append(prior)
                new.append(after)
            for offset in (0,85,170,255):
                card = first+OBS+offset
                root,_ = opening(engine,table,card)
                require((root is not None)==(card in reached),'Coverage does not match')
            totals.append(gains)
            exposures.append(len(reached))
    require(sum(exposures)==item['eligible'],'Incorrect eligible count')
    cand,plain = np.array(totals).T
    # This time the candidate IS the gated pooled control.
    controls = dict(zip(CONTRASTS,map(effect,[plain,cand,cand-plain,cand-cand]),strict=True))
    cell = dict(group=group,seed=seed,scanned=item['scanned'],eligible=sum(exposures),
                independent_blocks=n,guard_passed=active,controls=controls,
                changed=int(np.sum(np.max(np.abs(np.subtract(old,new)),axis=1)>1.e-12)),
                **paired_stats(cand,exposures),verified_terminals=3*len(old),regenerated_histories=2*OBS,
                checked_policy_deals=sampled,coverage_sample=n*4,ledger_sha256=item['ledger_sha256'],
                old_probabilities=np.mean(old,axis=0).tolist(),new_probabilities=np.mean(new,axis=0).tolist(),
                raise_minus_check_bb=np.mean(paired,axis=0).tolist())
    atomic_json(folder/'audit.json',cell)
    return cell


def score(sha):
    spec = verify(sha)
    summary = read(STUDY/'summary.json')
    verify_files({REPORT/'summary.json':digest(STUDY/'summary.json')})
    require(summary['complete'] and summary['design_sha256']==sha and all(
        i['design_sha256']==sha and i==read(STUDY/i['group']/f"seed-{i['seed']}/receipt.json")
        for i in summary['cells']),'Invalid receipts')
    with ProcessPoolExecutor(max_workers=4) as pool:
        cells = list(pool.map(check_cell,[(spec,i) for i in summary['cells']]))
    result = dict(complete=True,evaluation_complete=True,utc=utc(),design_sha256=sha,
                  summary_sha256=digest(STUDY/'summary.json'),scorer_sha256=digest(Path(__file__)),
                  independent_unit=spec['independent_unit'],measure=spec['denominator'],
                  probability_order=['check','half_pot_raise','pot_raise','all_in'],
                  verified_terminals=sum(c['verified_terminals'] for c in cells),cells=cells,
                  **assess(spec,spec,cells))
    for folder in (STUDY,REPORT):
        atomic_json(folder/'selection.json',result)
    return result['gates']


def verified_selection(sha):
    spec = verify(sha)
    result = read(STUDY/'selection.json')
    verify_files({REPORT/'selection.json':digest(STUDY/'selection.json'),
                  STUDY/'summary.json':result['summary_sha256'],Path(__file__):result['scorer_sha256']})
    require(result['complete'] and result['evaluation_complete'] and result['design_sha256']==sha
            and result['verified_terminals']==3*result['four_fields']['eligible']
            and all(result[k]==v for k,v in assess(spec,spec,result['cells']).items()),'Selection changed')
    return spec,result


def publish(sha):
    spec,result = verified_selection(sha)
    chosen = result['selected']=='candidate'
    target = STUDY/'play'
    with tempfile.TemporaryDirectory(dir=STUDY) as tmp:
        stage = Path(tmp)/'play'
        for s in SEEDS:
            path = model_path(s) if chosen else parent_path(s)
            sub = f'seed-{s}'
            (stage/sub).mkdir(parents=True)
            (stage/sub/'policy.json').symlink_to(os.path.relpath(path.resolve(),target/sub))
            verify_files({path:result['policy_sha256'][str(s)]})
        os.rename(stage,target)
    for s in SEEDS:
        path = target/f'seed-{s}/policy.json'
        verify_files({path:result['policy_sha256'][str(s)]})
        trial = BlindHistoryPolicy(model_path(s))
        for row,past,counts,nonce in examples(s):
            warm = trial.decide(row['state'],nonce,counts)
            if warm['distribution']!=row['distribution']:
                break
        else:
            raise ValueError('No changed test case')
        cold = trial.parent.decide(row['state'],nonce)
        cli_check(model_path(s),row,past,nonce,warm,cold)
        if chosen:
            cli_check(path,row,past,nonce,warm,cold)
        else:
            serve_restored(path,INCUMBENT,cli_fixture(row),nonce,cold)
    proof = dict(complete=True,utc=utc(),selection_sha256=digest(STUDY/'selection.json'),evaluation_complete=True,
                 selected=result['selected'],backend=result['backend'],policy_sha256=result['policy_sha256'],
                 verified_cli_routes=6,verified_play_aliases=3,checked_cold_sparse_and_future_history=True)
    for folder in (STUDY,REPORT):
        atomic_json(folder/'play-ready.json',proof)
    return proof


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('sha')
    args = parser.parse_args()
    with (STUDY/'score.lock').open('x'):
        print(score(args.sha),flush=True)
        print(publish(args.sha))
