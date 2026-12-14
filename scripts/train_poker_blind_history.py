"""Learn expected incremental chip returns of the two non-jam raises over checking."""
import argparse
import gzip
import json

import numpy as np

from collect_poker_blind_history import (BB, DEALS, OBS, block_start, PANELS, REPORT, SEEDS, STUDY, parent_path,
                                       require, verified)
from controlled_poker_refit import read, utc, verify_files
from fullhouse_v3_common import ROOT, atomic_json, digest
from poker_blind_history import (FIELDS, FORMAT, MAX_HANDS, MIN_OBS, PRIOR, BlindHistoryPolicy,
                                 adjustment, observation, profile)
from poker_blind_option import FULL_EDGE, MAX_MOVE, MIN_EDGE, probabilities
from poker_preflop_specialist import file_ref


def receipts(sha, part):
    path = STUDY/f'{part}-summary.json'
    verify_files({REPORT/path.name:digest(path)})
    summary = read(path)
    items = [read(STUDY/part/g/f'seed-{s}'/'receipt.json') for g in PANELS[part] for s in SEEDS]
    require(summary['complete'] and summary['design_sha256']==sha and summary['cells']==items,
            'Collection receipt changed')
    return items


def public_history(block):
    ids = [f'p{i}' for i in range(6)]
    return dict(hand_id=OBS,player_ids=ids,hands=[
        dict(hand_id=i,player_ids=ids,button=i%6,first_actions=moves)
        for i,moves in enumerate(block['past'])])


def blocks(spec,sha,item):
    part,group,seed = item['part'],item['group'],item['seed']
    raw = STUDY/part/group/f'seed-{seed}'/'blocks.jsonl.gz'
    verify_files({raw:item['ledger_sha256']})
    m = PANELS[part][group]
    require(item['design_sha256']==sha and item['complete'] and item['blocks']==m
            and item['scanned']==m*DEALS and item['history_deals']==m*OBS,'Invalid denominators')
    count = 0
    with gzip.open(raw,'rt') as stream:
        for i,block in zip(range(m),map(json.loads,stream),strict=True):
            first = block_start(spec,part,group,seed,i)
            require(block['block']==i and block['first']==first and len(block['past'])==OBS,'Bad block')
            counts = profile(public_history(block))
            require(np.all(counts.sum(axis=1)==80),'Incorrect rotation')
            previous = first+OBS-1
            records = []
            for row in block['positions']:
                require(previous<row['card']<first+OBS+DEALS,'Invalid or repeated deal')
                previous = row['card']
                menu,prior = probabilities(row['state'],row['distribution'])
                returns = []
                for action,path in zip(menu[:3],row['paths'],strict=True):
                    u = path['utilities']
                    require(path['moves'][0]==dict(action,seat=BB) and len(u)==6 and sum(u)==0
                            and all(type(v) is int and -10000<=v<=50000 for v in u),'Invalid hand')
                    returns.append(u[BB]/100)
                records.append((row,prior,np.array(returns)))
                count += 1
            yield block,counts,records
    require(count==item['eligible'],'Incomplete data')


def fit_model(x, target, w, mode, penalty):
    """Weighted multi-output ridge. Targets are differences on the same deal in BB."""
    fields = FIELDS[mode]
    x = x[:,:len(fields)]
    center, intercept = w@x,w@target
    scale = np.maximum(np.sqrt(w@((x-center)**2)),.05)
    z = (x-center)/scale
    a = z.T*w
    lhs = a@z + penalty*np.eye(z.shape[1])
    rhs = a@(target-intercept)
    coef = np.linalg.solve(lhs,rhs)
    residual = np.max(np.abs(lhs@coef-rhs))
    require(np.isfinite(coef).all() and residual<1.e-8,'Failed numerical check')
    return dict(format=FORMAT,mode=mode,fields=list(fields),limits=[MAX_MOVE,MIN_EDGE,FULL_EDGE],
                center=center.tolist(),scale=scale.tolist(),intercept=intercept.tolist(),
                coef=coef.tolist(),l2=penalty,normal_equation_max_error=float(residual))


def gain(model, obs, prior, pay, allowed):
    if not allowed and model['mode']!='pooled':
        return 0.
    revised = adjustment(model,obs,prior)[0]
    return float((revised[:3]-prior[:3])@pay)


def fit(sha):
    spec = verified(sha)
    cfg = spec['fit']
    require([MAX_MOVE,MIN_EDGE,FULL_EDGE]==[cfg['max_move'],cfg['min_margin_bb'],cfg['full_margin_bb']]
            and cfg['modes']==['context','cross'] and cfg['train_fraction']==.75
            and cfg['min_observations']==MIN_OBS and cfg['max_history']==MAX_HANDS
            and cfg['prior_counts']==list(PRIOR) and cfg['control']=='pooled','Wrong fitting contract')
    arrays,targets,weights,validation = [],[],[],{}
    for cell in receipts(sha,'train'):
        key = f"{cell['group']}/{cell['seed']}"
        cutoff = int(cfg['train_fraction']*cell['blocks'])
        validation[key] = []
        start = len(arrays)
        for block,counts,records in blocks(spec,sha,cell):
            for row,prior,pay in records:
                obs,allowed = observation(row['state'],counts)
                if block['block']<cutoff:
                    arrays.append(obs)
                    targets.append(pay[1:]-pay[0])
                else:
                    validation[key].append((obs,prior,pay,allowed))
        n = len(arrays)-start
        require(n>1 and len(validation[key])>1,'Insufficient train/validation support')
        weights.extend([1./n]*n)
    weights = np.asarray(weights)/len(validation)
    models,scores = {},{}
    for mode in cfg['modes']+[cfg['control']]:
        model = fit_model(np.asarray(arrays),np.asarray(targets),weights,mode,cfg['ridge'])
        gains = {key:float(np.mean([gain(model,*sample) for sample in rows]))
                 for key,rows in validation.items()}
        scores[mode] = dict(mean_bb_per_decision=float(np.mean(list(gains.values()))),by_cell=gains,
                            check_relative_intercepts=model['intercept'],normal_equation_error=model['normal_equation_max_error'])
        models[mode] = model
    winner = max(cfg['modes'],key=lambda k:scores[k]['mean_bb_per_decision'])
    folder = STUDY/'models'
    folder.mkdir()
    for key,model in models.items():
        atomic_json(folder/f'{key}.json',model)
    model = folder/f'{winner}.json'
    policy_sha = {}
    for seed in SEEDS:
        path = folder/f'seed-{seed}'/'policy.json'
        path.parent.mkdir()
        atomic_json(path, dict(format=FORMAT,seed=seed,baseline=file_ref(parent_path(seed)),model=file_ref(model)))
        policy = BlindHistoryPolicy(path)
        require(policy.model==models[winner],'Restored parameters differ')
        policy_sha[str(seed)] = digest(path)
    frozen = dict(complete=True,frozen_utc=utc(),design_sha256=sha,train_sha256=digest(STUDY/'train-summary.json'),
                  source_sha256={n:digest(ROOT/'scripts'/n) for n in ('train_poker_blind_history.py','poker_blind_history.py')},
                  training_positions=len(arrays),validation_positions=sum(map(len,validation.values())),
                  new_selfplay_iterations=0,candidates=scores,validation_winner=winner,
                  positive_validation=scores[winner]['mean_bb_per_decision']>0,
                  coefficients_sha256={k:digest(folder/f'{k}.json') for k in models},
                  model_sha256=digest(model),policy_sha256=policy_sha)
    for dst in (STUDY,REPORT):
        atomic_json(dst/'candidate.json',frozen)
    return frozen


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('design_sha')
    args = parser.parse_args()
    with (STUDY/'train-models.lock').open('x'):
        print(json.dumps(fit(args.design_sha),indent=2))
