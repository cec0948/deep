"""A separate preregistered public-only replication, with no effect on training or deployment."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from contextlib import closing
import gzip
import json
import os
from pathlib import Path

import numpy as np

from benchmark_poker_progress import LATER, REPORT, SEEDS, STUDY, play, replay, verify
from collect_poker_river_response import STUDY as RESPONSE
from controlled_poker_refit import read, utc, verify_files
from evaluate_average_baseline import interval, semantic_seed
from fullhouse_runtime import Bridge, Fullhouse
from fullhouse_v3_common import atomic_json, digest, process_start
from fullhouse_v4_runtime import FullhouseV4
from poker_river_call_learning import eligible
from poker_river_response import RiverResponsePolicy
from poker_river_value_step import RiverValueStepPolicy

PRIVATE = STUDY/'public-confirmation'
PUBLIC = REPORT/'public-confirmation'
FIRST = 2_300_000_000
COUNT = 6_000
LABELS = ('after120','dec01')
KEYS = tuple(f'{k}-{s}' for k in LABELS for s in SEEDS)


def register():
    cfg = read(RESPONSE/'design.json')
    for panel in cfg['collection'].values():
        for group in panel['ranges'].values():
            if any(lo<FIRST+COUNT and hi>FIRST for lo,hi in group.values()):
                raise ValueError('Cards overlap with training or selection')
    history = read(STUDY/'design.json')
    if FIRST < history['first_deal']+history['original_card_blocks']:
        raise ValueError('Cards overlap with earlier comparison')
    design = dict(registered_utc=utc(), historical_design_sha256=digest(STUDY/'design.json'),
                  response_design_sha256=digest(RESPONSE/'design.json'),
                  evaluator_sha256=digest(__file__), runtime_sha256=digest(Path(__file__).with_name('poker_river_response.py')),
                  field='public-fullhouse', first_card=FIRST, original_card_blocks=COUNT,
                  seats=list(range(6)), training_seeds=SEEDS, button=0, policies=KEYS, units='BB/100',
                  primary='December 1 selected policy minus trained 120. Use every seed and all six seats.',
                  extension='Repeat on the same cards for the eventual December 14 play route, even if unfavorable.',
                  scope='Separate confirmation following the first benchmark. No pooling, candidate selection or adoption.',
                  intervals='Nominal 95% paired intervals over original card blocks, averaging all seats and seeds '
                            'within each card. Fixed per-seed results are descriptive diagnostics only.')
    for folder in (PRIVATE,PUBLIC):
        folder.mkdir()
        atomic_json(folder/'design.json',design)
    return digest(PRIVATE/'design.json')


def inputs(sha):
    verify_files({PRIVATE/'design.json':sha, PUBLIC/'design.json':sha})
    cfg = read(PRIVATE/'design.json')
    verify_files({RESPONSE/'design.json':cfg['response_design_sha256'], Path(__file__):cfg['evaluator_sha256'],
                  Path(__file__).with_name('poker_river_response.py'):cfg['runtime_sha256']})
    models = verify(cfg['historical_design_sha256'])
    return {key:models[key.replace('dec01','selected')] for key in KEYS}


def partition(job):
    sha, start, stop = job
    models = inputs(sha)
    policies = {k:(FullhouseV4(path,LATER/'source') if k.startswith('after120') else RiverValueStepPolicy(path))
                for k,path in models.items()}
    opponent = Fullhouse()
    folder = PRIVATE/str(start)
    folder.mkdir()
    pid = os.getpid()
    def status(phase, completed):
        atomic_json(folder/'status.json',dict(phase=phase, completed=completed, planned=stop-start,
                                               pid=pid,start_token=process_start(pid),utc=utc()))
    raw = folder/'outcomes.jsonl.gz'
    status('playing',0)
    with closing(Bridge()) as engine, gzip.open(raw,'xt',compresslevel=1) as out:
        for card in range(start,stop):
            for hero in range(6):
                paths = play(engine,card,hero,policies,opponent)
                out.write(json.dumps(dict(card=card,hero=hero,paths=paths),separators=(',',':'),allow_nan=False)+'\n')
            if (card-start+1)%100==0:
                status('playing',card-start+1)
    status('verifying',0)
    scores = []
    verified = 0
    with closing(Bridge()) as engine, gzip.open(raw,'rt') as stream:
        for idx,row in enumerate(map(json.loads,stream)):
            hero = idx%6
            if (row['hero'],row['card']) != (hero,start+idx//6):
                raise ValueError('Incorrect card or seat ordering')
            payouts = {}
            for path in row['paths']:
                final = replay(engine,row['card'],path['moves'])
                chips = final['utilities']
                if not final['terminal'] or chips != path['utilities'] or len(chips)!=6 or sum(chips)!=0:
                    raise ValueError('Terminal replay differs')
                verified += 1
                for key in path['policies']:
                    if key in payouts:
                        raise ValueError('Repeated policy')
                    payouts[key] = chips[hero]
            if set(payouts)!=set(KEYS):
                raise ValueError('Missing policy')
            scores.append([payouts[k] for k in KEYS])
            if (idx+1)%1200==0:
                status('verifying',(idx+1)//6)
    if len(scores)!=(stop-start)*6:
        raise ValueError('Incomplete confirmation')
    inputs(sha)
    status('complete',stop-start)
    return np.asarray(scores), dict(first_card=start,end_exclusive=stop,terminal_paths_replayed=verified,
                                    raw_sha256=digest(raw))


def statistics(scores):
    def measure(a):
        return dict(after120=interval(a[:,0].tolist()), dec01=interval(a[:,1].tolist()),
                    dec01_minus_after120=interval((a[:,1]-a[:,0]).tolist()))
    return dict(pooled=measure(scores.mean(axis=2)),
                by_seed={str(seed):measure(scores[:,:,i]) for i,seed in enumerate(SEEDS)})


def evaluate(sha):
    inputs(sha)
    middle = FIRST+COUNT//2
    with (PRIVATE/'run.lock').open('x'), ProcessPoolExecutor(max_workers=2) as pool:
        shards = list(pool.map(partition,[(sha,FIRST,middle),(sha,middle,FIRST+COUNT)]))
    scores = np.concatenate([values for values,_ in shards]).reshape(COUNT,6,2,3).mean(axis=1)
    summary = dict(complete=True, completed_utc=utc(), design_sha256=sha, field='public-fullhouse',
                   original_card_blocks=COUNT, units='BB/100', policy_hands=COUNT*6*len(KEYS),
                   raw_receipts=[proof for _,proof in shards], **statistics(scores))
    for folder in (PRIVATE,PUBLIC):
        atomic_json(folder/'summary.json',summary)
    return summary


def rescore(job):
    proof,files,parent_hashes = job
    candidates = {k:RiverResponsePolicy(v) for k,v in files.items()}
    if any(bot.parent.digest != parent_hashes[k] for k,bot in candidates.items()):
        raise ValueError('Response policy parent differs')
    raw = PRIVATE/str(proof['first_card'])/'outcomes.jsonl.gz'
    verify_files({raw:proof['raw_sha256']})
    scores,changes = [],[]
    decisions = 0
    with closing(Bridge()) as engine, gzip.open(raw,'rt') as stream:
        for idx,row in enumerate(map(json.loads,stream)):
            hero,card = row['hero'],row['card']
            if (hero,card)!=(idx%6,proof['first_card']+idx//6):
                raise ValueError('Unpaired card')
            old,updated = {},{}
            for path in row['paths']:
                old.update({k:path['utilities'][hero] for k in path['policies']})
                keys = [k for k in path['policies'] if k in candidates]
                if not keys:
                    continue
                updated.update({k:old[k] for k in keys})
                state = replay(engine,card,[])
                for turn, move in enumerate(path['moves']):
                    if state['terminal'] or state['seat_to_act']!=move['seat']:
                        raise ValueError('Invalid baseline action prefix')
                    if move['seat']==hero and eligible(state):
                        nonce = semantic_seed(card,hero,state)
                        for key in keys:
                            if dict(candidates[key].parent.decide(state,nonce)['action'],seat=hero)!=move:
                                raise ValueError('Baseline action differs')
                            action = dict(candidates[key].decide(state,nonce)['action'],seat=hero)
                            decisions += 1
                            if action == move:
                                continue
                            if turn!=len(path['moves'])-1 or {move['kind'],action['kind']}!={'call','fold'}:
                                raise ValueError('Change outside closing passive actions')
                            terminal = engine.call(dict(op='step',action=action))
                            if not terminal['terminal'] or sum(terminal['utilities']) or len(terminal['utilities'])!=6:
                                raise ValueError('Invalid alternative payout')
                            updated[key] = terminal['utilities'][hero]
                            changes.append(dict(card=card,hero=hero,policy=key,action=action,utilities=terminal['utilities']))
                            if replay(engine,card,path['moves'][:turn])!=state:
                                raise ValueError('Inconsistent alternative prefix')
                    state = engine.call(dict(op='step',action=move))
                if not state['terminal'] or state['utilities']!=path['utilities']:
                    raise ValueError('Baseline outcome differs')
            scores.append([old[k] for k in KEYS]+[updated[k] for k in candidates])
    ledger = raw.with_name('final-changes.json')
    atomic_json(ledger,changes)
    return np.asarray(scores),dict(first_card=proof['first_card'],changed_hands=len(changes),
                                   decisions_recomputed=decisions,changes_sha256=digest(ledger))


def final_play(sha):
    models = inputs(sha)
    summary = read(PRIVATE/'summary.json')
    choice = read(RESPONSE/'selection.json')
    live = read(RESPONSE/'play-ready.json')
    verify_files({RESPONSE/'selection.json':live['selection_sha256']})
    if (not live['complete'] or not choice['evaluation_complete'] or not summary['complete']
            or choice['policy_sha256']!=live['policy_sha256'] or choice['backend']!=live['backend']
            or choice['design_sha256']!=digest(RESPONSE/'design.json') or summary['design_sha256']!=sha):
        raise ValueError('Unverified play or baseline')
    paths = {f'dec01-{s}':RESPONSE/f'play/seed-{s}/policy.json' for s in SEEDS}
    verify_files({paths[f'dec01-{s}']:live['policy_sha256'][str(s)] for s in SEEDS})
    old = {k:digest(models[k]) for k in paths}
    result = dict(design_sha256=sha, field='public-fullhouse', backend=live['backend'],
                  units='BB/100', original_card_blocks=COUNT, measured_policy_hands=COUNT*6*len(SEEDS),
                  play_ready_sha256=digest(RESPONSE/'play-ready.json'), policy_sha256=live['policy_sha256'])
    if choice['selected']=='parent' and live['backend']=='river-value-step':
        verify_files({p:old[k] for k,p in paths.items()})
        result.update(same_as_dec01=True, absolute=summary['pooled']['dec01'],
                      minus_after120=summary['pooled']['dec01_minus_after120'])
    elif choice['selected']=='candidate' and live['backend']=='river-response':
        with ProcessPoolExecutor(max_workers=2) as pool:
            rows = list(pool.map(rescore,[(p,paths,old) for p in summary['raw_receipts']]))
        scores = np.concatenate([v for v,_ in rows]).reshape(COUNT,6,3,3).mean(axis=1)
        if statistics(scores[:,:2,:]) != {k:summary[k] for k in ('pooled','by_seed')}:
            raise ValueError('Baseline aggregates differ')
        mean = scores.mean(axis=2)
        result.update(absolute=interval(mean[:,2].tolist()),minus_after120=interval((mean[:,2]-mean[:,0]).tolist()),
                      minus_dec01=interval((mean[:,2]-mean[:,1]).tolist()),raw_receipts=[r for _,r in rows])
    else:
        raise ValueError('Unknown final play policy')
    result.update(complete=True,completed_utc=utc())
    for folder in (PRIVATE,PUBLIC):
        atomic_json(folder/'final-play.json',result)
    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action',choices=('register','evaluate','final'))
    parser.add_argument('--design-sha')
    args = parser.parse_args()
    if args.action == 'register':
        print(register())
    elif args.action == 'evaluate':
        print(json.dumps(evaluate(args.design_sha),indent=2))
    else:
        with (PRIVATE/'final.lock').open('x'):
            print(json.dumps(final_play(args.design_sha),indent=2))
