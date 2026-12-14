"""Re-settle all three branches and audit sampled policy trajectories and coverage."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from contextlib import closing
import random

from collect_poker_blind_option import (BB, REPORT, STUDY, act, lineup, opening, replay,
                                        require, step, verified)
from controlled_poker_refit import utc
from evaluate_average_baseline import semantic_seed
from fullhouse_runtime import Bridge
from fullhouse_v3_common import atomic_json, digest
from poker_blind_option import eligible
from train_poker_blind_option import ledger, receipts
from pathlib import Path


def check_cell(job):
    spec, sha, item = job
    table = lineup(item['group'],item['seed'])
    reached = set()
    first = item['first_card']
    rng = random.Random(f'blind-audit:{first}')
    sampled = set(rng.sample(range(item['limped']),min(48,item['limped'])))
    with closing(Bridge()) as engine:
        for i,(row,_,_) in enumerate(ledger(spec,sha,item)):
            card, state, prefix = row['card'],row['state'],row['prefix']
            reached.add(card)
            require(eligible(state) and len(prefix)==5,'Wrong root')
            if i in sampled:
                require(opening(engine,table,card)==(state,prefix),'Different first orbit')
                d = table[BB].decide(state,semantic_seed(card,BB,state))
                require(row['distribution']==d['distribution'],'Parent output differs')
            boards = {}
            for path in row['paths']:
                s = replay(engine,card,prefix)
                require(s==state,'Different state after replay')
                for j,move in enumerate(path['moves']):
                    require(not s['terminal'] and move['seat']==s['seat_to_act'],'Invalid turn')
                    board = s['community_cards']
                    for k,c in enumerate(board):
                        require(boards.setdefault(k,c)==c,'Different shared board')
                    if i in sampled and j:
                        require(act(table,s,card)==move,'Continuation changed')
                    s = step(engine,move)
                require(s['terminal'] and s['utilities']==path['utilities'],'Invalid terminal payout')
        controls = rng.sample(range(first,first+item['scanned']),128)
        for card in controls:
            root,_ = opening(engine,table,card)
            require((root is not None)==(card in reached),'Unexpected or omitted eligible deal')
    proof = dict(group=item['group'],seed=item['seed'],ledger_sha256=item['ledger_sha256'],
                 replayed_deals=len(reached),verified_terminals=3*len(reached),
                 checked_policy_deals=len(sampled),coverage_sample=len(controls))
    atomic_json(STUDY/item['part']/item['group']/f"seed-{item['seed']}"/'audit.json',proof)
    return proof


def audit(sha,part):
    spec = verified(sha)
    items = receipts(sha,part)
    with ProcessPoolExecutor(max_workers=4) as pool:
        cells = list(pool.map(check_cell,[(spec,sha,item) for item in items]))
    result = dict(complete=True,utc=utc(),design_sha256=sha,summary_sha256=digest(STUDY/f'{part}-summary.json'),
                  auditor_sha256=digest(Path(__file__)),cells=cells,
                  verified_terminals=sum(c['verified_terminals'] for c in cells))
    for folder in (STUDY,REPORT):
        atomic_json(folder/f'{part}-audit.json',result)
    return result['verified_terminals']


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('part',choices=['train','holdout'])
    parser.add_argument('design_sha')
    args = parser.parse_args()
    with (STUDY/f'{args.part}-audit.lock').open('x'):
        print(audit(args.design_sha,args.part))
