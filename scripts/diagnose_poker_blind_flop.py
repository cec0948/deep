"""Exploratory first-flop ablation on the already evaluated Fullhouse blind-option deals."""
from concurrent.futures import ProcessPoolExecutor
from contextlib import closing
import gzip
import json
import math
from pathlib import Path
import statistics

from collect_poker_blind_option import (BB, REPORT, SEEDS, STUDY, act, lineup, replay, require,
                                        rollout, step)
from controlled_poker_refit import read, utc
from fullhouse_runtime import Bridge
from fullhouse_v3_common import atomic_json, digest
from score_poker_blind_option import frozen
from train_poker_blind_option import ledger, receipts


def measure(job):
    spec, sha, item = job
    table = lineup(item['group'],item['seed'])
    cases = []
    output = STUDY/'holdout'/item['group']/f"seed-{item['seed']}"/'first-flop.jsonl.gz'
    with closing(Bridge()) as engine, gzip.open(output,'xt') as stream:
        for row,_,_ in ledger(spec,sha,item):
            card = row['card']
            state = replay(engine,card,row['prefix'])
            require(state==row['state'],'Bad prefix')
            move = act(table,state,card)
            original, = [p for p in row['paths'] if p['moves'][0]==move]
            prefix = list(row['prefix'])
            for action in original['moves']:
                if state['street']=='flop' and state['seat_to_act']==BB:
                    break
                prefix.append(action)
                state = step(engine,action)
            else:
                continue
            require(act(table,state,card)==action,'Flop action mismatch')
            options = ['check'] if state['can_check'] else ['fold','call']
            actual = original['utilities'][BB]
            backup = {}
            for option in options:
                if action['kind']==option:
                    backup[option] = actual
                    continue
                require(replay(engine,card,prefix)==state,'Different card or state')
                path = rollout(engine,table,card,dict(kind=option))
                terminal = replay(engine,card,prefix+path['moves'])
                require(terminal['terminal'] and terminal['utilities']==path['utilities'],'Bad branch payout')
                backup[option] = terminal['utilities'][BB]
            case = dict(card=card,preflop=move['kind'],action=action['kind'],actual=actual,
                        alternative=backup,limpers=sum(m['kind']=='call' for m in row['prefix']))
            cases.append(case)
            stream.write(json.dumps(case)+'\n')
    return cases,dict(seed=item['seed'],deals=item['scanned'],limped=item['limped'],
                      reached_flop=len(cases),ledger_sha256=digest(output))


def analyze(sets, proofs, option):
    samples = [[(c['alternative'][option]-c['actual'])/100 for c in group if option in c['alternative']]
               for group in sets]
    mean = statistics.mean(statistics.mean(v) for v in samples)
    width = 1.96*math.sqrt(sum(statistics.variance(v)/len(v) for v in samples))/len(samples)
    contribution = statistics.mean(sum(v)*100/(6*p['deals']) for v,p in zip(samples,proofs,strict=True))
    return dict(reached=sum(map(len,samples)),changed=sum(1 for group in sets for c in group
                if option in c['alternative'] and option!=c['action']),mean_bb=mean,lower=mean-width,
                upper=mean+width,observed_contribution_bb_per_100=contribution)


def main():
    selection = read(STUDY/'selection.json')
    sha = selection['design_sha256']
    spec,_ = frozen(sha)
    require(selection['selected']=='parent' and selection['evaluation_complete']
            and read(STUDY/'play-ready.json')['selection_sha256']==digest(STUDY/'selection.json'),
            'Expected the incumbent for this diagnosis')
    cells = [c for c in receipts(sha,'holdout') if c['group']=='public-fullhouse']
    require([c['seed'] for c in cells]==list(SEEDS),'Incomplete Fullhouse panel')
    with ProcessPoolExecutor(max_workers=3) as pool:
        results = list(pool.map(measure,[(spec,sha,c) for c in cells]))
    sets,proofs = zip(*results)
    summary = dict(complete=True,utc=utc(),original_selection_sha256=digest(STUDY/'selection.json'),
                   evaluator_sha256=digest(Path(__file__)),descriptive_only=True,affects_selection=False,
                   field='public-fullhouse',receipts=proofs,
                   comparison='Force check when free or fold/call facing a bet at first BB flop action. '
                              'Change only this action. Positive means reference outperformed incumbent. '
                              'Nominal 95% intervals per reached action. Same deals as holdout, no tuning.',
                   choices={option:analyze(sets,proofs,option) for option in ('check','fold','call')})
    for folder in (STUDY,REPORT):
        atomic_json(folder/'first-flop-diagnosis.json',summary)
    print(summary['choices'])


if __name__=='__main__':
    with (STUDY/'first-flop.lock').open('x'):
        main()
