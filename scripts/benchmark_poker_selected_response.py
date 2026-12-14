"""Measure the final play policy on the historical panel without using that panel for selection."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from contextlib import closing
import gzip
import json
from pathlib import Path

import numpy as np

from benchmark_poker_progress import DEALS, FIELDS, LABELS, REPORT, SEEDS, START, STUDY, replay, verify
from collect_poker_river_response import STUDY as RESPONSE
from controlled_poker_refit import read, utc, verify_files
from evaluate_average_baseline import interval, semantic_seed
from fullhouse_runtime import Bridge
from fullhouse_v3_common import atomic_json, digest
from poker_river_call_learning import eligible
from poker_river_response import RiverResponsePolicy


def register():
    design = read(RESPONSE/'design.json')
    for panel in design['collection'].values():
        for group in panel['ranges'].values():
            if any(lo < START+DEALS and hi > START for lo,hi in group.values()):
                raise ValueError('Historical panel overlaps training or adoption')
    spec = dict(registered_utc=utc(), progress_design_sha256=digest(STUDY/'design.json'),
                response_design_sha256=digest(RESPONSE/'design.json'),
                evaluator_sha256=digest(__file__), runtime_sha256=digest(Path(__file__).with_name('poker_river_response.py')),
                condition='Use only the published play policy after independent selection. No change to adoption.',
                procedure='If the incumbent is retained, verify its play hashes and reuse the full results. '
                          'If promoted, replay December 1 trajectories and rescore the eligible river decisions. '
                          'Assert that any sampled change is between passive closing actions, then check the '
                          'new terminal utility. Use the same seats, seeds, fields and independent card blocks.',
                comparisons=list(LABELS), units='BB/100')
    with (STUDY/'extension-registration.lock').open('x'):
        for folder in (STUDY, REPORT):
            atomic_json(folder/'extension-design.json',spec)
    return digest(STUDY/'extension-design.json')


def score_paths(job):
    proof, paths, names = job
    policies = {name:RiverResponsePolicy(path) for name,path in paths.items()}
    for name, policy in policies.items():
        if policy.parent.digest != read(STUDY/'design.json')['model_sha256'][name]:
            raise ValueError('Selected policy does not extend the measured parent')
    raw = STUDY/str(proof['first_deal'])/'outcomes.jsonl.gz'
    verify_files({raw:proof['raw_sha256']})
    reference = []
    changes = []
    evaluated = 0
    with closing(Bridge()) as engine, gzip.open(raw,'rt') as stream:
        for idx, row in enumerate(map(json.loads, stream)):
            block, index = divmod(idx, 6*len(FIELDS))
            field, hero = divmod(index,6)
            card = row['card']
            if (card,row['field'],row['hero']) != (proof['first_deal']+block,FIELDS[field],hero):
                raise ValueError('Unpaired historical evaluation data')
            original = {}
            revised = {}
            for path in row['paths']:
                original.update({k:path['utilities'][hero] for k in path['policies']})
                keys = [key for key in path['policies'] if key in policies]
                if not keys:
                    continue
                revised.update({k:original[k] for k in keys})
                # Reuse all preceding actions. Only call/fold on the first opposing
                # heads-up river bet can change, and both actions end the hand.
                state = replay(engine,card,[])
                for turn, move in enumerate(path['moves']):
                    if state['terminal'] or state['seat_to_act'] != move['seat']:
                        raise ValueError('Invalid recorded prefix')
                    if move['seat'] == hero and eligible(state):
                        nonce = semantic_seed(card,hero,state)
                        for key in keys:
                            if dict(policies[key].parent.decide(state,nonce)['action'],seat=hero) != move:
                                raise ValueError('Baseline action differs on replay')
                            action = dict(policies[key].decide(state,nonce)['action'],seat=hero)
                            evaluated += 1
                            if action == move:
                                continue
                            if (turn != len(path['moves'])-1 or {move['kind'],action['kind']} != {'call','fold'}):
                                raise ValueError('Selected policy changed a non-closing move')
                            terminal = engine.call(dict(op='step',action=action))
                            if not terminal['terminal'] or sum(terminal['utilities']) or len(terminal['utilities'])!=6:
                                raise ValueError('Invalid terminal alternative')
                            revised[key] = terminal['utilities'][hero]
                            changes.append(dict(card=card,field=FIELDS[field],hero=hero,policy=key,
                                                new_action=action,new_utilities=terminal['utilities']))
                            if replay(engine,card,path['moves'][:turn]) != state:
                                raise ValueError('Changed prefix during alternative settlement')
                    state = engine.call(dict(op='step', action=move))
                if not state['terminal'] or state['utilities'] != path['utilities']:
                    raise ValueError('Baseline terminal replay differs')
            if set(original) != set(names) or set(revised) != set(policies):
                raise ValueError('Evaluation policy missing')
            reference.append([original[key] for key in names]+[revised[key] for key in policies])
    if len(reference) != (proof['end_exclusive']-proof['first_deal'])*len(FIELDS)*6:
        raise ValueError('Incomplete comparison')
    ledger = raw.with_name('final-changes.json')
    atomic_json(ledger,changes)
    return np.array(reference), dict(first_deal=proof['first_deal'], changed_hands=len(changes),
                                     decisions_recomputed=evaluated, changes_sha256=digest(ledger))


def evaluate(sha):
    verify_files({folder/'extension-design.json':sha for folder in (STUDY,REPORT)})
    spec = read(STUDY/'extension-design.json')
    verify_files({Path(__file__):spec['evaluator_sha256'], RESPONSE/'design.json':spec['response_design_sha256'],
                  Path(__file__).with_name('poker_river_response.py'):spec['runtime_sha256']})
    models = verify(spec['progress_design_sha256'])
    original = read(STUDY/'summary.json')
    play = read(RESPONSE/'play-ready.json')
    chosen = read(RESPONSE/'selection.json')
    verify_files({RESPONSE/'selection.json':play['selection_sha256']})
    if (not play['complete'] or not chosen['evaluation_complete'] or not original['complete']
            or original['design_sha256'] != spec['progress_design_sha256']
            or chosen['design_sha256'] != spec['response_design_sha256']
            or chosen['policy_sha256'] != play['policy_sha256']
            or chosen['backend'] != play['backend'] or chosen['selected'] != play['selected']):
        raise ValueError('Unverified policy selection or historical data')
    paths = {f'selected-{s}':RESPONSE/f'play/seed-{s}/policy.json' for s in SEEDS}
    verify_files({paths[f'selected-{s}']:play['policy_sha256'][str(s)] for s in SEEDS})
    result = dict(backend=play['backend'], selected=play['selected'], design_sha256=sha,
                  original_card_blocks=DEALS, measured_policy_hands=DEALS*len(FIELDS)*6*len(SEEDS),
                  historical_summary_sha256=digest(STUDY/'summary.json'), policy_sha256=play['policy_sha256'],
                  play_ready_sha256=digest(RESPONSE/'play-ready.json'), units='BB/100')
    if chosen['selected'] == 'parent' and chosen['backend'] == 'river-value-step':
        verify_files({path:digest(models[key]) for key,path in paths.items()})
        result['same_as_selected_in_historical_summary'] = True
    elif chosen['selected'] == 'candidate' and chosen['backend'] == 'river-response':
        names = list(models)
        with ProcessPoolExecutor(max_workers=2) as pool:
            rows = list(pool.map(score_paths, [(p,paths,names) for p in original['raw_receipts']]))
        matrix = np.concatenate([row for row,_ in rows]).reshape(DEALS,len(FIELDS),6,-1).mean(axis=2)
        final = matrix[:,:,len(names):].mean(axis=2)
        history = {k:matrix[:,:,[i for i,n in enumerate(names) if n.split('-')[0]==k]].mean(axis=2)
                   for k in LABELS}
        def compare(index):
            old = {k:values[:,index].mean(axis=1) for k,values in history.items()}
            scores = final[:,index].mean(axis=1)
            return dict(absolute=interval(scores.tolist()),
                        paired={k:interval((scores-series).tolist()) for k,series in old.items()})
        result.update(raw_receipts=[proof for _,proof in rows],equal_field=compare(slice(None)),
                      by_field={field:compare([i]) for i,field in enumerate(FIELDS)})
    else:
        raise ValueError('Unknown play route')
    result.update(complete=True, completed_utc=utc())
    for folder in (STUDY, REPORT):
        atomic_json(folder/'final-play.json',result)
    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action',choices=('register','evaluate'))
    parser.add_argument('--design-sha')
    args = parser.parse_args()
    if args.action == 'register':
        print(register())
    else:
        with (STUDY/'extension.lock').open('x'):
            print(json.dumps(evaluate(args.design_sha),indent=2))
