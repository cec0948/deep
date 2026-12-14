"""Common-card, end-to-end comparison of original, trained and selected policies."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from contextlib import closing
import gzip
import json
import os
from pathlib import Path

import numpy as np

from controlled_poker_refit import read, utc, verify_files
from evaluate_average_baseline import _validate_reply, interval, semantic_seed
from fullhouse_runtime import BRIDGE, SOURCE, Bridge, Fullhouse
from fullhouse_v3_common import ROOT, atomic_json, digest, process_start
from fullhouse_v4_runtime import FullhouseV4
from poker_reference_opponents import checked_action
from poker_river_value_step import RiverValueStepPolicy
from poker_solverlike_opponent import SolverLikeOpponent

NAME = 'poker-progress-20261214'
STUDY, REPORT = ROOT/'artifacts'/NAME, ROOT/'reports'/NAME
EARLY = ROOT/'artifacts/compact-v4/20261112T025126577365Z'
LATER = ROOT/'artifacts/compact-v4/20261112T032318825281Z'
PLAY = ROOT/'artifacts/preflop-followup/480-v1/river-quarter-confirmation-20261201'
SEEDS = (342, 343, 344)
FIELDS = ('public-fullhouse', 'solverlike')
START, DEALS = 2250000000, 2000
LABELS = ('initial', 'after1', 'after60', 'after120', 'selected')
MATCHES = [('after1', 'initial'), ('after60', 'after1'), ('after120', 'after60'),
           ('selected', 'initial'), ('selected', 'after1'), ('selected', 'after60'),
           ('selected', 'after120')]


def sources():
    """Verify initial and first-update exports, trained checkpoints and live manifests."""
    ready = read(PLAY/'play-ready.json')
    if ready['backend'] != 'river-value-step' or ready['selection_sha256'] != digest(PLAY/'selection.json'):
        raise ValueError('Unrecognized deployment')
    models = {}
    for seed in SEEDS:
        folder = EARLY/f'seed-{seed}'
        pre = read(folder/'mixture_00006.json')['models']
        first = folder/'policy_00001.npz'
        trained = folder/'policy_00002.npz'
        if seed == SEEDS[0]:
            with np.load(first) as data:
                for key in data.files:
                    if key.startswith(('trunk_', 'adv_', 'val_', 'opening_')) and key != 'opening_scale':
                        if np.any(data[key]):
                            raise ValueError('Initial policy weights must all be zero')
            models['initial'] = first
        if digest(first) != digest(models['initial']):
            raise ValueError('Initial policies unexpectedly differ across seeds')
        verify_files({first:pre[0]['sha256'], trained:pre[1]['sha256']})
        models[f'after1-{seed}'] = trained
        for level, base in ((60, EARLY), (120, LATER)):
            weights = base/f'seed-{seed}'/f'current_{level:05d}.npz'
            old = read(base/f'evaluation/public-seed-{seed}-current-{level}/results.json')
            verify_files({weights:old['candidate_sha256'], base/'source/bot/features.py':old['source_features_sha256']})
            models[f'after{level}-{seed}'] = weights
        live = PLAY/f'play/seed-{seed}/policy.json'
        verify_files({live:ready['policy_sha256'][str(seed)]})
        models[f'selected-{seed}'] = live
    return models


def dependencies():
    code = ['benchmark_poker_progress.py', 'fullhouse_runtime.py', 'fullhouse_v4_runtime.py',
            'poker_solverlike_opponent.py', 'poker_reference_opponents.py', 'evaluate_average_baseline.py',
            'poker_river_value_step.py', 'poker_river_call_diverse.py', 'poker_river_dominance.py',
            'poker_river_call_learning.py', 'poker_flop_repair.py', 'poker_preflop_specialist.py']
    files = [BRIDGE, EARLY/'source/bot/features.py', LATER/'source/bot/features.py',
             SOURCE/'data/deep_cfr_model.npz', SOURCE/'bots/adversarial/solver_like.py',
             SOURCE/'bot/features.py', SOURCE/'bot/deep_cfr_lookup.py', PLAY/'selection.json',
             *(ROOT/'scripts'/name for name in code)]
    return {str(f.relative_to(ROOT)):digest(f) for f in files}


def register():
    manifest = dict(registered_utc=utc(), first_deal=START, original_card_blocks=DEALS,
                    fields=FIELDS, training_seeds=SEEDS, seats=list(range(6)), button=0,
                    source_sha256=dependencies(), model_sha256={k:digest(v) for k,v in sources().items()},
                    labels=LABELS, paired_differences=MATCHES, bb_chips=100, changes_deployment=False,
                    unit='One shared deal. Average seats, fixed seeds and, for the pooled result, fields within each deal.',
                    initial='All three pre-update policies are byte-identical. Play one copy per seat and field.',
                    uncertainty='Nominal two-sided 95% paired normal intervals over card blocks, conditional on fixed policies.',
                    selected='Deployed December 1 river-value-step, with all upstream play decisions.',
                    after1='policy_00002 is the policy after the first update, before the second update.')
    for folder in (STUDY, REPORT):
        folder.mkdir(exist_ok=False)
        atomic_json(folder/'design.json', manifest)
    return digest(STUDY/'design.json')


def verify(sha):
    verify_files({STUDY/'design.json':sha, REPORT/'design.json':sha})
    cfg = read(STUDY/'design.json')
    models = sources()
    if dependencies() != cfg['source_sha256'] or {k:digest(v) for k,v in models.items()} != cfg['model_sha256']:
        raise ValueError('Registered policies or evaluation code changed')
    return models


def replay(engine, card, prefix):
    state = engine.call(dict(op='reset', seed=card, button=0))
    for move in prefix:
        if state['terminal'] or move['seat'] != state['seat_to_act']:
            raise ValueError('Replay actor mismatch')
        state = engine.call(dict(op='step', action=move))
    return state


def play(engine, card, hero, policies, opponent):
    """Policies taking an identical action have the same continuation up to their next decision."""
    def visit(state, group, moves):
        while not state['terminal']:
            if len(moves) >= 512:
                raise ValueError('Excessive action count')
            actor = state['seat_to_act']
            seed = semantic_seed(card, hero, state)
            if actor == hero:
                branches = {}
                for name in group:
                    answer = _validate_reply(state, policies[name].decide(state, seed))
                    move = checked_action(state, answer['action'])
                    branches.setdefault((move['kind'], move.get('to')), []).append(name)
                if len(branches) > 1:
                    for index, ((kind, amount), subset) in enumerate(branches.items()):
                        if index and replay(engine, card, moves) != state:
                            raise ValueError('Shared prefix did not replay to the same state')
                        action = dict(kind=kind, seat=hero)
                        if amount is not None:
                            action['to'] = amount
                        child = engine.call(dict(op='step', action=action))
                        yield from visit(child, subset, [*moves, action])
                    return
            else:
                answer = _validate_reply(state, opponent.decide(state, seed))
                move = checked_action(state, answer['action'])
            moves.append(dict(move, seat=actor))
            state = engine.call(dict(op='step', action=moves[-1]))
        yield dict(policies=group, moves=moves, utilities=state['utilities'])

    return list(visit(replay(engine, card, []), list(policies), []))


def partition(job):
    sha, start, stop = job
    models = verify(sha)
    policies = {}
    for name, path in models.items():
        if name.startswith('selected-'):
            policies[name] = RiverValueStepPolicy(path)
        else:
            campaign = LATER if name.startswith('after120-') else EARLY
            policies[name] = FullhouseV4(path, campaign/'source')
    opponents = {'public-fullhouse':Fullhouse(), 'solverlike':SolverLikeOpponent()}
    folder = STUDY/str(start)
    folder.mkdir()
    pid = os.getpid()
    def update(phase, cards):
        atomic_json(folder/'status.json', dict(observed_utc=utc(), pid=pid, start_token=process_start(pid),
                                               phase=phase, cards=cards, planned=stop-start))
    update('playing', 0)
    raw = folder/'outcomes.jsonl.gz'
    with closing(Bridge()) as engine, gzip.open(raw, 'xt', compresslevel=1) as out:
        for card in range(start,stop):
            for field, opponent in opponents.items():
                for hero in range(6):
                    rows = play(engine, card, hero, policies, opponent)
                    out.write(json.dumps(dict(card=card, field=field, hero=hero, paths=rows),
                                         separators=(',',':'), allow_nan=False)+'\n')
            if (card-start+1) % 50 == 0:
                update('playing', card-start+1)
    update('verifying', 0)
    values = np.empty((stop-start,len(FIELDS),6,len(models)))
    branches = 0
    with closing(Bridge()) as engine, gzip.open(raw, 'rt') as stream:
        for idx, row in enumerate(map(json.loads, stream)):
            block, within = divmod(idx, 6*len(FIELDS))
            field, hero = divmod(within, 6)
            if (row['card'],row['field'],row['hero']) != (start+block,FIELDS[field],hero):
                raise ValueError('Missing or repeated evaluation row')
            payouts = {}
            for path in row['paths']:
                result = replay(engine, row['card'], path['moves'])
                utilities = result['utilities']
                if (not result['terminal'] or len(utilities) != 6 or sum(utilities) != 0
                        or utilities != path['utilities'] or any(type(u) is not int for u in utilities)):
                    raise ValueError('Incorrect terminal payout')
                branches += 1
                for name in path['policies']:
                    if name in payouts:
                        raise ValueError('Duplicate terminal outcome')
                    payouts[name] = utilities[hero]
            if payouts.keys() != models.keys():
                raise ValueError('Missing model outcome')
            values[block,field,hero,:] = [payouts[k] for k in models]
            if (idx+1) % 1200 == 0:
                update('verifying', block+1)
    if idx+1 != (stop-start)*len(FIELDS)*6:
        raise ValueError('Incomplete evaluation')
    verify(sha)
    update('complete',stop-start)
    return values, dict(first_deal=start, end_exclusive=stop, terminal_branches_replayed=branches,
                        raw_sha256=digest(raw), verified_policy_hands=values.size)


def summarize(sha, models, results):
    raw = np.concatenate([values for values,_ in results],axis=0)
    if raw.shape != (DEALS,len(FIELDS),6,len(models)):
        raise ValueError('Card coverage mismatch')
    # 100 chips = 1 BB, so mean chips/hand equals BB/100.
    seated = raw.mean(axis=2)
    grouped = {label:seated[:,:,[i for i,name in enumerate(models) if name.split('-')[0]==label]].mean(axis=2)
               for label in LABELS}
    def stats(series):
        return dict(absolute={k:interval(v.tolist()) for k,v in series.items()},
                    paired={a+'_minus_'+b:interval((series[a]-series[b]).tolist()) for a,b in MATCHES})
    return dict(complete=True, completed_utc=utc(), design_sha256=sha, original_card_blocks=DEALS,
                policy_hands=int(raw.size), units='BB/100', raw_receipts=[proof for _,proof in results],
                by_field={k:stats({label:a[:,i] for label,a in grouped.items()}) for i,k in enumerate(FIELDS)},
                equal_field=stats({label:a.mean(axis=1) for label,a in grouped.items()}),
                seed_diagnostics={field:{name:float(seated[:,i,j].mean()) for j,name in enumerate(models)}
                                  for i,field in enumerate(FIELDS)})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=['register','evaluate'])
    parser.add_argument('--design-sha')
    args = parser.parse_args()
    if args.action == 'register':
        print(register())
        return
    sha = args.design_sha
    models = verify(sha)
    midpoint = START + DEALS//2
    with (STUDY/'run.lock').open('x'), ProcessPoolExecutor(max_workers=2) as pool:
        results = list(pool.map(partition, [(sha,START,midpoint),(sha,midpoint,START+DEALS)]))
    verify(sha)
    summary = summarize(sha, models, results)
    for folder in (STUDY,REPORT):
        atomic_json(folder/'summary.json',summary)
    print(json.dumps(summary['equal_field'],indent=2))


if __name__ == '__main__':
    main()
