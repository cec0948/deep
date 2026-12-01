"""Collect independent naturally reached river decisions for the frozen quarter-step experiment."""

import argparse
from contextlib import closing
import gzip
import hashlib
import json
import os
from pathlib import Path
import random
import sys

from collect_poker_river_call_continuation import Table, field
from collect_poker_river_calls import sample
from controlled_poker_refit import read, utc, verify_files
from evaluate_poker_river_value_step_coverage import LINEUPS, Opponent
from fullhouse_runtime import BRIDGE, Bridge
from fullhouse_v3_common import PYTHON, ROOT, atomic_json, digest, process_start
from poker_river_call_diverse import DiverseRiverCallPolicy
from run_poker_preflop_confirmation import run_jobs


REL = Path('preflop-followup/480-v1/river-quarter-confirmation-20261201')
STUDY, REPORT = ROOT/'artifacts'/REL, ROOT/'reports'/REL
PRIOR = STUDY.parent/'river-call-continuation-20261127'
LEARNED_STUDY = STUDY.parent/'river-value-step-20261201'
SCRIPT = Path(__file__).resolve()
SEEDS = (342, 343, 344)
FIELDS = ('public-fullhouse', 'solverlike', 'fullhouse-river-pressure', 'solverlike-river-tight-value', 'pressure')
HYBRID = {'fullhouse-river-pressure': 'fullhouse-then-pressure',
          'solverlike-river-tight-value': 'solverlike-then-tight'}
PRESSURE_HANDS = 100000
ENVELOPE = 250000


def hero_seat(group, start, deal, seed):
    if group != 'pressure':
        return (deal-start) % 6
    # Separate deterministic stream from the native card shuffle and from all six action streams.
    return random.Random(f'quarter-reach-seat-v1:{seed}:{deal}').randrange(6)


def opponent_for(group, seed):
    if group not in HYBRID:
        if group not in FIELDS:
            raise ValueError(f'Unknown opponent group {group}')
        return field(group, seed)
    key = HYBRID[group]
    policy = Opponent(key, seed)
    early, river = LINEUPS[key]
    manifest = dict(early=early, early_sha256=policy.early_sha, river=river, river_sha256=policy.river_sha,
                    router_sha256=digest(SCRIPT.with_name('evaluate_poker_river_value_step_coverage.py')))
    identity = hashlib.sha256(json.dumps(manifest, sort_keys=True, separators=(',', ':')).encode()).hexdigest()
    return policy, identity


def design(sha):
    verify_files({STUDY/'design.json':sha, REPORT/'design.json':sha})
    plan = read(STUDY/'design.json')
    verify_files({PRIOR/'selection.json':plan['parent_selection_sha256'], BRIDGE:plan['native_engine_sha256']})
    verify_files({SCRIPT.with_name(n):h for n,h in plan['collection_source_sha256'].items()})
    if tuple(plan['seeds']) != SEEDS or set(plan['holdout']['ranges']) != set(FIELDS):
        raise ValueError('Unregistered seeds or opponent groups')
    for index, group in enumerate(FIELDS):
        for slot, seed in enumerate(SEEDS):
            start = 2160000000 + (3*index+slot)*ENVELOPE
            if plan['holdout']['ranges'][group][str(seed)] != [start, start+ENVELOPE]:
                raise ValueError('Unexpected holdout range')
    return plan


def collect(sha, group, seed):
    plan = design(sha)
    sid = str(seed)
    start, limit = plan['holdout']['ranges'][group][sid]
    pure_pressure = group == 'pressure'
    stop = start+PRESSURE_HANDS if pure_pressure else limit
    target = None if pure_pressure else 128 if group in HYBRID else 192
    original = read(PRIOR/'selection.json')
    ref = original['policies'][sid]
    if original['backend'] != 'river-call-continuation' or ref['sha256'] != plan['parent_policy_sha256'][sid]:
        raise ValueError('Hero does not match registered selected policy')
    verify_files({ref['path']:ref['sha256']})
    incumbent = DiverseRiverCallPolicy(ref['path'])
    opponent, identity = opponent_for(group, seed)
    if identity != plan['opponents'][group]:
        raise ValueError('Opponent identity differs from the fixed design')
    table = Table('holdout', incumbent, opponent, None)
    folder = STUDY/'holdout'/group/f'seed-{seed}'
    folder.mkdir(parents=True)
    partial = folder/'positions.partial.gz'
    n, last_qualifying = 0, None
    started = utc()
    seat_counts = [0]*6
    with closing(Bridge()) as engine, gzip.open(partial, 'xt', compresslevel=1) as stream:
        runtime = dict(worker_pid=os.getpid(), worker_start=process_start(os.getpid()), worker_argv=sys.argv,
                       native_pid=engine.p.pid, native_start=process_start(engine.p.pid), native_argv=engine.p.args)
        for deal in range(start, stop):
            hero = hero_seat(group, start, deal, seed)
            seat_counts[hero] += 1
            table.start_hand(deal, hero, seed)
            row = sample(engine, table, incumbent, table, deal, hero)
            if row is not None:
                if row.pop('v1_distribution') != row['parent_distribution']:
                    raise ValueError('Selected parent distribution changed in collector')
                row.update(split='holdout', group=group, seed=seed)
                stream.write(json.dumps(row, separators=(',', ':'), allow_nan=False)+'\n')
                n += 1
                last_qualifying = deal
                if target is not None and n == target:
                    break
            if (deal-start+1) % 5000 == 0:
                atomic_json(folder/'progress.json', dict(utc=utc(), attempted_deals=deal-start+1, positions=n))
        engine_hash = digest(engine.p.args[0])
    attempted = deal-start+1
    if (pure_pressure and attempted != PRESSURE_HANDS) or (target is not None and n != target):
        atomic_json(folder/'range-exhausted.json',dict(positions=n, target=target, scanned=attempted))
        raise ValueError(f'Registered coverage incomplete for {group}/{seed}')
    design(sha)
    verify_files({ref['path']:ref['sha256'], BRIDGE:engine_hash})
    ledger = folder/'positions.jsonl.gz'
    partial.rename(ledger)
    atomic_json(folder/'collection-complete.json', dict(
        complete=True, started_utc=started, completed_utc=utc(), design_sha256=sha, seed=seed,
        split='holdout', group=group, positions=n, attempted_deals=attempted, first_card=start, last_card=deal,
        last_qualifying_card=last_qualifying, stopping_rule='fixed_deals' if pure_pressure else 'fixed_positions',
        seat_counts=seat_counts, native_settlements=2*n, opponent_sha256=identity, parent_policy_sha256=ref['sha256'],
        position_ledger_sha256=digest(ledger), collector_sha256=digest(SCRIPT), native_engine_sha256=engine_hash,
        runtime=runtime))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--sha', required=True)
    parser.add_argument('--group', choices=FIELDS)
    parser.add_argument('--seed', type=int, choices=SEEDS)
    args = parser.parse_args()
    if bool(args.group) != bool(args.seed):
        parser.error('--group and --seed must be supplied together')
    if args.group:
        collect(args.sha, args.group, args.seed)
        return
    design(args.sha)
    commands = {f'{g}-{s}':[str(PYTHON), str(SCRIPT), '--sha', args.sha, '--group', g, '--seed', str(s)]
                for g in FIELDS for s in SEEDS}
    with (STUDY/'collection.lock').open('x'):
        run_jobs(STUDY, commands, 4, 'collection')
    receipts = [read(STUDY/'holdout'/g/f'seed-{s}'/'collection-complete.json') for g in FIELDS for s in SEEDS]
    summary = dict(complete=True, completed_utc=utc(), design_sha256=args.sha, cells=receipts,
                   original_hands=sum(r['attempted_deals'] for r in receipts),
                   eligible_original_hands=sum(r['positions'] for r in receipts))
    atomic_json(STUDY/'collection-summary.json',summary)


if __name__ == '__main__':
    main()
