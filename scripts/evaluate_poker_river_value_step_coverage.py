"""Preregister and measure two supplementary river lineups for the frozen value-step policy."""
import argparse
from collections import Counter
from contextlib import closing
import gzip
import json
from pathlib import Path

from audit_poker_river_call_learning import geometry, payouts
from collect_poker_river_call_continuation import Table, field
from collect_poker_river_calls import sample
from collect_poker_river_value_step import PRIOR, REPORT, SEEDS, STUDY
from controlled_poker_refit import read, utc, verify_files
from evaluate_average_baseline import semantic_seed
from fullhouse_runtime import BRIDGE, Bridge
from fullhouse_v3_common import PYTHON, ROOT, atomic_json, digest
from poker_river_call_diverse import DiverseRiverCallPolicy
from poker_river_value_step import RiverValueStepPolicy
from run_poker_preflop_confirmation import run_jobs
from score_poker_river_call_learning import settlement
from score_poker_river_continuation import cell_summary, summarize_cells, verify_reach
from score_poker_river_value_step import audit_scan, check_update, inputs
from score_poker_street_progress import require

PRIVATE, PUBLIC = STUDY / 'coverage', REPORT / 'coverage'
SCRIPT = Path(__file__).resolve()
LINEUPS = {'fullhouse-then-pressure': ('public-fullhouse', 'pressure'),
           'solverlike-then-tight': ('solverlike', 'tight-value')}


class Opponent:
    def __init__(self, group, seed):
        early, river = LINEUPS[group]
        self.early, self.early_sha = field(early, seed)
        self.river, self.river_sha = field(river, seed)

    def decide(self, state, seed):
        policy = self.river if state['street'] == 'river' else self.early
        return policy.decide(state, seed)


def register():
    study_sha = digest(STUDY / 'design.json')
    original, candidate, parent = inputs(study_sha)
    start = 2150000000
    require(all(end <= start for group in original['collection']['holdout']['ranges'].values()
                for _, end in group.values()), 'Original evaluation range overlaps')
    ranges, opponents = {}, {}
    for group, (early, river) in LINEUPS.items():
        ranges[group] = {}
        opponent = Opponent(group, SEEDS[0])
        opponents[group] = dict(before_river=early, river=river, early_sha=opponent.early_sha,
                                river_sha=opponent.river_sha)
        for seed in SEEDS:
            ranges[group][str(seed)] = [start, start + 250000]
            start += 250000
    native_source = ROOT / 'native/noregrets-json/bridge.rs'
    require('r["seed"].as_u64()' in native_source.read_text(), 'Native reset seed type differs')
    with closing(Bridge()) as engine:
        require(not engine.call(dict(op='reset', seed=start-1, button=0))['terminal'], 'Upper-bound reset failed')
    frozen = dict(candidate=digest(STUDY/'candidate.json'), model=candidate['model_sha256'],
                  parent=digest(PRIOR/'selection.json'), parent_policies={k:v['sha256'] for k,v in parent.items()},
                  candidate_policies=candidate['policy_sha256'])
    sources = [SCRIPT.name, 'collect_poker_river_calls.py', 'collect_poker_river_call_continuation.py',
               'score_poker_river_continuation.py', 'score_poker_river_value_step.py',
               'score_poker_river_call_learning.py', 'audit_poker_river_call_learning.py',
               'poker_reference_opponents.py', 'poker_solverlike_opponent.py', 'fullhouse_runtime.py']
    record = dict(registered_utc=utc(), study_design_sha256=study_sha, frozen=frozen, opponents=opponents,
                  ranges=ranges, positions_per_seed_field=128, seeds=list(SEEDS), native_engine_sha256=digest(BRIDGE),
                  native_source_sha256=digest(native_source),
                  source_hashes={name: digest(SCRIPT.with_name(name)) for name in sources},
                  hero='Selected parent all streets, rotate hero over original deals, stop at first eligible root.',
                  measure='Paired chip advantage using both native terminal actions; mean equally across fields '
                          'and fixed seeds. Also estimate contribution per 100 original hands, including zero '
                          'outside eligible decisions. Intervals condition on the six fixed cells.',
                  diagnostic_only=True, changes_adoption_criteria=False, new_training=0,
                  original_all_pressure_observations_required_per_seed=256)
    for root in (PRIVATE, PUBLIC):
        root.mkdir()
        atomic_json(root/'design.json', record)
    return digest(PRIVATE/'design.json')


def frozen_inputs(sha):
    verify_files({PRIVATE/'design.json':sha, PUBLIC/'design.json':sha})
    spec = read(PRIVATE/'design.json')
    _, candidate, parent = inputs(spec['study_design_sha256'])
    verify_files({STUDY/'candidate.json':spec['frozen']['candidate'], PRIOR/'selection.json':spec['frozen']['parent'],
                  BRIDGE:spec['native_engine_sha256'], ROOT/'native/noregrets-json/bridge.rs':spec['native_source_sha256'],
                  **{SCRIPT.with_name(n):h for n,h in spec['source_hashes'].items()}})
    require(candidate['model_sha256'] == spec['frozen']['model'] and
            candidate['policy_sha256'] == spec['frozen']['candidate_policies'] and
            {s:r['sha256'] for s,r in parent.items()} == spec['frozen']['parent_policies'], 'Policy pin drift')
    return spec, candidate, parent


def cell(sha, group, seed):
    spec, candidate, parent = frozen_inputs(sha)
    sid = str(seed)
    start, stop = spec['ranges'][group][sid]
    target = spec['positions_per_seed_field']
    opponent = Opponent(group, seed)
    require((opponent.early_sha, opponent.river_sha) == (spec['opponents'][group]['early_sha'],
            spec['opponents'][group]['river_sha']), 'Unexpected opponents')
    incumbent = DiverseRiverCallPolicy(parent[sid]['path'])
    learner = RiverValueStepPolicy(candidate['policies'][sid]['path'])
    fractions = read(candidate['model']['path'])['fractions']
    table = Table('holdout', incumbent, opponent, None)
    folder = PRIVATE/group/f'seed-{seed}'
    folder.mkdir(parents=True)
    partial = folder/'positions.partial.gz'
    n = 0
    with closing(Bridge()) as engine:
        with gzip.open(partial, 'xt', compresslevel=1) as out:
            for offset, deal in enumerate(range(start, stop)):
                hero = offset % 6
                table.start_hand(deal, hero, seed)
                row = sample(engine, table, incumbent, table, deal, hero)
                if row is not None:
                    require(row.pop('v1_distribution') == row['parent_distribution'], 'Collector altered hero')
                    out.write(json.dumps(row, separators=(',', ':'), allow_nan=False) + '\n')
                    n += 1
                    if n == target:
                        break
                if (offset + 1) % 2000 == 0:
                    atomic_json(folder/'progress.json', dict(positions=n, attempted_deals=offset+1, utc=utc()))
        require(n == target, f'Reserved range exhausted: {n}/{target}')
        ledger = folder/'positions.jsonl.gz'
        partial.rename(ledger)
        attempted = offset+1
        values, shifts, sizes, odds, seen, buckets = [], [], [], [], set(), Counter()
        raises = 0
        last = start-1
        with gzip.open(ledger, 'rt') as rows:
            for row in map(json.loads, rows):
                deal = row['deal_seed']
                require(last < deal < stop and row['hero'] == (deal-start)%6, 'Unexpected root order')
                last = deal
                seen.add(deal)
                verify_reach(row, incumbent, opponent, engine)
                state, chips = settlement(row, engine)
                require(geometry(state), 'Ineligible root')
                payouts(row)
                nonce = semantic_seed(deal, row['hero'], state)
                old, new = incumbent.decide(state, nonce), learner.decide(state, nonce)
                require(row['parent_distribution'] == old['distribution'], 'Wrong incumbent')
                shift, _, bucket = check_update(state, old, new, incumbent.model, fractions, nonce)
                if 'raise' in (old['action']['kind'], new['action']['kind']):
                    require(old['action'] == new['action'], 'Sampled raise changed')
                    raises += 1
                buckets[bucket] += 1
                values.append(shift*chips/100.)
                shifts.append(shift)
                sizes.append(state['amount_owed'])
                odds.append(state['amount_owed']/(state['pot']+state['amount_owed']))
        require(len(seen) == target and last-start+1 == attempted, 'Wrong number of deals or roots')
        audited = audit_scan(engine, start, last, seen, incumbent, opponent)
    result = cell_summary(values, shifts, sizes, odds, attempted)
    result.update(seed=seed, field=group, protected_unchanged=buckets['protected'], bucket_counts=dict(buckets),
                  sampled_raises_unchanged=raises, raise_distributions_verified=len(values), first_card=start,
                  last_card=last, deal_denominators_spot_checked=audited, ledger_sha256=digest(ledger),
                  design_sha256=sha, candidate_sha256=spec['frozen']['candidate'])
    atomic_json(folder/'scored.json', dict(summary=result, paired_bb=values))


def evaluate(sha):
    spec, _, _ = frozen_inputs(sha)
    jobs = {f'{group}-{seed}': [str(PYTHON), str(SCRIPT), 'cell', '--sha', sha, '--group', group,
                                '--seed', str(seed)] for group in LINEUPS for seed in SEEDS}
    with (PRIVATE/'evaluation.lock').open('x'):
        run_jobs(PRIVATE, jobs, 3, 'evaluation')
    rows = {(g,s):read(PRIVATE/g/f'seed-{s}'/'scored.json') for g in LINEUPS for s in SEEDS}
    values = {k:r['paired_bb'] for k,r in rows.items()}
    proofs = {k:r['summary'] for k,r in rows.items()}
    require(all(r['design_sha256']==sha and r['candidate_sha256']==spec['frozen']['candidate']
                and r['deals']==spec['positions_per_seed_field'] for r in proofs.values()), 'Incomplete panel')
    frozen_inputs(sha)
    paired = summarize_cells(values, proofs)
    result = dict(completed_utc=utc(), complete=True, diagnostic_only=True, adoption_decision=None,
                  original_all_pressure_gate_substituted=False, design_sha256=sha,
                  candidate_sha256=spec['frozen']['candidate'], model_sha256=spec['frozen']['model'],
                  measured=paired, original_hands=sum(r['attempted_deals'] for r in proofs.values()),
                  cells={g:{str(s):proofs[g,s] for s in SEEDS} for g in LINEUPS},
                  new_training=0)
    for root in (PRIVATE, PUBLIC):
        atomic_json(root/'summary.json', result)
    return result


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('action', choices=('register', 'evaluate', 'cell'))
    p.add_argument('--sha')
    p.add_argument('--group', choices=tuple(LINEUPS))
    p.add_argument('--seed', type=int, choices=SEEDS)
    args = p.parse_args()
    if args.action == 'register':
        print(register())
    elif args.action == 'evaluate':
        print(json.dumps(evaluate(args.sha)['measured'], allow_nan=False))
    else:
        cell(args.sha, args.group, args.seed)
