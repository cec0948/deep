"""Confirm the frozen quarter-step river policy on five fresh table populations."""
import argparse
from collections import Counter
from contextlib import closing
import fcntl
import gzip
import json
import math
import os
import random
from pathlib import Path
import statistics
import tempfile

from scipy.stats import beta, binom

from audit_poker_river_call_learning import geometry, payouts
from collect_poker_river_quarter import LEARNED_STUDY, PRIOR, REPORT, STUDY, design, hero_seat, opponent_for
from controlled_poker_refit import read, utc, verify_files
from evaluate_average_baseline import semantic_seed
from fullhouse_runtime import Bridge
from fullhouse_v3_common import atomic_json, digest
from poker_river_call_diverse import DiverseRiverCallPolicy
from poker_river_value_step import BINS, RiverValueStepPolicy
from score_poker_river_call_learning import settlement
from score_poker_river_continuation import cell_summary, smoke, summarize_cells, verify_reach
from score_poker_river_value_step import LEARNED, PARENT, PRIMARY, SEEDS, STRESS, audit_scan, check_update
from score_poker_street_progress import require


MIXED = ('fullhouse-river-pressure', 'solverlike-river-tight-value')
GROUPS = (*PRIMARY, *MIXED, STRESS)


def frozen(sha):
    spec = design(sha)
    candidate = read(STUDY/'candidate.json')
    verify_files({PRIOR/'selection.json': spec['parent_selection_sha256'],
                  LEARNED_STUDY/'candidate.json': spec['learned_candidate_sha256']})
    parent = read(PRIOR/'selection.json')
    previous = read(LEARNED_STUDY/'candidate.json')
    require(parent['complete'] and parent['selected'] == 'candidate' and parent['backend'] == PARENT
            and previous['complete'] and candidate['complete'] and candidate['design_sha256'] == sha,
            'Unverified source policies')
    rule = spec['adoption']
    require(tuple(rule['primary_fields']) == PRIMARY and tuple(rule['mixed_fields']) == MIXED and rule['pressure_field'] == STRESS
            and rule['primary_lower_95_bb_per_decision_above'] == rule['primary_dealt_bb_per_100_above'] == 0
            and rule['mixed_equal_field_dealt_bb_per_100_at_least'] == rule['four_field_dealt_bb_per_100_above'] == 0
            and rule['worst_case_bb_per_eligible'] == 150 and rule['pressure_seed_count'] == 3
            and rule['pressure_max_upper_loss_bb_per_100'] == 1 and rule['pressure_family_alpha'] == .05,
            'Confirmation contract differs from the frozen gate')
    require(tuple(spec['seeds']) == SEEDS and set(spec['holdout']['ranges']) == set(GROUPS), 'Wrong panel')
    intervals = sorted(tuple(pair) for sub in spec['holdout']['ranges'].values() for pair in sub.values())
    require(len(intervals) == 15 and all(lo < hi for lo, hi in intervals)
            and all(b <= c for (_, b), (c, _) in zip(intervals, intervals[1:])), 'Overlapping card ranges')
    for source in (parent, previous, candidate):
        refs = source['policies']
        require(set(refs) == set(map(str, SEEDS)), 'Missing seed manifests')
        verify_files({r['path']: r['sha256'] for r in refs.values()})
    for source in (previous, candidate):
        verify_files({source['model']['path']: source['model_sha256']})
    require(read(candidate['model']['path'])['fractions'] == dict.fromkeys(BINS, .25), 'Not the frozen uniform quarter')
    return spec, candidate, parent['policies'], previous


def check_pressure_denominator(engine, start, last, seed, seen, incumbent, opponent):
    sample = random.Random(f'river-quarter-scan:{seed}:{start}').sample(range(start, last + 1), 32)
    for deal in sample:
        hero = hero_seat(STRESS, start, deal, seed)
        state = engine.call(dict(op='reset', seed=deal, button=0))
        reached = False
        while not state['terminal'] and not state['players'][hero]['is_folded'] and state['players'][hero]['stack']:
            actor = state['seat_to_act']
            if actor == hero and geometry(state):
                reached = True
                break
            bot = incumbent if actor == hero else opponent
            action = bot.decide(state, semantic_seed(deal, hero, state))['action']
            state = engine.call(dict(op='step', action=dict(action, seat=actor)))
        require((deal in seen) == reached, 'Pressure miss/qualifying root differs on an independently replayed hand')
    return len(sample)


def score_cell(sha, spec, group, seed, candidate, parent, previous, engine):
    sid = str(seed)
    start, stop = spec['holdout']['ranges'][group][sid]
    directory = STUDY/'holdout'/group/f'seed-{sid}'
    raw, receipt_file = directory/'positions.jsonl.gz', directory/'collection-complete.json'
    receipt = read(receipt_file)
    opponent, identity = opponent_for(group, seed)
    count, attempted, last_dealt = receipt['positions'], receipt['attempted_deals'], receipt['last_card']
    require(receipt['complete'] and receipt['seed'] == seed and receipt['group'] == group and receipt['split'] == 'holdout'
            and receipt['native_settlements'] == 2 * count and receipt['design_sha256'] == sha
            and receipt['first_card'] == start and attempted == last_dealt - start + 1 and last_dealt < stop
            and receipt['opponent_sha256'] == identity == spec['opponents'][group]
            and receipt['parent_policy_sha256'] == parent[sid]['sha256'] == spec['parent_policy_sha256'][sid],
            'Incomplete or wrong receipt')
    if group == STRESS:
        require(attempted == 100000, 'Pressure must use the full fixed dealt-hand budget')
    else:
        require(count == (192 if group in PRIMARY else 128) and receipt['last_qualifying_card'] == last_dealt,
                'A reached-target confirmation cell did not finish')
    seat_counts = Counter(hero_seat(group, start, deal, seed) for deal in range(start, last_dealt + 1))
    require(receipt['seat_counts'] == [seat_counts[s] for s in range(6)] and receipt['stopping_rule'] ==
            ('fixed_deals' if group == STRESS else 'fixed_positions'), 'Seat distribution or stopping rule differs')
    verify_files({raw: receipt['position_ledger_sha256']})
    incumbent = DiverseRiverCallPolicy(parent[sid]['path'])
    quarter = RiverValueStepPolicy(candidate['policies'][sid]['path'])
    learned = RiverValueStepPolicy(previous['policies'][sid]['path'])
    seen, buckets = set(), Counter()
    values, vs_learned, shifts, sizes, odds = [], [], [], [], []
    last = start - 1
    with gzip.open(raw, 'rt') as stream:
        for row in map(json.loads, stream):
            deal = row['deal_seed']
            require(last < deal <= last_dealt and row['hero'] == hero_seat(group, start, deal, seed) and row['seed'] == seed
                    and row['group'] == group and row['split'] == 'holdout', 'Wrong held-out deal, actor, or group')
            seen.add(deal)
            last = deal
            verify_reach(row, incumbent, opponent, engine)
            state, chips = settlement(row, engine)
            require(geometry(state), 'Ineligible river decision')
            payouts(row)
            nonce = semantic_seed(deal, row['hero'], state)
            old = incumbent.decide(state, nonce)
            require(old['distribution'] == row['parent_distribution'], 'Wrong incumbent')
            shift, fixed, bucket = check_update(state, old, quarter.decide(state, nonce), incumbent.model, quarter.fractions, nonce)
            learned_shift, _, learned_bucket = check_update(state, old, learned.decide(state, nonce), incumbent.model, learned.fractions, nonce)
            require(abs(shift - fixed) < 2e-14 and bucket == learned_bucket and abs(chips) <= 60000,
                    'Frozen step, equity gate, or 600 BB maximum payoff difference diverged')
            values.append(shift * chips / 100.)
            vs_learned.append((shift - learned_shift) * chips / 100.)
            shifts.append(shift)
            sizes.append(state['amount_owed'])
            odds.append(state['amount_owed'] / (state['pot'] + state['amount_owed']))
            buckets[bucket] += 1
    require(len(values) == count and (last if seen else None) == receipt['last_qualifying_card'], 'Missing original roots')
    proof = dict(attempted_deals=attempted, deals=count,
                 observed_contribution_bb_per_100=100 * math.fsum(values) / attempted,
                 both_terminal_settlements_verified=2 * count)
    if count >= 2:
        proof.update(cell_summary(values, shifts, sizes, odds, attempted))
    checked = (check_pressure_denominator(engine, start, last_dealt, seed, seen, incumbent, opponent) if group == STRESS
               else audit_scan(engine, start, last_dealt, seen, incumbent, opponent))
    proof.update(ledger_sha256=receipt['position_ledger_sha256'], receipt_sha256=digest(receipt_file),
                 changed_decisions=sum(abs(v) > 1e-12 for v in shifts), bucket_counts=dict(buckets),
                 original_scan_spot_checks=checked)
    return values, vs_learned, proof


def pressure_bound(proofs):
    panel = {}
    for seed in SEEDS:
        cell = proofs[STRESS, seed]
        k, n = cell['deals'], cell['attempted_deals']
        alpha = .05 / len(SEEDS)
        upper = 1. if k == n else float(beta.isf(alpha, k + 1, n - k))
        if k < n:
            require(math.isclose(binom.cdf(k, n, upper), alpha, rel_tol=1e-9), 'Clopper-Pearson inversion failed')
        panel[str(seed)] = dict(observed_eligible=k, dealt=n, risk_upper_eligible_frequency=upper,
                                observed_contribution_bb_per_100=cell['observed_contribution_bb_per_100'],
                                risk_upper_bb_per_100=upper * 150 * 100)
    return dict(by_seed=panel, risk_upper_bb_per_100=statistics.fmean(v['risk_upper_bb_per_100'] for v in panel.values()),
                observed_contribution_bb_per_100=statistics.fmean(v['observed_contribution_bb_per_100'] for v in panel.values()),
                dealt=sum(v['dealt'] for v in panel.values()), observed_eligible=sum(v['observed_eligible'] for v in panel.values()),
                max_abs_incremental_bb_per_eligible=150, familywise_one_sided_confidence=.95,
                method='Uniform exact one-sided Clopper-Pearson bounds at alpha=.05/3; equal weights on fixed seeds.')


def adoption(primary, mixed, four, pressure):
    return dict(primary_lower_positive=primary['lower'] > 0.,
                primary_dealt_positive=primary['observed_contribution_bb_per_100'] > 0.,
                mixed_dealt_nonnegative=mixed['observed_contribution_bb_per_100'] >= 0.,
                four_table_dealt_positive=four['observed_contribution_bb_per_100'] > 0.,
                pressure_risk_within_limit=pressure['risk_upper_bb_per_100'] <= 1.)


def score(sha):
    spec, candidate, parent, previous = frozen(sha)
    candidate_sha = digest(STUDY/'candidate.json')
    summary = read(STUDY/'collection-summary.json')
    receipts = [read(STUDY/'holdout'/g/f'seed-{s}'/'collection-complete.json') for g in GROUPS for s in SEEDS]
    require(summary['complete'] and summary['design_sha256'] == sha and summary['cells'] == receipts,
            'Collection is unfinished or receipts differ')
    deltas, vs_learned, proofs = {}, {}, {}
    with (STUDY/'score.lock').open('a') as lock, closing(Bridge()) as engine:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        require(not (STUDY/'selection.json').exists(), 'Decision already recorded')
        for group in GROUPS:
            for seed in SEEDS:
                k = group, seed
                deltas[k], vs_learned[k], proofs[k] = score_cell(sha, spec, group, seed, candidate, parent, previous, engine)
        frozen(sha)
        verify_files({STUDY/'candidate.json': candidate_sha})
        def summarize(groups, values):
            selected = {k: v for k, v in values.items() if k[0] in groups}
            evidence = {k: dict(proofs[k], observed_contribution_bb_per_100=100 * math.fsum(v) / proofs[k]['attempted_deals'])
                        for k, v in selected.items()}
            return summarize_cells(selected, evidence)
        primary = summarize(PRIMARY, deltas)
        mixed = summarize(MIXED, deltas)
        four = summarize((*PRIMARY, *MIXED), deltas)
        pressure = pressure_bound(proofs)
        gates = adoption(primary, mixed, four, pressure)
        accepted = all(gates.values())
        chosen = candidate['policies'] if accepted else parent
        result = dict(complete=True, evaluation_complete=True, completed_utc=utc(), design_sha256=sha,
                      candidate_sha256=candidate_sha, model_sha256=candidate['model_sha256'], scorer_sha256=digest(__file__),
                      learned_model_sha256=previous['model_sha256'], selected='candidate' if accepted else 'parent',
                      backend=LEARNED if accepted else PARENT, policy_sha256={sid: ref['sha256'] for sid, ref in chosen.items()},
                      gates=gates, paired_gain=primary, mixed_gain=mixed, four_table_gain=four, pressure=pressure,
                      quarter_minus_learned_primary=summarize(PRIMARY, vs_learned),
                      quarter_minus_learned_mixed=summarize(MIXED, vs_learned),
                      proofs={f'{g}/{s}': r for (g,s), r in proofs.items()},
                      attempted_deals=sum(r['attempted_deals'] for r in proofs.values()),
                      scored_original_deals=sum(map(len, deltas.values())), completed_cells=len(proofs), new_fitting=0,
                      whole_game_win_rate_measured=False)
        atomic_json(REPORT/'selection.json', result)
        atomic_json(STUDY/'selection.json', dict(result, policies=chosen))
    return result


def publish(sha):
    _, candidate, parent, _ = frozen(sha)
    selection = read(STUDY/'selection.json')
    gates = adoption(selection['paired_gain'], selection['mixed_gain'], selection['four_table_gain'], selection['pressure'])
    accepted = all(gates.values())
    backend, factory = (LEARNED, RiverValueStepPolicy) if accepted else (PARENT, DiverseRiverCallPolicy)
    refs = candidate['policies'] if accepted else parent
    require(selection['complete'] and selection['evaluation_complete'] and selection['design_sha256'] == sha
            and selection['gates'] == gates and selection['policies'] == refs and selection['backend'] == backend
            and selection['selected'] == ('candidate' if accepted else 'parent')
            and selection['candidate_sha256'] == digest(STUDY/'candidate.json')
            and read(REPORT/'selection.json') == {k: v for k, v in selection.items() if k != 'policies'},
            'Inconsistent selected policy')
    directory = STUDY/'play'
    if not directory.exists():
        with tempfile.TemporaryDirectory(dir=STUDY) as tmp:
            stage = Path(tmp)/'play'
            for sid, ref in refs.items():
                link = stage/f'seed-{sid}'/'policy.json'
                link.parent.mkdir(parents=True)
                link.symlink_to(os.path.relpath(ref['path'], directory/f'seed-{sid}'))
            os.rename(stage, directory)
    checks = {}
    with closing(Bridge()) as engine:
        for seed in SEEDS:
            sid = str(seed)
            entry = directory/f'seed-{sid}'/'policy.json'
            require(entry.resolve(strict=True) == Path(refs[sid]['path']).resolve(strict=True), 'Unexpected play alias')
            sample = PRIOR/'train'/'pressure'/f'seed-{sid}'/'positions.jsonl.gz'
            checks[sid] = smoke(entry, seed, backend, factory(entry), sample, engine)
    result = dict(complete=True, evaluation_complete=True, selected=selection['selected'], completed_utc=utc(),
                  backend=backend, design_sha256=sha, selection_sha256=digest(STUDY/'selection.json'),
                  policy_sha256=selection['policy_sha256'], protocol=checks,
                  normal_jsonl_decisions=sum(len(v['valid_requests']) for v in checks.values()),
                  rejected_malformed_requests=len(checks))
    for folder in (STUDY,REPORT):
        atomic_json(folder/'play-ready.json', result)
    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('design_sha')
    parser.add_argument('phase', choices=('score','publish'))
    args = parser.parse_args()
    print(json.dumps((score if args.phase == 'score' else publish)(args.design_sha), allow_nan=False))
