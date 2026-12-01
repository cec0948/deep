"""Replay the deployed and frozen river policies on the same fresh original hands."""
import argparse
from collections import Counter
from contextlib import closing
import fcntl
import gzip
import json
import os
from pathlib import Path
import random
import tempfile

import numpy as np
from scipy.special import expit

from audit_poker_river_call_learning import geometry, payouts, public_features
from collect_poker_river_call_continuation import field
from collect_poker_river_value_step import PRIOR, REPORT, STUDY, design
from controlled_poker_refit import read, utc, verify_files
from evaluate_average_baseline import semantic_seed
from fullhouse_runtime import Bridge
from fullhouse_v3_common import ROOT, atomic_json, digest
from poker_river_call_diverse import DiverseRiverCallPolicy
from poker_river_value_step import RiverValueStepPolicy
from score_poker_river_call_learning import CALL, FOLD, distribution, settlement
from score_poker_river_continuation import adoption, cell_summary, equal_cell_summary, smoke, summarize_cells, verify_reach
from score_poker_street_progress import SEEDS, require


PRIMARY = ('public-fullhouse', 'solverlike')
STRESS = 'pressure'
PARENT, LEARNED = 'river-call-continuation', 'river-value-step'


def expected_bin(state, model):
    x, outcomes = public_features(state)
    if not outcomes[-1]:
        # Check the guaranteed payoff with each possible pot layer rounded down.
        hero = state['seat_to_act']
        owed = state['amount_owed']
        commits = [10000 - p['stack'] + (owed if p['seat'] == hero else 0) for p in state['players']]
        win = sum(commits)
        if outcomes[0]:
            prev, win = 0, 0
            for tier in sorted(set(commits) - {0}):
                win += (tier - prev) * sum(c >= tier for c in commits) // 2
                prev = tier
        if win > owed:
            return 'protected'
    z = (x - np.asarray(model['center'])) / np.asarray(model['scale'])
    share = expit(x[0] + model['intercept'] + z @ model['coefficients'])
    odds = state['amount_owed'] / (state['pot'] + state['amount_owed'])
    for direction, sign in (('call', 1), ('fold', -1)):
        for name, edge in (('strong', .15), ('moderate', .05)):
            if sign * share >= sign * (odds + sign * edge):
                return f'{direction}_{name}'
    return 'below_edge'


def check_update(state, old, new, parent_model, fractions, nonce):
    before, after = distribution(state, old), distribution(state, new)
    bucket = expected_bin(state, parent_model)
    if bucket in ('protected', 'below_edge'):
        require(old == new, 'Changed a protected or low-margin decision')
        return 0., 0., bucket
    prefer = CALL if bucket.startswith('call_') else FOLD
    opposite = FOLD if prefer == CALL else CALL
    mass = before.get(opposite, 0.)
    fraction = fractions[bucket]
    require(0. <= fraction <= .35, 'Fraction exceeds the prespecified bound')
    expected = dict(before)
    expected[prefer] = before.get(prefer, 0.) + mass * fraction
    expected[opposite] = mass * (1 - fraction)
    require(all(abs(expected.get(k, 0.) - after.get(k, 0.)) < 2.e-14 for k in set(expected) | set(after)),
            'Served distribution differs from reconstructed learned step')
    wanted_action = old['action']
    if wanted_action['kind'] == opposite[0] and random.Random(f'river-value-step:{nonce}').random() < fraction:
        wanted_action = {'kind': prefer[0]}
    require(wanted_action == new['action'], 'Sampled action differs from the coupled public-only update')
    signed_mass = mass if prefer == CALL else -mass
    return after.get(CALL, 0.) - before.get(CALL, 0.), .25 * signed_mass, bucket


def audit_scan(engine, start, last, recorded, incumbent, opponent):
    """Spot-check the original-deal denominator, including nonqualifying hands."""
    sample = random.Random(f'value-step-denominator:{start}').sample(range(start, last + 1), 32)
    for deal in sample:
        hero = (deal - start) % 6
        state = engine.call(dict(op='reset', seed=deal, button=0))
        while not state['terminal'] and not state['players'][hero]['is_folded'] and state['players'][hero]['stack']:
            actor = state['seat_to_act']
            if actor == hero and geometry(state):
                break
            policy = incumbent if actor == hero else opponent
            action = policy.decide(state, semantic_seed(deal, hero, state))['action']
            state = engine.call(dict(op='step', action=dict(action, seat=actor)))
        reached = not state['terminal'] and state['seat_to_act'] == hero and geometry(state)
        require(reached == (deal in recorded), 'Sampled original hand missing or extra in the ledger')
    return len(sample)


def assess_cell(engine, spec, sha, group, seed, parent_ref, candidate_ref, fractions):
    sid = str(seed)
    panel = spec['collection']['holdout']
    start, limit = panel['ranges'][group][sid]
    cell = STUDY/'holdout'/group/f'seed-{sid}'
    raw, receipt_path = cell/'positions.jsonl.gz', cell/'collection-complete.json'
    receipt = read(receipt_path)
    opponent, opponent_sha = field(group, seed)
    count = panel['positions_per_cell']
    require(receipt['complete'] and receipt['seed'] == seed and receipt['group'] == group
            and receipt['split'] == 'holdout' and receipt['design_sha256'] == sha
            and receipt['positions'] == count and receipt['native_settlements'] == 2 * count
            and receipt['first_card'] == start and receipt['opponent_sha256'] == opponent_sha == spec['opponents'][group]
            and receipt['parent_policy_sha256'] == parent_ref['sha256'] == spec['parent_policy_sha256'][sid],
            'Holdout receipt differs from the registered plan')
    verify_files({raw: receipt['position_ledger_sha256']})
    incumbent = DiverseRiverCallPolicy(parent_ref['path'])
    learner = RiverValueStepPolicy(candidate_ref['path'])
    last = start - 1
    deltas, fixed, shifts, sizes, odds = [], [], [], [], []
    recorded, buckets = set(), Counter()
    with gzip.open(raw, 'rt') as stream:
        for row in map(json.loads, stream):
            deal = row['deal_seed']
            require(last < deal < limit and row['hero'] == (deal - start) % 6 and row['seed'] == seed
                    and row['group'] == group and row['split'] == 'holdout', 'Wrong card, seed, or field')
            last = deal
            recorded.add(deal)
            verify_reach(row, incumbent, opponent, engine)
            state, chips = settlement(row, engine)
            require(geometry(state), 'Invalid eligible decision')
            payouts(row)
            nonce = semantic_seed(deal, row['hero'], state)
            old, new = incumbent.decide(state, nonce), learner.decide(state, nonce)
            require(row['parent_distribution'] == old['distribution'], 'Ledger policy differs from selected parent')
            shift, fixed_shift, bucket = check_update(state, old, new, incumbent.model, fractions, nonce)
            deltas.append(shift * chips / 100.)
            fixed.append(fixed_shift * chips / 100.)
            shifts.append(shift)
            sizes.append(state['amount_owed'])
            odds.append(state['amount_owed'] / (state['pot'] + state['amount_owed']))
            buckets[bucket] += 1
    attempted = last - start + 1
    require(len(deltas) == count and last == receipt['last_card'] and attempted == receipt['attempted_deals'],
            'Missing original decisions or wrong scan denominator')
    proof = cell_summary(deltas, shifts, sizes, odds, attempted)
    proof.update(changed_decisions=sum(abs(s) > 1.e-12 for s in shifts), bucket_counts=dict(buckets),
                 original_scan_spot_checks=audit_scan(engine, start, last, recorded, incumbent, opponent),
                 ledger_sha256=digest(raw), receipt_sha256=digest(receipt_path))
    return deltas, fixed, proof


def adoption_gates(primary, stress):
    gates = dict(primary_lower_positive=primary['lower'] > 0.,
                 primary_dealt_positive=primary['observed_contribution_bb_per_100'] > 0.,
                 pressure_mean_nonnegative=stress['mean'] >= 0.)
    require((gates['primary_lower_positive'] and gates['primary_dealt_positive'])
            == adoption(primary, primary['observed_contribution_bb_per_100']), 'Primary rule differs from parent study')
    return gates


def inputs(sha):
    spec = design(sha)
    rule = spec['adoption']
    require(tuple(rule['primary_fields']) == PRIMARY and rule['stress_field'] == STRESS
            and rule['primary_lower_95_bb_per_eligible_above'] == rule['primary_bb_per_100_dealt_above'] == 0
            and rule['stress_mean_bb_per_eligible_at_least'] == 0, 'Unexpected adoption rule')
    panel = spec['collection']['holdout']
    require(set(panel['ranges']) == {*PRIMARY, STRESS} and panel['positions_per_cell'] == 256
            and tuple(spec['seeds']) == SEEDS, 'Unexpected holdout design')
    bounds = sorted(tuple(v) for group in panel['ranges'].values() for v in group.values())
    require(len(bounds) == 9 and all(a < b for a, b in bounds)
            and all(b <= c for (_, b), (c, _) in zip(bounds, bounds[1:])), 'Overlapping holdout strata')
    candidate = read(STUDY/'candidate.json')
    verify_files({PRIOR/'selection.json': spec['parent_selection_sha256']})
    parent = read(PRIOR/'selection.json')
    require(parent['complete'] and parent['selected'] == 'candidate' and parent['backend'] == PARENT
            and candidate['complete'] and candidate['design_sha256'] == sha, 'Unverified parent or incomplete fit')
    for refs in (candidate['policies'], parent['policies']):
        require(set(refs) == set(map(str, SEEDS)), 'Missing seed policy')
        verify_files({ref['path']: ref['sha256'] for ref in refs.values()})
    verify_files({candidate['model']['path']: candidate['model_sha256'],
                  **{ROOT/'scripts'/name: checksum for name, checksum in candidate['sources'].items()}})
    return spec, candidate, parent['policies']


def primary_only(sha):
    """Publish a completed primary-panel measurement while the stress gate is pending."""
    spec, candidate, parent = inputs(sha)
    frozen = digest(STUDY/'candidate.json')
    fractions = read(candidate['model']['path'])['fractions']
    cells, fixed, proofs = {}, {}, {}
    with (STUDY/'primary-score.lock').open('a') as lock, closing(Bridge()) as engine:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        require(not (STUDY/'primary-evaluation.json').exists(), 'Primary measurement already recorded')
        for group in PRIMARY:
            for seed in SEEDS:
                k = group, seed
                cells[k], fixed[k], proofs[k] = assess_cell(
                    engine, spec, sha, group, seed, parent[str(seed)], candidate['policies'][str(seed)], fractions)
        inputs(sha)
        verify_files({STUDY/'candidate.json': frozen})
        result = dict(primary_panel_complete=True, completed_utc=utc(), design_sha256=sha, candidate_sha256=frozen,
                      model_sha256=candidate['model_sha256'], scorer_sha256=digest(__file__),
                      primary_fields=list(PRIMARY), stress_field=STRESS, full_panel_evaluated=False,
                      adoption_decision_made=False, paired_gain=summarize_cells(cells, proofs),
                      diagnostic_primary_learned_minus_uniform_quarter=equal_cell_summary([
                          [d - f for d, f in zip(cells[k], fixed[k], strict=True)] for k in cells]),
                      unique_holdout_deals=sum(map(len, cells.values())),
                      attempted_deals=sum(p['attempted_deals'] for p in proofs.values()),
                      changed_decisions=sum(p['changed_decisions'] for p in proofs.values()),
                      proofs={f'{g}/{s}': p for (g, s), p in proofs.items()},
                      units='Incremental BB per first eligible river call/fold decision, equal fixed field and seed weights.',
                      dealt_units='Estimated contribution of the changed decisions per 100 originally dealt hands.',
                      whole_game_win_rate_measured=False)
        for folder in (STUDY, REPORT):
            atomic_json(folder/'primary-evaluation.json', result)
    return result


def score(sha):
    spec, candidate, parent = inputs(sha)
    frozen = digest(STUDY/'candidate.json')
    fractions = read(candidate['model']['path'])['fractions']
    summary = read(STUDY/'collection-summary.json')
    receipts = [read(STUDY/'holdout'/g/f'seed-{s}'/'collection-complete.json') for g in (*PRIMARY, STRESS) for s in SEEDS]
    require(summary['complete'] and summary['design_sha256'] == sha and summary['cells'] == receipts,
            'Collection summary differs from the individual stratum receipts')
    cells, fixed, proofs = {}, {}, {}
    with (STUDY/'score.lock').open('a') as lock, closing(Bridge()) as engine:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        require(not (STUDY/'selection.json').exists(), 'Selection already recorded')
        for group in (*PRIMARY, STRESS):
            for seed in SEEDS:
                key = group, seed
                cells[key], fixed[key], proofs[key] = assess_cell(
                    engine, spec, sha, group, seed, parent[str(seed)], candidate['policies'][str(seed)], fractions)
        inputs(sha)
        verify_files({STUDY/'candidate.json': frozen})
        primary = summarize_cells({k: v for k, v in cells.items() if k[0] in PRIMARY}, proofs)
        stress = summarize_cells({k: v for k, v in cells.items() if k[0] == STRESS}, proofs)
        gates = adoption_gates(primary, stress)
        accepted = all(gates.values())
        selected = candidate['policies'] if accepted else parent
        effect = equal_cell_summary([[d - f for d, f in zip(cells[k], fixed[k], strict=True)]
                                     for k in cells if k[0] in PRIMARY])
        result = dict(complete=True, completed_utc=utc(), design_sha256=sha, candidate_sha256=frozen,
                      model_sha256=candidate['model_sha256'], scorer_sha256=digest(__file__),
                      selected='candidate' if accepted else 'parent', backend=LEARNED if accepted else PARENT,
                      policy_sha256={sid: ref['sha256'] for sid, ref in selected.items()}, gates=gates,
                      paired_gain=primary, stress_gain=stress, all_table_gain=summarize_cells(cells, proofs),
                      diagnostic_primary_learned_minus_uniform_quarter=effect,
                      proofs={f'{g}/{s}': p for (g, s), p in proofs.items()}, unique_holdout_deals=sum(map(len, cells.values())),
                      attempted_deals=sum(p['attempted_deals'] for p in proofs.values()),
                      changed_decisions=sum(p['changed_decisions'] for p in proofs.values()),
                      units='Incremental BB per first eligible river call/fold decision, equal fixed field and seed weights.',
                      dealt_units='Estimated contribution of the changed decisions per 100 originally dealt hands.',
                      whole_game_win_rate_measured=False)
        atomic_json(REPORT/'selection.json', result)
        atomic_json(STUDY/'selection.json', dict(result, policies=selected))
    return result


def publish(sha):
    _, candidate, parent = inputs(sha)
    selection = read(STUDY/'selection.json')
    gates = adoption_gates(selection['paired_gain'], selection['stress_gain'])
    accepted = all(gates.values())
    backend, policy = (LEARNED, RiverValueStepPolicy) if accepted else (PARENT, DiverseRiverCallPolicy)
    refs = candidate['policies'] if accepted else parent
    require(selection['complete'] and selection['design_sha256'] == sha and selection['gates'] == gates
            and selection['backend'] == backend and selection['policies'] == refs
            and selection['candidate_sha256'] == digest(STUDY/'candidate.json'), 'Stale play selection')
    require(read(REPORT/'selection.json') == {k: v for k, v in selection.items() if k != 'policies'},
            'Public and private decisions differ')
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
        for sid, ref in refs.items():
            path = directory/f'seed-{sid}'/'policy.json'
            require(path.resolve(strict=True) == Path(ref['path']).resolve(strict=True), 'Wrong selected alias')
            training_fixture = PRIOR/'train'/'pressure'/f'seed-{sid}'/'positions.jsonl.gz'
            checks[sid] = smoke(path, int(sid), backend, policy(path), training_fixture, engine)
    result = dict(complete=True, completed_utc=utc(), design_sha256=sha, selected=selection['selected'], backend=backend,
                  selection_sha256=digest(STUDY/'selection.json'), policy_sha256=selection['policy_sha256'], protocol=checks,
                  normal_jsonl_decisions=sum(len(p['valid_requests']) for p in checks.values()),
                  rejected_malformed_requests=len(checks))
    for folder in (STUDY, REPORT):
        atomic_json(folder/'play-ready.json', result)
    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('design_sha')
    parser.add_argument('phase', choices=('primary', 'score', 'publish'))
    args = parser.parse_args()
    operation = {'primary': primary_only, 'score': score, 'publish': publish}[args.phase]
    print(json.dumps(operation(args.design_sha), allow_nan=False))
