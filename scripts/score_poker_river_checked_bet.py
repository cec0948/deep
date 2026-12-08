"""Reprice the one changed river action on original dealt hands and publish the frozen decision."""
import argparse
from collections import Counter
from contextlib import closing
import fcntl
import gzip
import json
import math
import os
from pathlib import Path
import random
import subprocess
import sys
import tempfile

import eval7

from audit_poker_river_call_learning import public_features
from collect_poker_river_checked_bet import PRIOR, REPORT, SEEDS, STUDY, design, opponent_for
from controlled_poker_refit import read, utc, verify_files
from evaluate_average_baseline import _validate_reply, semantic_seed
from fullhouse_runtime import BRIDGE, Bridge
from fullhouse_v3_common import ROOT, atomic_json, digest
from poker_river_checked_bet import CheckedRiverBetPolicy
from poker_river_runtime import action_key
from poker_river_value_step import RiverValueStepPolicy
from score_poker_river_continuation import equal_cell_summary, summarize_cells
from score_poker_street_progress import require
from smoke_poker_street_progress import requests

PRIMARY = ('public-fullhouse', 'solverlike')
MIXED = ('fullhouse-river-pressure', 'solverlike-river-tight-value')
GROUPS = (*PRIMARY, *MIXED)
PARENT, CANDIDATE = 'river-value-step', 'river-checked-bet'
CHECK = ('check', None)
BINS = ('below_35', '35_to_60', '60_to_80', '80_plus')


def closing_check(state):
    if state['street'] != 'river' or state['terminal'] or not state['can_check'] or not state['raise_bounds']:
        return False
    hero = state['seat_to_act']
    players = state['players']
    live = [p for p in players if not p['is_folded']]
    if len(players) != 6 or len(live) != 2 or hero not in [p['seat'] for p in live]:
        return False
    villain = next(p for p in live if p['seat'] != hero)
    last_deal = max(i for i, e in enumerate(state['action_log']) if e['action'] == 'deal')
    tail = [(e['seat'], e['action']) for e in state['action_log'][last_deal+1:]]
    return (len(state['community_cards']) == 5 and state['amount_owed'] == 0
            and villain['stack'] == state['your_stack'] > 0 and all(p['bet_this_street'] == 0 for p in players)
            and sum(10000 - p['stack'] for p in players) == state['pot']
            and tail == [(villain['seat'], 'check')])


def unchanged(before, after):
    require(before['action'] == after['action'] and before['distribution'] == after['distribution'],
            'Decision outside the registered intervention changed')


def reach(engine, deal, hero, parent, opponent, candidate=None):
    state = engine.call(dict(op='reset', seed=deal, button=0))
    prefix, holes = [], {}
    while not state['terminal'] and not state['players'][hero]['is_folded'] and state['players'][hero]['stack']:
        actor = state['seat_to_act']
        holes[actor] = state['your_cards']
        if actor == hero and closing_check(state):
            return state, prefix, holes
        policy = parent if actor == hero else opponent
        nonce = semantic_seed(deal, hero, state)
        reply = policy.decide(state, nonce)
        if actor == hero and candidate is not None:
            unchanged(reply, candidate.decide(state, nonce))
        move = dict(reply['action'], seat=actor)
        prefix.append(move)
        state = engine.call(dict(op='step', action=move))
    return None


def action_probs(state, reply):
    _validate_reply(state, reply)
    probabilities = {action_key(row['action']): row['probability'] for row in reply['distribution']}
    require(len(probabilities) == len(reply['distribution']) and probabilities.get(action_key(reply['action']), 0.) > 0.,
            'Duplicate action or zero-mass sampled action')
    for kind, size in probabilities:
        if kind == 'raise':
            low, high = state['raise_bounds']
            require(isinstance(size, int) and low <= size <= high, 'Illegal target raise amount')
        else:
            require(kind == 'check' and size is None, 'Unexpected passive action')
    return probabilities


def update(row, state, parent, candidate, nonce):
    old, new = parent.decide(state, nonce), candidate.decide(state, nonce)
    before, after = action_probs(state, old), action_probs(state, new)
    _, counts = public_features(state)
    half_wins = 2 * counts[1] + counts[0]
    bucket = BINS[sum(half_wins * 100 >= threshold * 1980 for threshold in (35, 60, 80))]
    low, high = state['raise_bounds']
    size = min(high, max(low, (state['pot'] + 1) // 2))
    move, check = ('raise', size), before.get(CHECK, 0.)
    require(row['parent_distribution'] == old['distribution'] and row['check_probability'] == check
            and row['bucket'] == bucket and action_key(row['bet_action']) == move, 'Wrong state, action size or bucket')
    p = candidate.fractions[bucket]
    mass = p * check
    target = dict(before)
    target[CHECK] = check - mass
    target[move] = before.get(move, 0.) + mass
    require(all(abs(target.get(k, 0.) - after.get(k, 0.)) < 2e-14 for k in set(target) | set(after)),
            'Candidate changed probability outside the predeclared transfer')
    actual = old['action']
    if action_key(actual) == CHECK and random.Random(f'river-checked-bet:{nonce}').random() < p:
        actual = {'kind': 'raise', 'to': size}
    require(new['action'] == actual, 'Candidate changed a protected or incorrectly seeded action')
    return mass, .25 * check, bucket


def independent_utilities(contributions, eligible, rank):
    previous = 0
    net = [-c for c in contributions]
    for level in sorted(set(contributions) - {0}):
        pot = (level - previous) * sum(c >= level for c in contributions)
        covered = [s for s in eligible if contributions[s] >= level]
        require(covered, 'Pot tier without a live contributor')
        winners = [s for s in covered if rank[s] == max(rank[p] for p in covered)]
        share, odd = divmod(pot, len(winners))
        for i, s in enumerate(sorted(winners)):
            net[s] += share + int(i < odd)
        previous = level
    return net


def settle(row, root, prefix, holes, parent, opponent, engine, candidate=None):
    deal, hero, villain = row['deal_seed'], row['hero'], row['opponent']
    require(root['your_cards'] == holes[hero] and holes[villain] == row['opponent_cards']
            and len(set(holes[hero] + holes[villain] + root['community_cards'])) == 9,
            'Opponent or hand data differs from a native, actor-visible replay')
    live = {hero, villain}
    rank = {s: eval7.evaluate([eval7.Card(c) for c in holes[s] + root['community_cards']]) for s in live}
    commits = [10000 - p['stack'] for p in root['players']]
    check = engine.call(dict(op='step', action={'seat': hero, 'kind': 'check'}))
    require(check['terminal'] and check['utilities'] == independent_utilities(commits, live, rank)
            and check['utilities'] == row['check_terminal_utilities'], 'Check did not close at the settled showdown')
    state = engine.call(dict(op='reset', seed=deal, button=0))
    for action in prefix:
        state = engine.call(dict(op='step', action=action))
    require(state == root, 'Counterfactual board or action history changed')
    action = dict(row['bet_action'], seat=hero)
    continuation = []
    while not state['terminal']:
        actor = state['seat_to_act']
        require(actor == action['seat'] and actor in live, 'Unexpected branch actor')
        kind = action['kind']
        if kind == 'raise':
            commits[actor] += action['to'] - state['your_bet_this_street']
        elif kind == 'call':
            commits[actor] += min(state['amount_owed'], state['your_stack'])
        elif kind == 'fold':
            live.remove(actor)
        state = engine.call(dict(op='step', action=action))
        if not state['terminal']:
            policy = parent if state['seat_to_act'] == hero else opponent
            nonce = semantic_seed(deal, hero, state)
            answer = policy.decide(state, nonce)
            if state['seat_to_act'] == hero and candidate is not None:
                require(not closing_check(state), 'Changed intervention recurs after the opening bet')
                unchanged(answer, candidate.decide(state, nonce))
            action = dict(answer['action'], seat=state['seat_to_act'])
            continuation.append(action)
    require(continuation and continuation[0]['seat'] == villain and continuation == row['bet_continuation'],
            'Opponent response or complete continuation differs')
    require(state['utilities'] == independent_utilities(commits, live, rank)
            and state['utilities'] == row['bet_terminal_utilities'], 'Bet terminal chip accounting differs')
    before, after = check['utilities'][hero], state['utilities'][hero]
    require((before, after, after-before) == (row['check_utility_chips'], row['bet_utility_chips'],
                                               row['bet_minus_check_chips']), 'Paired utility labels do not match')
    return after - before


def frozen(sha):
    spec = design(sha)
    verify_files({PRIOR/'selection.json': spec['parent_selection_sha256'], BRIDGE: spec['native_engine_sha256']})
    parent, fit = read(PRIOR/'selection.json'), read(STUDY/'candidate.json')
    require(parent['backend'] == PARENT and parent['selected'] == 'candidate' and parent['complete']
            and fit['complete'] and fit['design_sha256'] == sha, 'Unexpected or incomplete policies')
    rule = spec['adoption']
    require(tuple(rule['primary_fields']) == PRIMARY and tuple(rule['mixed_fields']) == MIXED
            and rule['primary_lower_95_bb_per_decision_above'] == rule['primary_dealt_bb_per_100_above'] == 0
            and rule['mixed_equal_field_dealt_bb_per_100_at_least'] == rule['four_field_dealt_bb_per_100_above'] == 0,
            'Scoring rule differs from registered gate')
    require(tuple(spec['seeds']) == tuple(SEEDS) and set(spec['collection']['holdout']['ranges']) == set(GROUPS),
            'Unexpected seeds or test groups')
    verify_files({ROOT/'scripts'/n:h for n,h in fit['sources'].items()})
    bounds = sorted((lo, hi) for panel in spec['collection'].values() for group in panel['ranges'].values()
                    for lo, hi in group.values())
    require(all(lo < hi for lo, hi in bounds) and all(b <= c for (_, b), (c, _) in zip(bounds, bounds[1:])),
            'Overlapping training or verification card ranges')
    for data in (parent, fit):
        require(set(data['policies']) == set(map(str, SEEDS)), 'Missing seed manifests')
        verify_files({r['path']: data['policy_sha256'][s] for s, r in data['policies'].items()})
    verify_files({fit['model']['path']: fit['model_sha256']})
    return spec, parent['policies'], fit


def assess_cell(engine, sha, spec, group, seed, parent_ref, fit):
    sid = str(seed)
    panel = spec['collection']['holdout']
    start, stop = panel['ranges'][group][sid]
    count = panel['positions_per_cell'][group]
    require(count == (192 if group in PRIMARY else 128), 'Wrong fixed sample count')
    folder = STUDY/'holdout'/group/f'seed-{sid}'
    raw, receipt_file = folder/'positions.jsonl.gz', folder/'collection-complete.json'
    receipt = read(receipt_file)
    opponent, identity = opponent_for('holdout', group, seed)
    require(receipt['complete'] and receipt['group'] == group and receipt['seed'] == seed and receipt['split'] == 'holdout'
            and receipt['design_sha256'] == sha and receipt['positions'] == count and receipt['native_settlements'] == 2*count
            and receipt['first_card'] == start and receipt['opponent_sha256'] == identity == spec['opponents']['holdout'][group][sid]
            and receipt['parent_policy_sha256'] == parent_ref['sha256'] == spec['parent_policy_sha256'][sid], 'Invalid holdout receipt')
    verify_files({raw: receipt['position_ledger_sha256']})
    parent = RiverValueStepPolicy(parent_ref['path'])
    model = CheckedRiverBetPolicy(fit['policies'][sid]['path'])
    values, fixed = [], []
    buckets, replies, changed = Counter(), Counter(), 0
    deals = set()
    previous = start - 1
    with gzip.open(raw, 'rt') as stream:
        for row in map(json.loads, stream):
            deal, hero = row['deal_seed'], row['hero']
            require(previous < deal < stop and hero == (deal-start)%6 and row['seed'] == seed
                    and row['group'] == group and row['split'] == 'holdout', 'Repeated or misidentified original deal')
            previous = deal
            deals.add(deal)
            replay = reach(engine, deal, hero, parent, opponent, model)
            require(replay is not None, 'Root was not reached on the original dealt hand')
            state, prefix, holes = replay
            require(prefix == row['prefix'] and state == row['root_observation'], 'Different policy before change')
            shift, fixed_shift, bucket = update(row, state, parent, model, semantic_seed(deal, hero, state))
            chips = settle(row, state, prefix, holes, parent, opponent, engine, model)
            values.append(shift * chips / 100.)
            fixed.append(fixed_shift * chips / 100.)
            changed += int(shift > 0.)
            buckets[bucket] += 1
            replies[row['bet_continuation'][0]['kind']] += 1
    attempted = previous - start + 1
    require(len(values) == count and previous == receipt['last_card'] and attempted == receipt['attempted_deals'],
            'Incomplete or inconsistent reached-hand sample')
    probes = random.Random(f'checked-bet-denominator:{start}').sample(range(start, previous+1), min(32, attempted))
    for deal in probes:
        reached = reach(engine, deal, (deal-start)%6, parent, opponent) is not None
        require(reached == (deal in deals), 'Original-hand denominator replay differs from saved roots')
    proof = dict(**equal_cell_summary([values]), attempted_deals=attempted,
                 observed_contribution_bb_per_100=100*math.fsum(values)/attempted, changed_decisions=changed,
                 buckets=dict(buckets), after_bet_responses=dict(replies), native_terminal_replays=2*count,
                 denominator_spot_checks=len(probes), receipt_sha256=digest(receipt_file), ledger_sha256=digest(raw))
    return values, fixed, proof


def gates(primary, mixed, four):
    return dict(primary_lower_positive=primary['lower'] > 0.,
                primary_dealt_positive=primary['observed_contribution_bb_per_100'] > 0.,
                mixed_dealt_nonnegative=mixed['observed_contribution_bb_per_100'] >= 0.,
                four_table_dealt_positive=four['observed_contribution_bb_per_100'] > 0.)


def score(sha):
    spec, parent, fit = frozen(sha)
    initial = digest(STUDY/'candidate.json')
    collected = read(STUDY/'collection-summary.json')
    receipts = [read(STUDY/part/g/f'seed-{s}'/'collection-complete.json')
                for part, panel in spec['collection'].items() for g in panel['ranges'] for s in SEEDS]
    public = read(REPORT/'collection-summary.json')
    for published in (collected, public):
        require(published['complete'] and published['design_sha256'] == sha and published['cells'] == receipts,
                'Collection summary or receipts differ')
    values, fixed, proofs = {}, {}, {}
    with (STUDY/'score.lock').open('a') as lock, closing(Bridge()) as engine:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        require(not (STUDY/'selection.json').exists(), 'Already scored')
        for group in GROUPS:
            for seed in SEEDS:
                key = group, seed
                values[key], fixed[key], proofs[key] = assess_cell(engine, sha, spec, group, seed, parent[str(seed)], fit)
        differences = {k: [a-b for a,b in zip(v, fixed[k], strict=True)] for k,v in values.items()}
        def summary(groups, estimates):
            selected = {k: v for k, v in estimates.items() if k[0] in groups}
            stats = {k: dict(observed_contribution_bb_per_100=100*math.fsum(v)/proofs[k]['attempted_deals'])
                     for k,v in selected.items()}
            return summarize_cells(selected, stats)
        primary, mixed, four = [summary(fields, values) for fields in (PRIMARY, MIXED, GROUPS)]
        decision = gates(primary, mixed, four)
        accepted = all(decision.values())
        refs = fit['policies'] if accepted else parent
        frozen(sha)
        verify_files({STUDY/'candidate.json': initial})
        result = dict(complete=True, evaluation_complete=True, completed_utc=utc(), design_sha256=sha,
                      candidate_sha256=initial, scorer_sha256=digest(__file__), model_sha256=fit['model_sha256'],
                      selected='candidate' if accepted else 'parent', backend=CANDIDATE if accepted else PARENT,
                      policy_sha256={s:r['sha256'] for s,r in refs.items()}, gates=decision, paired_gain=primary,
                      mixed_gain=mixed, four_table_gain=four, diagnostic_learned_minus_fixed_primary=summary(PRIMARY, differences),
                      diagnostic_learned_minus_fixed_mixed=summary(MIXED, differences), completed_cells=len(proofs),
                      scored_original_deals=sum(map(len, values.values())), attempted_deals=sum(p['attempted_deals'] for p in proofs.values()),
                      changed_decisions=sum(p['changed_decisions'] for p in proofs.values()), whole_game_win_rate_measured=False,
                      proofs={f'{g}/{s}': p for (g,s),p in proofs.items()})
        atomic_json(REPORT/'selection.json', result)
        atomic_json(STUDY/'selection.json', dict(result, policies=refs))
    return result


def smoke_play(path, seed, backend, policy, learner, engine):
    cases = requests(seed)
    # Take real full-history, actor-visible inputs. Exercise a nonzero shift
    # when the fitted policy supplies one, even if the selected route is the parent.
    first = changed = None
    raw = STUDY/'holdout'/PRIMARY[0]/f'seed-{seed}'/'positions.jsonl.gz'
    with gzip.open(raw, 'rt') as stream:
        for row in map(json.loads, stream):
            state = row['root_observation']
            req = dict(hero=row['hero'], button=state['dealer'], hole=state['your_cards'],
                       board=state['community_cards'], actions=row['prefix'],
                       seed=semantic_seed(row['deal_seed'], row['hero'], state))
            if first is None:
                first = req
            if row['check_probability'] * learner.fractions[row['bucket']] > 0.:
                changed = req
                break
    require(first is not None, 'No real closing check for CLI validation')
    cases['checked_to_river'] = changed or first
    lines = ['{}', *[json.dumps(v) for v in cases.values()]]
    process = subprocess.run([sys.executable, str(ROOT/'scripts/run_poker.py'), '--backend', backend, '--policy', str(path)],
                             capture_output=True, input='\n'.join(lines)+'\n', text=True, timeout=60, check=True)
    answers = [json.loads(line) for line in process.stdout.splitlines()]
    require(len(answers) == len(lines) and answers[0]['ok'] is False, 'Invalid input was accepted')
    for (name, req), answer in zip(cases.items(), answers[1:], strict=True):
        state = engine.call(dict(req, op='replay'))
        expected = policy.decide(state, req['seed'])
        _validate_reply(state, answer)
        require(answer['backend'] == backend and answer['policy_manifest_sha256'] == digest(path)
                and expected['action'] == answer['action'] and expected['distribution'] == answer['distribution'],
                'Normal poker entrypoint differed from selected policy')
        if name == 'checked_to_river':
            require(closing_check(state), 'CLI fixture missed the candidate decision')
    return dict(valid_requests=list(cases), malformed_request_rejected=True, policy_sha256=digest(path),
                closing_fixture_has_candidate_change=changed is not None)


def publish(sha):
    _, parent, fit = frozen(sha)
    selection = read(STUDY/'selection.json')
    decision = gates(selection['paired_gain'], selection['mixed_gain'], selection['four_table_gain'])
    accepted = all(decision.values())
    backend, factory = (CANDIDATE, CheckedRiverBetPolicy) if accepted else (PARENT, RiverValueStepPolicy)
    refs = fit['policies'] if accepted else parent
    require(selection['complete'] and selection['evaluation_complete'] and selection['design_sha256'] == sha
            and selection['gates'] == decision and selection['backend'] == backend and selection['policies'] == refs
            and selection['selected'] == ('candidate' if accepted else 'parent')
            and selection['candidate_sha256'] == digest(STUDY/'candidate.json')
            and read(REPORT/'selection.json') == {k: v for k,v in selection.items() if k != 'policies'},
            'Selection differs from original gate or public readback')
    directory = STUDY/'play'
    if not directory.exists():
        with tempfile.TemporaryDirectory(dir=STUDY) as tmp:
            stage = Path(tmp)/'play'
            for sid, ref in refs.items():
                link = stage/f'seed-{sid}'/'policy.json'
                link.parent.mkdir(parents=True)
                link.symlink_to(os.path.relpath(ref['path'], directory/f'seed-{sid}'))
            os.rename(stage, directory)
    tests = {}
    with closing(Bridge()) as engine:
        for seed in SEEDS:
            sid = str(seed)
            entry = directory/f'seed-{sid}'/'policy.json'
            require(entry.resolve(strict=True) == Path(refs[sid]['path']).resolve(strict=True), 'Wrong play alias')
            learner = CheckedRiverBetPolicy(fit['policies'][sid]['path'])
            tests[sid] = smoke_play(entry, seed, backend, factory(entry), learner, engine)
    result = dict(complete=True, completed_utc=utc(), evaluation_complete=True, selected=selection['selected'],
                  backend=backend, design_sha256=sha, selection_sha256=digest(STUDY/'selection.json'),
                  policy_sha256=selection['policy_sha256'], protocol=tests,
                  normal_jsonl_decisions=sum(len(v['valid_requests']) for v in tests.values()),
                  rejected_malformed_requests=len(tests))
    for directory in (STUDY, REPORT):
        atomic_json(directory/'play-ready.json', result)
    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('design_sha')
    parser.add_argument('phase', choices=('score', 'publish'))
    args = parser.parse_args()
    print(json.dumps((score if args.phase == 'score' else publish)(args.design_sha), allow_nan=False))
