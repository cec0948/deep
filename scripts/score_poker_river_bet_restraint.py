"""Score the frozen check-back model on fresh original hands and publish the selected play route."""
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

from audit_poker_river_call_learning import public_features
from collect_poker_river_bet_restraint import PRIOR, REPORT, SOURCE, STUDY, design, opponent_for
from controlled_poker_refit import read, utc, verify_files
from evaluate_average_baseline import _validate_reply, semantic_seed
from fullhouse_runtime import BRIDGE, Bridge
from fullhouse_v3_common import ROOT, atomic_json, digest
from poker_river_bet_restraint import BACKEND, RiverBetRestraintPolicy
from poker_river_runtime import action_key
from poker_river_value_step import RiverValueStepPolicy
from score_poker_river_checked_bet import (
    BINS, CHECK, GROUPS, MIXED, PARENT, PRIMARY, action_probs, closing_check, gates, reach, settle,
)
from score_poker_river_continuation import equal_cell_summary, summarize_cells
from score_poker_street_progress import SEEDS, require
from smoke_poker_street_progress import requests


def frozen(sha):
    spec = design(sha)
    verify_files({PRIOR/'selection.json': spec['parent_selection_sha256'], BRIDGE: spec['native_engine_sha256'],
                  SOURCE/'design.json': spec['source_design_sha256']})
    parent, fit = read(PRIOR/'selection.json'), read(STUDY/'candidate.json')
    require(parent['backend'] == PARENT and parent['selected'] == 'candidate' and parent['evaluation_complete']
            and fit['complete'] and fit['design_sha256'] == sha and fit['training_sources'] == spec['training_sources']
            and fit['parent_model_sha256'] == parent['model_sha256']
            and fit['source_design_sha256'] == spec['source_design_sha256'], 'Unexpected training inputs or parent')
    require(read(REPORT/'candidate.json') == {k:v for k,v in fit.items() if k not in ('model','policies')},
            'Private and public frozen model manifests differ')
    rule = spec['adoption']
    require(tuple(rule['primary_fields']) == PRIMARY and tuple(rule['mixed_fields']) == MIXED
            and rule['primary_lower_95_bb_per_decision_above'] == rule['primary_dealt_bb_per_100_above'] == 0
            and rule['mixed_equal_field_dealt_bb_per_100_at_least'] == rule['four_field_dealt_bb_per_100_above'] == 0,
            'Gate thresholds or opponent grouping differ')
    verify_files({ROOT/'scripts'/n: h for n,h in fit['sources'].items()})
    new = spec['collection']['holdout']
    require(tuple(spec['seeds']) == tuple(SEEDS) and set(new['ranges']) == set(GROUPS), 'Incorrect seed/field coverage')
    # No held-out deal range in this run may touch any previous training or held-out range.
    panels = [new, *read(SOURCE/'design.json')['collection'].values()]
    bounds = sorted((lo,hi) for panel in panels for group in panel['ranges'].values() for lo,hi in group.values())
    require(all(lo < hi for lo,hi in bounds) and all(b <= c for (_,b),(c,_) in zip(bounds,bounds[1:])),
            'Overlapping card blocks')
    for policy in (parent, fit):
        require(set(policy['policies']) == set(map(str,SEEDS)), 'Missing policies for some seeds')
        for sid,ref in policy['policies'].items():
            require(ref['sha256'] == policy['policy_sha256'][sid], 'Inconsistent policy hash')
            verify_files({ref['path']:ref['sha256']})
    verify_files({fit['model']['path']:fit['model_sha256']})
    return spec, parent['policies'], fit


def check_transfer(row, state, parent, candidate, nonce):
    old, new = parent.decide(state, nonce), candidate.decide(state, nonce)
    before, after = action_probs(state, old), action_probs(state, new)
    _, counts = public_features(state)
    half_wins = 2 * counts[1] + counts[0]
    bucket = BINS[sum(half_wins * 100 >= threshold * 1980 for threshold in (35,60,80))]
    lo, hi = state['raise_bounds']
    bet = ('raise', min(hi,max(lo,(state['pot'] + 1)//2)))
    require(row['parent_distribution'] == old['distribution'] and row['bucket'] == bucket
            and action_key(row['bet_action']) == bet and row['check_probability'] == before.get(CHECK,0.),
            'Wrong source distribution, public equity bin or legal bet')
    fraction = candidate.fractions[bucket]
    require(0 <= fraction <= .5 and (fraction == 0 or bucket in BINS[:2]), 'Ineligible transfer')
    source_mass = before.get(bet,0.)
    shifted = fraction * source_mass
    expected = dict(before)
    expected[bet] = source_mass - shifted
    expected[CHECK] = before.get(CHECK,0.) + shifted
    require(all(abs(expected.get(k,0.) - after.get(k,0.)) < 2e-14 for k in set(expected)|set(after)),
            'Transfer changed other bet sizes or check probability')
    picked = action_key(old['action'])
    if picked == bet and random.Random(f'river-bet-restraint:{nonce}').random() < fraction:
        picked = CHECK
    require(picked == action_key(new['action']), 'Candidate changed a protected sampled action or used another seed')
    return shifted, .25 * source_mass if bucket in BINS[:2] else 0., bucket


def assess_cell(engine, sha, spec, group, seed, parent_ref, candidate_ref):
    panel = spec['collection']['holdout']
    sid = str(seed)
    start, stop = panel['ranges'][group][sid]
    count = panel['positions_per_cell'][group]
    require(count == (256 if group in PRIMARY else 160), 'Incorrect fixed sample size')
    directory = STUDY/'holdout'/group/f'seed-{seed}'
    raw, receipt_path = directory/'positions.jsonl.gz', directory/'collection-complete.json'
    receipt = read(receipt_path)
    opponent, identity = opponent_for('holdout', group, seed)
    require(receipt['complete'] and receipt['design_sha256'] == sha and receipt['split'] == 'holdout'
            and receipt['seed'] == seed and receipt['group'] == group and receipt['positions'] == count
            and receipt['native_settlements'] == 2*count and receipt['first_card'] == start
            and receipt['opponent_sha256'] == identity == spec['opponents']['holdout'][group][sid]
            and receipt['parent_policy_sha256'] == parent_ref['sha256'] == spec['parent_policy_sha256'][sid],
            'Inconsistent holdout provenance')
    verify_files({raw: receipt['position_ledger_sha256']})
    parent, candidate = RiverValueStepPolicy(parent_ref['path']), RiverBetRestraintPolicy(candidate_ref['path'])
    values, fixed = [], []
    seen = set()
    changed, buckets, responses = 0, Counter(), Counter()
    previous = start-1
    with gzip.open(raw,'rt') as stream:
        for row in map(json.loads,stream):
            deal, hero = row['deal_seed'], row['hero']
            require(previous < deal < stop and hero == (deal-start)%6 and row['seed'] == seed
                    and row['group'] == group and row['split'] == 'holdout', 'Wrong or duplicated original deal')
            previous = deal
            seen.add(deal)
            replay = reach(engine, deal, hero, parent, opponent, candidate)
            require(replay is not None, 'Original closing check cannot be reached')
            state, prefix, holes = replay
            require(state == row['root_observation'] and prefix == row['prefix'], 'Parent prefix differs')
            shifted, diagnostic, bucket = check_transfer(row,state,parent,candidate,semantic_seed(deal,hero,state))
            # settle() independently verifies both native chip arrays and returns BET minus CHECK.
            check_minus_bet = -settle(row,state,prefix,holes,parent,opponent,engine,candidate)
            values.append(shifted * check_minus_bet / 100.)
            fixed.append(diagnostic * check_minus_bet / 100.)
            changed += int(shifted > 0.)
            buckets[bucket] += 1
            responses[row['bet_continuation'][0]['kind']] += 1
    attempted = previous-start+1
    require(len(values) == count and previous == receipt['last_card'] and attempted == receipt['attempted_deals'],
            'Incomplete held-out sample')
    probes = random.Random(f'bet-restraint-denominator:{start}').sample(range(start,previous+1),min(32,attempted))
    for deal in probes:
        reached = reach(engine,deal,(deal-start)%6,parent,opponent) is not None
        require(reached == (deal in seen), 'Held-out denominator spot check differs')
    proof = dict(**equal_cell_summary([values]), attempted_deals=attempted,
                 observed_contribution_bb_per_100=100*math.fsum(values)/attempted, changed_decisions=changed,
                 zero_shift_decisions=count-changed, buckets=dict(buckets), after_bet_responses=dict(responses),
                 native_terminal_replays=2*count, denominator_spot_checks=len(probes),
                 receipt_sha256=digest(receipt_path), ledger_sha256=digest(raw))
    return values, fixed, proof


def score(sha):
    spec, parent, fit = frozen(sha)
    initial_sha = digest(STUDY/'candidate.json')
    receipts = [read(STUDY/'holdout'/g/f'seed-{s}'/'collection-complete.json') for g in GROUPS for s in SEEDS]
    indexed = {(r['group'],r['seed']):r for r in receipts}
    for path in (STUDY,REPORT):
        combined = read(path/'collection-summary.json')
        require(combined['complete'] and combined['design_sha256'] == sha and len(combined['cells']) == len(indexed)
                and {(r['group'],r['seed']):r for r in combined['cells']} == indexed,
                'Public or private collection summary differs from completed cells')
    values, fixed, proofs = {}, {}, {}
    with (STUDY/'score.lock').open('a') as lock, closing(Bridge()) as engine:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        require(not (STUDY/'selection.json').exists(), 'This holdout already has a decision')
        for group, seed in indexed:
            key = group, seed
            values[key], fixed[key], proofs[key] = assess_cell(engine,sha,spec,group,seed,
                                                               parent[str(seed)],fit['policies'][str(seed)])

        def summary(groups, samples):
            parts = {k:v for k,v in samples.items() if k[0] in groups}
            stats = {k:dict(observed_contribution_bb_per_100=100*math.fsum(v)/proofs[k]['attempted_deals'])
                     for k,v in parts.items()}
            return summarize_cells(parts, stats)

        primary, mixed, four = [summary(fields, values) for fields in (PRIMARY,MIXED,GROUPS)]
        tests = gates(primary,mixed,four)
        accepted = all(tests.values())
        refs = fit['policies'] if accepted else parent
        difference = {k:[a-b for a,b in zip(v,fixed[k],strict=True)] for k,v in values.items()}
        frozen(sha)
        verify_files({STUDY/'candidate.json':initial_sha})
        result = dict(complete=True, evaluation_complete=True, completed_utc=utc(), design_sha256=sha,
                      candidate_sha256=initial_sha, scorer_sha256=digest(__file__), model_sha256=fit['model_sha256'],
                      selected='candidate' if accepted else 'parent', backend=BACKEND if accepted else PARENT,
                      policy_sha256={s:r['sha256'] for s,r in refs.items()}, gates=tests, paired_gain=primary,
                      mixed_gain=mixed, four_table_gain=four, diagnostic_fixed_primary=summary(PRIMARY,fixed),
                      diagnostic_fixed_mixed=summary(MIXED,fixed),
                      diagnostic_learned_minus_fixed_primary=summary(PRIMARY,difference),
                      diagnostic_learned_minus_fixed_mixed=summary(MIXED,difference),
                      scored_original_deals=sum(map(len,values.values())), completed_cells=len(proofs),
                      attempted_deals=sum(p['attempted_deals'] for p in proofs.values()),
                      changed_decisions=sum(p['changed_decisions'] for p in proofs.values()),
                      whole_game_win_rate_measured=False, proofs={f'{g}/{s}':p for (g,s),p in proofs.items()})
        atomic_json(REPORT/'selection.json',result)
        atomic_json(STUDY/'selection.json',dict(result,policies=refs))
    return result


def protocol(engine, path, seed, backend, policy, candidate):
    cases = requests(seed)
    raw = STUDY/'holdout'/PRIMARY[0]/f'seed-{seed}'/'positions.jsonl.gz'
    first = changed = None
    with gzip.open(raw,'rt') as stream:
        for row in map(json.loads,stream):
            state = row['root_observation']
            req = dict(hero=row['hero'],button=state['dealer'],hole=state['your_cards'],board=state['community_cards'],
                       actions=row['prefix'],seed=semantic_seed(row['deal_seed'],row['hero'],state))
            if first is None:
                first = req
            if candidate.fractions[row['bucket']] and any(r['action'] == row['bet_action'] and r['probability'] > 0.
                                                          for r in row['parent_distribution']):
                changed = req
                break
    require(first is not None, 'Missing closing-check CLI fixture')
    cases['checked_to_river'] = changed or first
    messages = ['{}', *[json.dumps(v) for v in cases.values()]]
    run = subprocess.run([sys.executable,str(ROOT/'scripts/run_poker.py'),'--backend',backend,'--policy',str(path)],
                         input='\n'.join(messages)+'\n',capture_output=True,text=True,timeout=90,check=True)
    replies = [json.loads(line) for line in run.stdout.splitlines()]
    require(len(replies)==len(messages) and replies[0]['ok'] is False, 'Invalid JSONL request was accepted')
    for (name,req),reply in zip(cases.items(),replies[1:],strict=True):
        state = engine.call(dict(req,op='replay'))
        expected = policy.decide(state,req['seed'])
        _validate_reply(state,reply)
        require(reply['backend'] == backend and reply['policy_manifest_sha256'] == digest(path)
                and reply['action'] == expected['action'] and reply['distribution'] == expected['distribution'],
                'Published command disagrees with the selected policy')
        if name == 'checked_to_river':
            require(closing_check(state), 'CLI route did not reach the opening river bet')
    return dict(valid_requests=list(cases),malformed_request_rejected=True,policy_sha256=digest(path),
                closing_fixture_has_candidate_change=changed is not None)


def publish(sha):
    _, parent, fit = frozen(sha)
    selection = read(STUDY/'selection.json')
    tests = gates(selection['paired_gain'],selection['mixed_gain'],selection['four_table_gain'])
    accepted = all(tests.values())
    backend, factory = (BACKEND,RiverBetRestraintPolicy) if accepted else (PARENT,RiverValueStepPolicy)
    refs = fit['policies'] if accepted else parent
    require(selection['complete'] and selection['evaluation_complete'] and selection['design_sha256'] == sha
            and selection['gates'] == tests and selection['backend'] == backend and selection['policies'] == refs
            and selection['selected'] == ('candidate' if accepted else 'parent')
            and selection['candidate_sha256'] == digest(STUDY/'candidate.json')
            and read(REPORT/'selection.json') == {k:v for k,v in selection.items() if k != 'policies'},
            'Cannot publish selection with inconsistent gates or provenance')
    final = STUDY/'play'
    if not final.exists():
        with tempfile.TemporaryDirectory(dir=STUDY) as temp:
            stage = Path(temp)/'play'
            for sid,ref in refs.items():
                link = stage/f'seed-{sid}'/'policy.json'
                link.parent.mkdir(parents=True)
                link.symlink_to(os.path.relpath(ref['path'],final/f'seed-{sid}'))
            os.rename(stage,final)
    outputs = {}
    with closing(Bridge()) as engine:
        for seed in SEEDS:
            sid = str(seed)
            entry = final/f'seed-{sid}'/'policy.json'
            require(entry.resolve(strict=True) == Path(refs[sid]['path']).resolve(strict=True), 'Wrong play alias')
            outputs[sid] = protocol(engine,entry,seed,backend,factory(entry),RiverBetRestraintPolicy(fit['policies'][sid]['path']))
    result = dict(complete=True,completed_utc=utc(),evaluation_complete=True,selected=selection['selected'],
                  backend=backend,design_sha256=sha,selection_sha256=digest(STUDY/'selection.json'),
                  policy_sha256=selection['policy_sha256'],protocol=outputs,
                  normal_jsonl_decisions=sum(len(t['valid_requests']) for t in outputs.values()),
                  rejected_malformed_requests=len(outputs))
    for directory in (STUDY,REPORT):
        atomic_json(directory/'play-ready.json',result)
    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('design_sha')
    parser.add_argument('phase',choices=('score','publish'))
    args = parser.parse_args()
    print(json.dumps((score if args.phase == 'score' else publish)(args.design_sha),allow_nan=False))
