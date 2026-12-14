"""Independently value a frozen closing-river response on fresh, naturally reached decisions."""
import argparse
from contextlib import closing
import fcntl
import gzip
import json
import math
import os
from pathlib import Path
import random
import tempfile

import numpy as np
from scipy.special import expit

from audit_poker_river_call_learning import geometry, payouts, public_features
from collect_poker_river_response import PRIOR, REPORT, STUDY, design, opponent_for
from controlled_poker_refit import read, utc, verify_files
from evaluate_average_baseline import semantic_seed
from fullhouse_runtime import BRIDGE, Bridge
from fullhouse_v3_common import ROOT, atomic_json, digest
from poker_river_dominance import closing_call_floor
from poker_river_response import RiverResponsePolicy
from poker_river_value_step import RiverValueStepPolicy, adjust, direction_bin
from score_poker_river_call_learning import CALL, FOLD, distribution, settlement
from score_poker_river_checked_bet import GROUPS, MIXED, PARENT, PRIMARY, gates, unchanged
from score_poker_river_continuation import cell_summary, smoke, summarize_cells, verify_reach
from score_poker_river_value_step import audit_scan
from score_poker_street_progress import SEEDS, require


CANDIDATE = 'river-response'


def frozen(sha):
    spec = design(sha)
    verify_files({PRIOR/'selection.json': spec['parent_selection_sha256'], BRIDGE: spec['native_engine_sha256']})
    parent, fit = read(PRIOR/'selection.json'), read(STUDY/'candidate.json')
    require(parent['backend'] == PARENT and parent['selected'] == 'candidate' and parent['evaluation_complete']
            and fit['complete'] and fit['design_sha256'] == sha
            and fit['parent_model_sha256'] == spec['parent_model_sha256'] == parent['model_sha256'],
            'Unexpected source of the fitted policy')
    require(read(REPORT/'candidate.json') == {k:v for k,v in fit.items() if k not in ('model','policies')},
            'Frozen fit differs between public and private records')
    verify_files({folder/'train-summary.json': fit['train_summary_sha256'] for folder in (STUDY, REPORT)})
    names = spec['fit']['candidates']
    losses = {name: fit['candidates'][name]['validation_log_loss'] for name in names}
    require(names == ['uniform', 'sqrt_pot'] and all(map(math.isfinite, losses.values()))
            and fit['validation_winner'] == min(names, key=losses.get)
            and fit['training_positions'] == 4704 and fit['validation_positions'] == 576,
            'Incorrect validation split or promotion to held-out evaluation')
    rule = spec['adoption']
    require(tuple(rule['primary_fields']) == PRIMARY and tuple(rule['mixed_fields']) == MIXED
            and rule['primary_lower_95_bb_per_decision_above'] == rule['primary_dealt_bb_per_100_above'] == 0
            and rule['mixed_equal_field_dealt_bb_per_100_at_least'] == rule['four_field_dealt_bb_per_100_above'] == 0,
            'Scoring rule differs from the registered gate')
    holdout = spec['collection']['holdout']
    require(tuple(spec['seeds']) == SEEDS and set(holdout['ranges']) == set(GROUPS)
            and all(holdout['positions_per_cell'][g] == 384 for g in GROUPS), 'Unexpected holdout panel')
    bounds = sorted((lo, hi) for panel in spec['collection'].values()
                    for group in panel['ranges'].values() for lo, hi in group.values())
    require(all(lo < hi for lo, hi in bounds) and all(b <= c for (_, b), (c, _) in zip(bounds, bounds[1:])),
            'Overlapping original card ranges')
    verify_files({ROOT/'scripts'/name: h for name,h in fit['sources'].items()})
    for source in (parent, fit):
        require(set(source['policies']) == set(map(str,SEEDS)), 'Missing seed policy')
        for sid,ref in source['policies'].items():
            verify_files({ref['path']: source['policy_sha256'][sid]})
            require(ref['sha256'] == source['policy_sha256'][sid], 'Inconsistent policy digest')
    verify_files({fit['model']['path']: fit['model_sha256']})
    model = read(fit['model']['path'])
    require(model['parent_model_sha256'] == parent['model_sha256']
            and model['threshold'] == spec['fit']['threshold'] == .05
            and model['fraction'] == spec['fit']['fraction'] == .5, 'Model differs from evaluation contract')
    return spec, parent['policies'], fit, model


class PrefixAudit:
    """Confirm the response policy has the parent's original reach distribution."""

    def __init__(self, parent, candidate):
        self.parent = parent
        self.candidate = candidate

    def decide(self, state, nonce):
        original = self.parent.decide(state, nonce)
        unchanged(original, self.candidate.decide(state, nonce))
        return original


def check_effect(state, model, parent, candidate, nonce, saved_distribution):
    reply = parent.decide(state, nonce)
    trial = candidate.decide(state, nonce)
    before, after = distribution(state, reply), distribution(state, trial)
    require(reply['distribution'] == saved_distribution, 'Incumbent differs from the original held-out policy')
    # Independently enumerate all possible opposing hands from the actor's view.
    calibration = model['calibration']
    x, _ = public_features(state)
    standardized = (x - calibration['center']) / calibration['scale']
    equity = expit(x[0] + calibration['intercept'] + np.dot(calibration['coefficients'], standardized))
    gap = equity - state['amount_owed'] / (state['pot'] + state['amount_owed'])
    require(math.isfinite(gap), 'Invalid predicted call margin')
    delta = 0.
    if closing_call_floor(state) > 0 or abs(gap) <= model['threshold']:
        unchanged(reply, trial)
    else:
        source, target = (FOLD, CALL) if gap > 0. else (CALL, FOLD)
        fraction = model['fraction']
        moved = before.get(source, 0.) * fraction
        delta = moved if target == CALL else -moved
        expected = dict(before)
        expected[source] = before.get(source, 0.) - moved
        expected[target] = before.get(target, 0.) + moved
        require(all(abs(expected.get(k, 0.) - after.get(k, 0.)) < 2e-14 for k in set(expected) | set(after)),
                'Candidate moved a raise or transferred the wrong passive mass')
        sampled = reply['action']
        if sampled['kind'] == source[0] and random.Random(f'river-value-step:response:{nonce}').random() < fraction:
            sampled = {'kind': target[0]}
        require(trial['action'] == sampled, 'A coupled action differs from the frozen policy')
    # This fixed comparison never participates in selecting a play policy.
    bucket = direction_bin(parent.parent, state)
    fixed = reply if bucket is None else adjust(reply, bucket.split('_')[0], .5, f'response:{nonce}')
    diagnostic_delta = distribution(state, fixed).get(CALL, 0.) - before.get(CALL, 0.)
    return delta, diagnostic_delta


def assess_cell(engine, sha, spec, group, seed, parent_ref, fit, model):
    sid = str(seed)
    panel = spec['collection']['holdout']
    start, stop = panel['ranges'][group][sid]
    target = panel['positions_per_cell'][group]
    folder = STUDY/'holdout'/group/f'seed-{seed}'
    raw, metadata = folder/'positions.jsonl.gz', folder/'collection-complete.json'
    receipt = read(metadata)
    opponent, identity = opponent_for('holdout', group, seed)
    require(receipt['complete'] and receipt['split'] == 'holdout' and receipt['design_sha256'] == sha
            and receipt['seed'] == seed and receipt['group'] == group and receipt['first_card'] == start
            and receipt['positions'] == target and receipt['native_settlements'] == 2*target
            and receipt['parent_policy_sha256'] == parent_ref['sha256'] == spec['parent_policy_sha256'][sid]
            and receipt['opponent_sha256'] == identity == spec['opponents']['holdout'][group][sid],
            'Receipt differs from original holdout design')
    verify_files({raw: receipt['position_ledger_sha256']})
    incumbent = RiverValueStepPolicy(parent_ref['path'])
    trial = RiverResponsePolicy(fit['policies'][sid]['path'])
    prefix = PrefixAudit(incumbent, trial)
    previous = start - 1
    recorded = set()
    values, fixed, shifts, sizes, odds = [], [], [], [], []
    with gzip.open(raw, 'rt') as stream:
        for row in map(json.loads, stream):
            deal = row['deal_seed']
            require(previous < deal < stop and row['hero'] == (deal-start)%6 and row['seed'] == seed
                    and row['group'] == group and row['split'] == 'holdout', 'Wrong original card, seat or cell')
            previous = deal
            recorded.add(deal)
            verify_reach(row, prefix, opponent, engine)
            state, chips = settlement(row, engine)
            require(geometry(state), 'Ineligible river root')
            payouts(row)
            nonce = semantic_seed(deal, row['hero'], state)
            shift, fixed_shift = check_effect(state, model, incumbent, trial, nonce, row['parent_distribution'])
            values.append(shift * chips / 100.)
            fixed.append(fixed_shift * chips / 100.)
            shifts.append(shift)
            sizes.append(state['amount_owed'])
            odds.append(state['amount_owed'] / (state['pot'] + state['amount_owed']))
    attempted = previous - start + 1
    require(len(values) == target and previous == receipt['last_card'] and attempted == receipt['attempted_deals'],
            'Incomplete holdout or wrong number of originally dealt hands')
    proof = cell_summary(values, shifts, sizes, odds, attempted)
    proof.update(changed_decisions=sum(abs(s) > 1e-12 for s in shifts),
                 original_scan_spot_checks=audit_scan(engine, start, previous, recorded, incumbent, opponent),
                 receipt_sha256=digest(metadata), ledger_sha256=digest(raw))
    return values, fixed, proof


def score(sha):
    spec, parent, fit, model = frozen(sha)
    fingerprint = digest(STUDY/'candidate.json')
    receipts = [read(STUDY/part/g/f'seed-{s}'/'collection-complete.json')
                for part, panel in spec['collection'].items() for g in panel['ranges'] for s in SEEDS]
    train = read(STUDY/'train-summary.json')
    require(train['complete'] and train['design_sha256'] == sha
            and train['cells'] == [r for r in receipts if r['split'] == 'train'],
            'Training receipts changed between fitting and scoring')
    for folder in (STUDY, REPORT):
        summary = read(folder/'collection-summary.json')
        require(summary['complete'] and summary['design_sha256'] == sha and summary['cells'] == receipts,
                'Incomplete collection or inconsistent receipts')
    values, fixed, proofs = {}, {}, {}
    with (STUDY/'score.lock').open('a') as lock, closing(Bridge()) as engine:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        require(not (STUDY/'selection.json').exists(), 'Score already published')
        for group in GROUPS:
            for seed in SEEDS:
                key = group, seed
                values[key], fixed[key], proofs[key] = assess_cell(
                    engine, sha, spec, group, seed, parent[str(seed)], fit, model)

        def summarize(groups, estimates):
            rows = {k: v for k,v in estimates.items() if k[0] in groups}
            evidence = {k: dict(observed_contribution_bb_per_100=100*math.fsum(v)/proofs[k]['attempted_deals'])
                        for k,v in rows.items()}
            return summarize_cells(rows, evidence)

        primary, mixed, four = [summarize(groups, values) for groups in (PRIMARY, MIXED, GROUPS)]
        decision = gates(primary, mixed, four)
        accepted = all(decision.values())
        refs = fit['policies'] if accepted else parent
        differences = {k: [a-b for a,b in zip(v, fixed[k], strict=True)] for k,v in values.items()}
        frozen(sha)
        verify_files({STUDY/'candidate.json': fingerprint})
        result = dict(complete=True, evaluation_complete=True, completed_utc=utc(), design_sha256=sha,
                      candidate_sha256=fingerprint, scorer_sha256=digest(__file__), model_sha256=fit['model_sha256'],
                      selected='candidate' if accepted else 'parent', backend=CANDIDATE if accepted else PARENT,
                      policy_sha256={s:r['sha256'] for s,r in refs.items()}, gates=decision, paired_gain=primary,
                      mixed_gain=mixed, four_table_gain=four, diagnostic_learned_minus_fixed_primary=summarize(PRIMARY, differences),
                      diagnostic_learned_minus_fixed_mixed=summarize(MIXED, differences),
                      diagnostic_learned_minus_fixed_four=summarize(GROUPS, differences),
                      diagnostic_fixed_vs_parent=summarize(GROUPS, fixed), completed_cells=len(proofs),
                      scored_original_deals=sum(map(len, values.values())), attempted_deals=sum(p['attempted_deals'] for p in proofs.values()),
                      changed_decisions=sum(p['changed_decisions'] for p in proofs.values()), whole_game_win_rate_measured=False,
                      proofs={f'{g}/{s}': p for (g,s),p in proofs.items()})
        atomic_json(REPORT/'selection.json', result)
        atomic_json(STUDY/'selection.json', dict(result, policies=refs))
    return result


def publish(sha):
    _, parent, fit, _ = frozen(sha)
    choice = read(STUDY/'selection.json')
    decision = gates(choice['paired_gain'], choice['mixed_gain'], choice['four_table_gain'])
    accepted = all(decision.values())
    backend, factory = (CANDIDATE, RiverResponsePolicy) if accepted else (PARENT, RiverValueStepPolicy)
    refs = fit['policies'] if accepted else parent
    require(choice['complete'] and choice['evaluation_complete'] and choice['design_sha256'] == sha
            and choice['gates'] == decision and choice['backend'] == backend and choice['policies'] == refs
            and choice['selected'] == ('candidate' if accepted else 'parent')
            and choice['candidate_sha256'] == digest(STUDY/'candidate.json') and choice['scorer_sha256'] == digest(__file__)
            and read(REPORT/'selection.json') == {k: v for k,v in choice.items() if k != 'policies'},
            'Selection differs from the original decision or readback')
    directory = STUDY/'play'
    if not directory.exists():
        with tempfile.TemporaryDirectory(dir=STUDY) as tmp:
            stage = Path(tmp)/'play'
            for sid,ref in refs.items():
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
            raw = STUDY/'holdout'/PRIMARY[0]/f'seed-{sid}'/'positions.jsonl.gz'
            tests[sid] = smoke(entry, seed, backend, factory(entry), raw, engine)
    result = dict(complete=True, completed_utc=utc(), evaluation_complete=True, selected=choice['selected'],
                  backend=backend, design_sha256=sha, selection_sha256=digest(STUDY/'selection.json'),
                  policy_sha256=choice['policy_sha256'], protocol=tests,
                  normal_jsonl_decisions=sum(len(v['valid_requests']) for v in tests.values()),
                  rejected_malformed_requests=len(tests))
    for folder in (STUDY, REPORT):
        atomic_json(folder/'play-ready.json', result)
    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('design_sha')
    parser.add_argument('phase', choices=('score', 'publish'))
    args = parser.parse_args()
    print(json.dumps((score if args.phase == 'score' else publish)(args.design_sha), allow_nan=False))
