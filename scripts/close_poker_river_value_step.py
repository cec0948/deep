"""Keep the verified parent when the registered pressure table exhausts its card budget."""
import argparse
from contextlib import closing
import fcntl
import json
import os

from collect_poker_river_value_step import PRIOR, REPORT, STUDY
from controlled_poker_refit import read, utc, verify_files
from fullhouse_runtime import Bridge
from fullhouse_v3_common import atomic_json, digest
from poker_river_call_diverse import DiverseRiverCallPolicy
from score_poker_river_continuation import smoke
from score_poker_river_value_step import PARENT, PRIMARY, SEEDS, STRESS, inputs, require


def coverage(spec):
    status = read(STUDY/'collection-status.json')
    expected_error = 'Insufficient observations at end of pressure/'
    require(status['state'] == 'failed' and not status['active'] and status['planned'] == 9
            and status['completed'] == 6 and expected_error in status['error'], 'Expected the stress coverage stop')
    cfg = spec['collection']['holdout']
    cells = {}
    for seed in SEEDS:
        sid = str(seed)
        directory = STUDY/'holdout'/STRESS/f'seed-{sid}'
        observed = read(directory/'progress.json')
        first, limit = cfg['ranges'][STRESS][sid]
        scanned, roots = observed['attempted_deals'], observed['positions']
        exhausted = (f'{expected_error}{sid} range' in status['error'] and scanned == limit - first)
        require(not (directory/'collection-complete.json').exists() and 0 < scanned <= limit - first
                and 0 <= roots < cfg['positions_per_cell'], 'Wrong stress observation or completed receipt')
        cells[sid] = dict(verified_scan_lower_bound=scanned, observed_positions_at_last_progress=roots,
                          range_exhausted=exhausted, progress_sha256=digest(directory/'progress.json'))
    require(any(cell['range_exhausted'] for cell in cells.values()), 'The failed stratum did not exhaust its range')
    return cells


def retain(sha):
    spec, candidate, refs = inputs(sha)
    stress = coverage(spec)
    measurement = STUDY/'primary-evaluation.json'
    primary = read(measurement)
    verify_files({REPORT/'primary-evaluation.json': digest(measurement),
                  STUDY/'candidate.json': primary['candidate_sha256']})
    require(primary['primary_panel_complete'] and not primary['adoption_decision_made']
            and primary['design_sha256'] == sha and primary['model_sha256'] == candidate['model_sha256']
            and tuple(primary['primary_fields']) == PRIMARY and primary['unique_holdout_deals'] == 1536,
            'Incomplete or unrelated primary panel')
    gain = primary['paired_gain']
    gates = dict(primary_lower_positive=gain['lower'] > 0.,
                 primary_dealt_positive=gain['observed_contribution_bb_per_100'] > 0., pressure_mean_nonnegative=None)
    with (STUDY/'score.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        require(not (STUDY/'selection.json').exists(), 'A selection is already recorded')
        decision = dict(complete=True, evaluation_complete=False, adoption_eligible=False,
                        outcome='retained_parent_incomplete_pressure_coverage', completed_utc=utc(),
                        design_sha256=sha, candidate_sha256=primary['candidate_sha256'],
                        model_sha256=candidate['model_sha256'], scorer_sha256=primary['scorer_sha256'],
                        closure_source_sha256=digest(__file__), primary_evaluation_sha256=digest(measurement),
                        collection_status_sha256=digest(STUDY/'collection-status.json'), selected='parent', backend=PARENT,
                        policy_sha256={sid: ref['sha256'] for sid, ref in refs.items()}, gates=gates,
                        paired_gain=gain, stress_gain=None, all_table_gain=None, stress_coverage=stress,
                        evaluated_cells=6, planned_cells=9, scored_primary_deals=primary['unique_holdout_deals'],
                        primary_attempted_deals=primary['attempted_deals'], whole_game_win_rate_measured=False)
        atomic_json(REPORT/'selection.json', decision)
        atomic_json(STUDY/'selection.json', dict(decision, policies=refs))
    return decision


def publish(sha):
    spec, candidate, refs = inputs(sha)
    result = read(STUDY/'selection.json')
    require(result['design_sha256'] == sha and result['complete'] and result['selected'] == 'parent'
            and result['backend'] == PARENT and result['policies'] == refs and not result['evaluation_complete']
            and not result['adoption_eligible'] and result['gates']['pressure_mean_nonnegative'] is None
            and result['stress_coverage'] == coverage(spec) and result['model_sha256'] == candidate['model_sha256']
            and read(REPORT/'selection.json') == {k: v for k, v in result.items() if k != 'policies'},
            'Unverified retained-parent disposition')
    verify_files({STUDY/'candidate.json': result['candidate_sha256'], STUDY/'primary-evaluation.json': result['primary_evaluation_sha256']})
    directory = STUDY/'play'
    source = PRIOR/'play'
    if not directory.exists():
        directory.symlink_to(os.path.relpath(source, STUDY), target_is_directory=True)
    require(directory.resolve(strict=True) == source.resolve(strict=True), 'Play must point to the verified incumbent')
    checks = {}
    with closing(Bridge()) as engine:
        for seed in SEEDS:
            sid = str(seed)
            path = directory/f'seed-{sid}'/'policy.json'
            verify_files({path: refs[sid]['sha256']})
            raw = PRIOR/'train'/'pressure'/f'seed-{sid}'/'positions.jsonl.gz'
            checks[sid] = smoke(path, seed, PARENT, DiverseRiverCallPolicy(path), raw, engine)
    proof = dict(complete=True, evaluation_complete=False, completed_utc=utc(), design_sha256=sha, selected='parent',
                 selection_sha256=digest(STUDY/'selection.json'), backend=PARENT,
                 policy_sha256=result['policy_sha256'], protocol=checks,
                 normal_jsonl_decisions=sum(len(p['valid_requests']) for p in checks.values()),
                 rejected_malformed_requests=len(checks))
    for folder in (STUDY, REPORT):
        atomic_json(folder/'play-ready.json', proof)
    return proof


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('design_sha')
    parser.add_argument('phase', choices=('retain', 'publish'))
    args = parser.parse_args()
    result = (retain if args.phase == 'retain' else publish)(args.design_sha)
    print(json.dumps(result, allow_nan=False))
