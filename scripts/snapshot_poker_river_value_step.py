"""Back up the learned river update and restore its three playable seed policies."""
import argparse
import gzip
import json
import os
from pathlib import Path
import subprocess
import sys
import tarfile

from controlled_poker_refit import read, verify_files
from evaluate_average_baseline import semantic_seed
from fullhouse_v3_common import ROOT, atomic_json, digest
from plan_poker_backup_retention import DEFAULT_BUDGET
from poker_flop_repair import _ref
from poker_preflop_specialist import file_ref
from poker_river_call_diverse import DiverseRiverCallPolicy
from poker_river_value_step import RiverValueStepPolicy
from register_poker_fixed_preflop_backup import BackupTarget, INDEX, plan_retention, prepare, register
from snapshot_poker_preflop_dose import FULL, SPECIALIST, file_meta, restore_files
import snapshot_poker_river_continuation as incumbent
from snapshot_poker_scheduled_window import pack_and_restore
from snapshot_poker_street_progress import SEEDS, V1, require

REL = Path('preflop-followup/480-v1/river-value-step-20261201')
STUDY = ROOT / 'artifacts' / REL
REPORT = ROOT / 'reports' / REL
ARCHIVE = ROOT / 'artifacts/exports' / (REL.name + '-policy.tar.gz')
MODE = 'river-call-value-step-v1'
LEARNER = 'river-value-step'
INCUMBENT = 'river-call-continuation'
TARGET = BackupTarget(STUDY, ARCHIVE, MODE)
PARENT_SHA = 'a789cabcc47d721a284abed739474cae7d2a9dd44dff00113807d870160501da'
PARENTS = [*incumbent.PARENTS, dict(parent_backup_sha256=PARENT_SHA, scope='Selected 11/27 river continuation')]
ORDER = (PARENT_SHA, incumbent.PARENT, V1, FULL, SPECIALIST)


def dependency_files():
    index = read(INDEX)
    parents = incumbent.dependency_paths(index)
    matches = [r for r in index['backups'] if r.get('sha256') == PARENT_SHA and not r.get('deleted_remote')]
    require(len(matches) == 1, 'Expected exactly one active selected continuation archive')
    row = matches[0]
    require(row['status'] == 'complete' and row['selected'] == 'candidate' and
            all(row[k] is True for k in ('restoration_verified', 'verified_remote_size', 'verified_owner_only')) and
            file_meta(Path(row['local_archive'])) == dict(bytes=row['bytes'], sha256=PARENT_SHA),
            'Selected continuation archive differs from the verified index')
    parents[PARENT_SHA] = row
    archives = [Path(parents[h]['local_archive']) for h in ORDER]
    verify_files(dict(zip(archives, ORDER, strict=True)))
    return archives, parents[FULL]['manifest_file_id']


def inputs():
    fit = read(STUDY / 'candidate.json')
    result = read(STUDY / 'selection.json')
    play = read(STUDY / 'play-ready.json')
    primary, stress = result['paired_gain'], result['stress_gain']
    full = result['evaluation_complete']
    require((full is True and stress is not None) or (full is False and stress is None and
            result['all_table_gain'] is None and result['adoption_eligible'] is False),
            'Stress coverage and recorded eligibility disagree')
    gates = dict(primary_lower_positive=primary['lower'] > 0,
                 primary_dealt_positive=primary['observed_contribution_bb_per_100'] > 0,
                 pressure_mean_nonnegative=stress['mean'] >= 0 if full else None)
    chosen = all(gates.values())
    require(fit['complete'] and result['complete'] and play['complete'] and result['gates'] == gates and
            result['selected'] == ('candidate' if chosen else 'parent') and
            result['backend'] == play['backend'] == (LEARNER if chosen else INCUMBENT) and
            digest(STUDY / 'candidate.json') == result['candidate_sha256'] and
            digest(STUDY / 'selection.json') == play['selection_sha256'] and
            digest(STUDY / 'design.json') == fit['design_sha256'] == result['design_sha256'],
            'Candidate, evaluation, selection or play record differs')
    files = {name: STUDY / name for name in ('design.json', 'candidate.json', 'selection.json', 'play-ready.json')}
    primary_path = STUDY/'primary-evaluation.json'
    primary_receipt = read(primary_path)
    require(primary_receipt['primary_panel_complete'] and primary_receipt['paired_gain'] == primary and
            primary_receipt['model_sha256'] == result['model_sha256'] and
            primary_receipt['candidate_sha256'] == result['candidate_sha256'] and
            primary_receipt['scorer_sha256'] == result['scorer_sha256'], 'Primary evaluation differs')
    if not full:
        verify_files({primary_path: result['primary_evaluation_sha256']})
        require(result['selected'] == 'parent' and result['stress_coverage'], 'Unfinished panel adopted a candidate')
    files['primary-evaluation.json'] = primary_path
    model = Path(fit['model']['path'])
    require(fit['model'] == file_ref(model) and digest(model) == fit['model_sha256'] == result['model_sha256'],
            'Shared fitted parameters changed')
    files['models/model.json'] = model
    parent = read(incumbent.STUDY / 'selection.json')
    for seed in SEEDS:
        sid = str(seed)
        ref = fit['policies'][sid]
        path = Path(ref['path'])
        spec = read(path)
        expected = ref if chosen else parent['policies'][sid]
        require(ref == file_ref(path) and ref['sha256'] == fit['policy_sha256'][sid] and spec['seed'] == seed and
                file_ref(_ref(spec['baseline'], path.parent)) == parent['policies'][sid] and
                file_ref(_ref(spec['model'], path.parent)) == fit['model'] and
                result['policy_sha256'][sid] == expected['sha256'] and
                file_ref(result['policies'][sid]['path']) == expected, 'Seed policy or selected parent differs')
        files[f'models/seed-{seed}/source-policy.json'] = path
    source = dict(fit['sources'])
    source['score_poker_river_value_step.py'] = result['scorer_sha256']
    if not full:
        source['close_poker_river_value_step.py'] = result['closure_source_sha256']
    for name, sha in source.items():
        require(Path(name).name == name, 'Expected a script basename')
        path = ROOT / 'scripts' / name
        verify_files({path: sha})
        files['scripts/' + name] = path
    for path in (Path(__file__).resolve(), ROOT / 'scripts/run_poker.py', ROOT / 'scripts/collect_poker_river_value_step.py'):
        files['scripts/' + path.name] = path
    return fit, result, files


def reattach(tree, archives):
    verify_files(dict(zip(archives, ORDER, strict=True)))
    incumbent.restore(archives[0], archives[1:], tree/'parent')
    result = read(tree/'selection.json')
    candidate = result['selected'] == 'candidate'
    require(result['selected'] in ('candidate', 'parent') and
            result['backend'] == (LEARNER if candidate else INCUMBENT), 'Unexpected restored selection')
    model = tree/'models/model.json'
    verify_files({model: result['model_sha256']})
    for seed in SEEDS:
        sub = f'seed-{seed}'
        folder = tree/'models'/sub
        source = folder/'source-policy.json'
        spec = read(source)
        baseline = tree/'parent/play'/sub/'policy.json'
        old_source = tree/'parent/models'/sub/'source-policy.json'
        require(spec['seed'] == seed and spec['baseline']['sha256'] == digest(old_source) and
                spec['model']['sha256'] == digest(model), 'Recovered ancestor or fitted model differs')
        verify_files({source if candidate else old_source: result['policy_sha256'][str(seed)]})
        relocated = folder/'restored-policy.json'
        atomic_json(relocated, dict(spec, baseline=file_ref(baseline), model=file_ref(model)))
        alias = tree/'play'/sub/'policy.json'
        alias.parent.mkdir(parents=True)
        alias.symlink_to(os.path.relpath(relocated if candidate else baseline, alias.parent))
    return result['backend']


def call_mass(reply):
    return sum(r['probability'] for r in reply['distribution'] if r['action']['kind'] == 'call')


def same_decision(first, second):
    return (first['action'], first['distribution']) == (second['action'], second['distribution'])


def serve_restored(path, backend, fixture, rng, expected):
    state = fixture['root_observation']
    request = dict(seed=rng, hero=fixture['hero'], button=state['dealer'], board=state['community_cards'],
                   hole=state['your_cards'], actions=fixture['prefix'])
    proc = subprocess.run([sys.executable, str(ROOT/'scripts/run_poker.py'), '--backend', backend, '--policy', str(path)],
                          input=json.dumps(request)+'\n', text=True, capture_output=True, check=True, timeout=60)
    reply = json.loads(proc.stdout)
    require(reply.get('ok') and reply['backend'] == backend and reply['policy_manifest_sha256'] == digest(path) and
            same_decision(expected, reply), 'Restored JSONL action or distribution differs from the live policy')


def restored_decisions(tree, fit, result):
    proofs = result['proofs'] if result['evaluation_complete'] else read(tree/'primary-evaluation.json')['proofs']
    checks = {}
    for seed in SEEDS:
        sid, sub = str(seed), f'seed-{seed}'
        candidate = RiverValueStepPolicy(fit['policies'][sid]['path'])
        restored_path = tree / 'models' / sub / 'restored-policy.json'
        recovered = RiverValueStepPolicy(restored_path)
        play_path = tree / 'play' / sub / 'policy.json'
        factory = RiverValueStepPolicy if result['selected'] == 'candidate' else DiverseRiverCallPolicy
        live = factory(result['policies'][sid]['path'])
        selected = factory(play_path)
        total = changed = 0
        sample = None
        for ledger in sorted((STUDY/'holdout').glob(f'*/{sub}/positions.jsonl.gz')):
            with gzip.open(ledger, 'rt') as rows:
                for row in map(json.loads, rows):
                    state = row['root_observation']
                    rng = semantic_seed(row['deal_seed'], row['hero'], state)
                    before = candidate.parent.decide(state, rng)
                    after = candidate.decide(state, rng)
                    playable = live.decide(state, rng)
                    require(same_decision(after, recovered.decide(state, rng)) and
                            same_decision(playable, selected.decide(state, rng)), 'Relocated river policy differs')
                    active = abs(call_mass(after) - call_mass(before)) > 1.e-12
                    if sample is None or (active and changed == 0):
                        sample = row, rng, after, playable
                    total += 1
                    changed += int(active)
                    if total >= 16 and changed >= 3:
                        break
            if total >= 16 and changed >= 3:
                break
        require(total >= 16 and sample is not None, 'Insufficient restored hands')
        # A fit with zero learned shifts is valid. For a nonzero measured shift
        # in this seed the restored route must exercise an actually changed case.
        measured = sum(proof['changed_decisions'] for key, proof in proofs.items() if key.endswith('/'+sid))
        require(changed > 0 or measured == 0, 'Restored candidate never exercised a measured change')
        row, rng, after, playable = sample
        serve_restored(restored_path, LEARNER, row, rng, after)
        serve_restored(play_path, result['backend'], row, rng, playable)
        checks[sid] = dict(real_river_decisions=total, changed_call_probabilities=changed,
                           candidate_and_play_served=True)
    return checks


def pack():
    archives, full_id = dependency_files()
    fit, result, files = inputs()
    manifest = dict(checkpoint_mode=MODE, restore_dependencies=PARENTS, dependency_archive_order=list(ORDER),
                    selected_backend=result['backend'], files={name:file_meta(path) for name, path in sorted(files.items())})

    def check(tree):
        require(reattach(tree, archives) == result['backend'], 'Restored incorrect selection')
        return restored_decisions(tree, fit, result)

    members, checks = pack_and_restore(ARCHIVE, files, manifest, check)
    ready = dict(kind='derived-policy-probe', checkpoint_mode=MODE, run=REL.name, parent_iteration=480,
                 parent_manifest_file_id=full_id, archive=str(ARCHIVE), **file_meta(ARCHIVE), restore_dependencies=PARENTS,
                 fitting_complete=True, restoration_verified=True, resumable_selfplay=False, new_selfplay_iterations=0,
                 external_backup=False, selected=result['selected'], selected_backend=result['backend'],
                 selection_sha256=digest(STUDY/'selection.json'), decision_restoration=checks, archive_members=members,
                 archive_includes_final_evaluation_summary=result['evaluation_complete'],
                 archive_includes_final_disposition=True, primary_evaluation_complete=True,
                 full_evaluation_complete=result['evaluation_complete'], archive_includes_raw_hands=False)
    atomic_json(STUDY/'backup-ready.json', ready)
    return {k: ready[k] for k in ('bytes', 'sha256', 'archive_members', 'decision_restoration')}


def ready_source():
    ready = read(STUDY/'backup-ready.json')
    require(ready['kind'] == 'derived-policy-probe' and ready['archive'] == str(ARCHIVE) and
            ready['checkpoint_mode'] == MODE and ready['restoration_verified'] and ready['restore_dependencies'] == PARENTS and
            ready['selection_sha256'] == digest(STUDY/'selection.json') and
            file_meta(ARCHIVE) == {k:ready[k] for k in ('bytes', 'sha256')}, 'Verified archive changed')
    return ready


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('action', choices=('pack', 'restore', 'prepare', 'check', 'commit'))
    cli.add_argument('--owner')
    cli.add_argument('--archive', type=Path)
    cli.add_argument('--dependencies', type=Path, nargs=len(ORDER),
                     help='Paths in the order given by dependency_archive_order in recovery-manifest.json')
    cli.add_argument('--destination', type=Path)
    cli.add_argument('--sha256')
    args = cli.parse_args()
    if args.action == 'pack':
        result = pack()
    elif args.action == 'restore':
        if not all((args.archive, args.dependencies, args.destination, args.sha256)):
            cli.error('Supply the archive, SHA-256, dependencies and empty destination')
        verify_files({args.archive:args.sha256})
        dst = args.destination.resolve()
        require(not dst.exists() or dst.is_dir() and not any(dst.iterdir()), 'Use an empty restore destination')
        with tarfile.open(args.archive) as archive:
            manifest = json.load(archive.extractfile('recovery-manifest.json'))
        require(manifest['checkpoint_mode'] == MODE and manifest['restore_dependencies'] == PARENTS and
                manifest['dependency_archive_order'] == list(ORDER), 'Unexpected recovery manifest')
        restore_files(args.archive, dst, 'recovery-manifest.json', lambda _: True, 100*1024**2, manifest)
        result = dict(backend=reattach(dst, args.dependencies))
    elif args.action == 'prepare':
        active = sum(r['bytes'] + r.get('manifest_bytes', 0) for r in read(INDEX)['backups'] if not r.get('deleted_remote'))
        require(active + ready_source()['bytes'] <= DEFAULT_BUDGET, 'Upload exceeds managed budget')
        result = prepare(TARGET, ready_source)
    else:
        if not args.owner:
            cli.error('Supply the approved Drive owner')
        result = register(args.action, args.owner, TARGET, ready_source, plan_retention)
        if args.action == 'commit':
            ready = ready_source()
            result.pop('restored_both_street_networks', None)
            for key in ('archive_includes_final_evaluation_summary', 'archive_includes_final_disposition',
                        'primary_evaluation_complete', 'full_evaluation_complete', 'archive_includes_raw_hands',
                        'selected', 'selected_backend', 'decision_restoration'):
                result[key] = ready[key]
            for folder in (STUDY, REPORT):
                atomic_json(folder/'backup-verification.json', result)
    print(json.dumps(result, indent=2))


if __name__ == '__main__':
    main()
