"""Verify, restore and register the river response policy with its December 1 dependencies."""
import argparse
import gzip
import json
import math
import os
from pathlib import Path

from collect_poker_river_response import ARCHIVED
from controlled_poker_refit import read, verify_files
from evaluate_average_baseline import semantic_seed
from fullhouse_v3_common import ROOT, atomic_json, digest
from plan_poker_backup_retention import DEFAULT_BUDGET
from poker_flop_repair import _ref
from poker_preflop_specialist import file_ref
from poker_river_response import BACKEND, RiverResponsePolicy
from poker_river_value_step import RiverValueStepPolicy
from register_poker_fixed_preflop_backup import BackupTarget, INDEX, plan_retention, prepare, register
from score_poker_river_checked_bet import gates
from score_poker_river_response import frozen
from snapshot_poker_preflop_dose import file_meta, restore_files
from snapshot_poker_river_checked_bet import ORDER, PARENTS, PARENT_BACKEND, PARENT_SHA, dependencies
from snapshot_poker_river_value_step import call_mass, same_decision, serve_restored
from snapshot_poker_scheduled_window import pack_and_restore
from snapshot_poker_street_progress import SEEDS, require
import snapshot_poker_river_quarter as parent


NAME = 'river-response-20261214'
STUDY, REPORT = parent.STUDY.with_name(NAME), parent.REPORT.with_name(NAME)
ARCHIVE = ROOT/'artifacts/exports'/(NAME + '-policy.tar.gz')
MODE = 'heads-up-river-response-v1'
TARGET = BackupTarget(STUDY, ARCHIVE, MODE)


def inputs():
    files = {name: STUDY/name for name in ('design.json', 'candidate.json', 'train-summary.json', 'collection-summary.json',
                                          'selection.json', 'play-ready.json')}
    design_hash = digest(files['design.json'])
    design, parents, fit, _ = frozen(design_hash)
    collection = read(files['collection-summary.json'])
    result = read(files['selection.json'])
    play = read(files['play-ready.json'])
    files['training-reference.json'] = ARCHIVED
    verify_files({files['train-summary.json']: fit['train_summary_sha256'],
                  ARCHIVED: design['training_reference_sha256'],
                  REPORT/'collection-summary.json': digest(files['collection-summary.json']),
                  REPORT/'play-ready.json': digest(files['play-ready.json'])})
    losses = {name: fit['candidates'][name]['validation_log_loss'] for name in design['fit']['candidates']}
    require(all(math.isfinite(v) for v in losses.values()) and fit['validation_winner'] == min(losses, key=losses.get),
            'Validation winner differs from the registered loss ranking')
    require(design['parent_backup_sha256'] == PARENT_SHA, 'Unexpected training parent')
    tests = gates(result['paired_gain'], result['mixed_gain'], result['four_table_gain'])
    chosen = all(tests.values())
    selected = fit['policies'] if chosen else parents
    require(fit['complete'] and fit['new_selfplay_iterations'] == 0 and collection['complete']
            and result['complete'] and result['evaluation_complete'] and result['completed_cells'] == 12
            and result['gates'] == tests and play['complete'] and play['evaluation_complete']
            and result['selected'] == play['selected'] == ('candidate' if chosen else 'parent')
            and result['backend'] == play['backend'] == (BACKEND if chosen else PARENT_BACKEND)
            and result['policies'] == selected and play['selection_sha256'] == digest(STUDY/'selection.json')
            and result['candidate_sha256'] == digest(STUDY/'candidate.json')
            and all(record['design_sha256'] == design_hash for record in (fit, collection, result, play)),
            'Incomplete or inconsistent fit, evaluation or play route')
    require(read(REPORT/'selection.json') == {k:v for k,v in result.items() if k != 'policies'},
            'Public evaluation differs from selected result')
    expected = {(split, group, seed): count for split, panel in design['collection'].items()
                for group, count in panel['positions_per_cell'].items() for seed in SEEDS}
    for cell in collection['cells']:
        folder = STUDY/cell['split']/cell['group']/f"seed-{cell['seed']}"
        key = cell['split'], cell['group'], cell['seed']
        require(read(folder/'collection-complete.json') == cell and cell['complete']
                and cell['design_sha256'] == design_hash and cell['positions'] == expected.pop(key, None),
                'Cell receipt changed or duplicated')
        verify_files({folder/'positions.jsonl.gz': cell['position_ledger_sha256']})
    require(not expected, 'A registered training or evaluation cell is missing')
    model = Path(fit['model']['path'])
    require(file_ref(model) == fit['model'] and digest(model) == result['model_sha256'] == fit['model_sha256'],
            'Evaluated model changed')
    files['models/model.json'] = model
    for seed in SEEDS:
        sid, sub = str(seed), f'seed-{seed}'
        ref = fit['policies'][sid]
        source = Path(ref['path'])
        policy = read(source)
        require(file_ref(source) == ref and ref['sha256'] == fit['policy_sha256'][sid] and policy['seed'] == seed
                and file_ref(_ref(policy['model'], source.parent)) == fit['model']
                and file_ref(_ref(policy['baseline'], source.parent)) == parents[sid]
                and file_ref(STUDY/'play'/sub/'policy.json') == selected[sid]
                and result['policy_sha256'][sid] == play['policy_sha256'][sid] == selected[sid]['sha256'],
                'Seed manifest, play route or fitted model differs')
        files[f'models/{sub}/source-policy.json'] = source
    scripts = ROOT/'scripts'
    for sources in (design['sources'], fit['sources'], {'score_poker_river_response.py': result['scorer_sha256']}):
        require(all(Path(n).name == n for n in sources), 'Expected script basenames')
        verify_files({scripts/n: sha for n,sha in sources.items()})
        files.update({'scripts/'+n: scripts/n for n in sources})
    for name in ('run_poker.py', 'score_poker_river_checked_bet.py', 'snapshot_poker_river_checked_bet.py',
                 Path(__file__).name):
        files['scripts/'+name] = scripts/name
    return files, fit, result


def reattach(tree, archives):
    verify_files(dict(zip(archives, ORDER, strict=True)))
    base = tree/'parent'
    manifest = parent.read_manifest(archives[0])
    require(manifest['checkpoint_mode'] == parent.MODE
            and manifest['dependency_archive_order'] == list(parent.learned.ORDER), 'Unexpected parent recovery')
    restore_files(archives[0], base, 'recovery-manifest.json', lambda _: True, 100*1024**2, manifest)
    require(parent.reattach(base, archives[1:]) == PARENT_BACKEND, 'Recovered an unexpected parent')
    result, fit = read(tree/'selection.json'), read(tree/'candidate.json')
    chosen = result['selected'] == 'candidate'
    require(result['selected'] in ('candidate', 'parent')
            and result['backend'] == (BACKEND if chosen else PARENT_BACKEND), 'Invalid recovery selection')
    model = tree/'models/model.json'
    verify_files({model: fit['model_sha256']})
    for seed in SEEDS:
        sub = f'seed-{seed}'
        source = tree/'models'/sub/'source-policy.json'
        policy = read(source)
        ancestor = base/'models'/sub/'source-policy.json'
        require(policy['seed'] == seed and policy['model']['sha256'] == fit['model_sha256'],
                'Invalid seed or model in recovered manifest')
        verify_files({source: fit['policy_sha256'][str(seed)], ancestor: policy['baseline']['sha256']})
        verify_files({source if chosen else ancestor: result['policy_sha256'][str(seed)]})
        baseline = base/'play'/sub/'policy.json'
        restored = source.with_name('restored-policy.json')
        atomic_json(restored, dict(policy, baseline=file_ref(baseline), model=file_ref(model)))
        route = tree/'play'/sub/'policy.json'
        route.parent.mkdir(parents=True)
        route.symlink_to(os.path.relpath(restored if chosen else baseline, route.parent))
    return result['backend']


def exercise(tree, fit, result):
    proofs = {}
    factory = RiverResponsePolicy if result['selected'] == 'candidate' else RiverValueStepPolicy
    for seed in SEEDS:
        sid, sub = str(seed), f'seed-{seed}'
        candidate_path = tree/'models'/sub/'restored-policy.json'
        route = tree/'play'/sub/'policy.json'
        original = RiverResponsePolicy(fit['policies'][sid]['path'])
        restored = RiverResponsePolicy(candidate_path)
        selected = factory(result['policies'][sid]['path'])
        recovered = factory(route)
        total = changed = 0
        example = None
        for ledger in sorted((STUDY/'holdout').glob(f'*/{sub}/positions.jsonl.gz')):
            with gzip.open(ledger, 'rt') as stream:
                for row in map(json.loads, stream):
                    state = row['root_observation']
                    nonce = semantic_seed(row['deal_seed'], row['hero'], state)
                    candidate = original.decide(state, nonce)
                    chosen = selected.decide(state, nonce)
                    require(same_decision(candidate, restored.decide(state, nonce))
                            and same_decision(chosen, recovered.decide(state, nonce)),
                            'Restored policy differs from live response')
                    if abs(call_mass(candidate) - call_mass({'distribution':row['parent_distribution']})) > 1.e-12:
                        changed += 1
                        example = row, nonce, candidate, chosen
                    total += 1
                    if total >= 16 and changed >= 3:
                        break
            if total >= 16 and changed >= 3:
                break
        require(total >= 16 and changed >= 3, 'Insufficient coverage of changed decisions')
        row, nonce, candidate, chosen = example
        serve_restored(candidate_path, BACKEND, row, nonce, candidate)
        serve_restored(route, result['backend'], row, nonce, chosen)
        proofs[sid] = dict(real_river_decisions=total, changed_call_probabilities=changed, cli_routes=2)
    return proofs


def pack():
    files, fit, result = inputs()
    archives, full_id = dependencies()
    manifest = dict(checkpoint_mode=MODE, restore_dependencies=PARENTS, dependency_archive_order=list(ORDER),
                    selected_backend=result['backend'], files={n:file_meta(p) for n,p in sorted(files.items())})

    def verify(tree):
        require(reattach(tree, archives) == result['backend'], 'Restored the wrong play backend')
        return exercise(tree, fit, result)

    count, proofs = pack_and_restore(ARCHIVE, files, manifest, verify)
    ready = dict(kind='derived-policy-probe', checkpoint_mode=MODE, run=NAME, parent_iteration=480,
                 parent_manifest_file_id=full_id, archive=str(ARCHIVE), **file_meta(ARCHIVE),
                 restore_dependencies=PARENTS, restoration_verified=True, fitting_complete=True,
                 resumable_selfplay=False, new_selfplay_iterations=0, external_backup=False,
                 selected=result['selected'], selected_backend=result['backend'],
                 selection_sha256=digest(STUDY/'selection.json'), decision_restoration=proofs, archive_members=count,
                 archive_includes_final_evaluation_summary=True, archive_includes_raw_hands=False)
    atomic_json(STUDY/'backup-ready.json', ready)
    return {k:ready[k] for k in ('bytes','sha256','decision_restoration')}


def ready_source():
    ready = read(STUDY/'backup-ready.json')
    require(ready['archive'] == str(ARCHIVE) and ready['checkpoint_mode'] == MODE and ready['restoration_verified']
            and ready['restore_dependencies'] == PARENTS and ready['selection_sha256'] == digest(STUDY/'selection.json')
            and file_meta(ARCHIVE) == {k:ready[k] for k in ('bytes','sha256')}, 'Verified archive changed')
    return ready


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=('pack','restore','prepare','check','commit'))
    parser.add_argument('--owner')
    parser.add_argument('--archive', type=Path)
    parser.add_argument('--sha256')
    parser.add_argument('--destination', type=Path)
    parser.add_argument('--dependencies', type=Path, nargs=len(ORDER), help='Archives in dependency_archive_order')
    args = parser.parse_args()
    if args.action == 'pack':
        proof = pack()
    elif args.action == 'restore':
        if not all((args.archive, args.sha256, args.destination, args.dependencies)):
            parser.error('Supply the archive, checksum, dependency archives and an empty destination')
        verify_files({args.archive: args.sha256})
        dst = args.destination.resolve()
        require(not dst.exists() or dst.is_dir() and not any(dst.iterdir()), 'Restore destination must be empty')
        manifest = parent.read_manifest(args.archive)
        require(manifest['checkpoint_mode'] == MODE and manifest['restore_dependencies'] == PARENTS
                and manifest['dependency_archive_order'] == list(ORDER), 'Incorrect recovery manifest')
        restore_files(args.archive, dst, 'recovery-manifest.json', lambda _: True, 100*1024**2, manifest)
        proof = dict(selected_backend=reattach(dst, args.dependencies))
    elif args.action == 'prepare':
        used = sum(r['bytes'] + r.get('manifest_bytes',0) for r in read(INDEX)['backups'] if not r.get('deleted_remote'))
        require(used + ready_source()['bytes'] <= DEFAULT_BUDGET, 'Archive would exceed managed target')
        proof = prepare(TARGET, ready_source)
    else:
        if not args.owner:
            parser.error('Supply the approved owner')
        proof = register(args.action, args.owner, TARGET, ready_source, plan_retention)
        if args.action == 'commit':
            ready = ready_source()
            proof.pop('restored_both_street_networks', None)
            for key in ('archive_includes_final_evaluation_summary','archive_includes_raw_hands',
                        'selected','selected_backend','decision_restoration'):
                proof[key] = ready[key]
            for directory in (STUDY, REPORT):
                atomic_json(directory/'backup-verification.json', proof)
    print(json.dumps(proof, indent=2))


if __name__ == '__main__':
    main()
