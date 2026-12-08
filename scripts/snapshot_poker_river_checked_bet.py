"""Pack and restore the checked-to river policy against the selected December 1 parent."""
import argparse
import gzip
import json
import os
from pathlib import Path

from controlled_poker_refit import read, verify_files
from evaluate_average_baseline import semantic_seed
from fullhouse_v3_common import ROOT, atomic_json, digest
from plan_poker_backup_retention import DEFAULT_BUDGET
from poker_flop_repair import _ref
from poker_preflop_specialist import file_ref
from poker_river_checked_bet import BACKEND, CheckedRiverBetPolicy
from poker_river_value_step import RiverValueStepPolicy
from register_poker_fixed_preflop_backup import BackupTarget, INDEX, plan_retention, prepare, register
from snapshot_poker_preflop_dose import file_meta, restore_files
from snapshot_poker_river_value_step import same_decision, serve_restored
from snapshot_poker_scheduled_window import pack_and_restore
from snapshot_poker_street_progress import SEEDS, require
import snapshot_poker_river_quarter as parent

NAME = 'river-checked-bet-20261208'
STUDY, REPORT = parent.STUDY.with_name(NAME), parent.REPORT.with_name(NAME)
ARCHIVE = ROOT / 'artifacts/exports' / (NAME + '-policy.tar.gz')
MODE = 'heads-up-checked-river-bet-v1'
TARGET = BackupTarget(STUDY, ARCHIVE, MODE)
PARENT_SHA = '013b5377469c346f4325060e6e87689f93726d786087b12e01a2cd9f83b1afca'
PARENT_BACKEND = 'river-value-step'
ORDER = (PARENT_SHA, *parent.learned.ORDER)
PARENTS = [*parent.learned.PARENTS,
           dict(parent_backup_sha256=PARENT_SHA, scope='Selected December 1 river quarter policy')]


def dependencies():
    archives, full_id = parent.learned.dependency_files()
    matches = [row for row in read(INDEX)['backups'] if row.get('sha256') == PARENT_SHA and not row.get('deleted_remote')]
    require(len(matches) == 1, 'Expected one retained December 1 archive')
    row = matches[0]
    archive = Path(row['local_archive'])
    require(row['status'] == 'complete' and row['checkpoint_mode'] == parent.MODE
            and row['selected'] == 'candidate' and row['selected_backend'] == PARENT_BACKEND
            and row['restore_dependencies'] == parent.learned.PARENTS
            and all(row[key] is True for key in ('verified_owner_only', 'verified_remote_size', 'restoration_verified'))
            and file_meta(archive) == dict(bytes=row['bytes'], sha256=PARENT_SHA),
            'Local or indexed December 1 source differs from the verified backup')
    return [archive, *archives], full_id


def inputs():
    fit = read(STUDY/'candidate.json')
    result = read(STUDY/'selection.json')
    play = read(STUDY/'play-ready.json')
    spec = read(STUDY/'design.json')
    require(spec['parent_backup_sha256'] == PARENT_SHA, 'Unregistered parent archive')
    verify_files({ROOT/'scripts'/name: sha for name,sha in spec['sources'].items()})
    primary, mixed, four = result['paired_gain'], result['mixed_gain'], result['four_table_gain']
    gates = dict(primary_lower_positive=primary['lower'] > 0.,
                 primary_dealt_positive=primary['observed_contribution_bb_per_100'] > 0.,
                 mixed_dealt_nonnegative=mixed['observed_contribution_bb_per_100'] >= 0.,
                 four_table_dealt_positive=four['observed_contribution_bb_per_100'] > 0.)
    require(fit['complete'] and fit['new_selfplay_iterations'] == 0 and result['evaluation_complete']
            and result['complete'] and play['complete'] and result['completed_cells'] == 12
            and result['gates'] == gates and result['selected'] == ('candidate' if all(gates.values()) else 'parent')
            and result['backend'] == play['backend'] == (BACKEND if result['selected'] == 'candidate' else PARENT_BACKEND)
            and result['candidate_sha256'] == digest(STUDY/'candidate.json')
            and fit['design_sha256'] == result['design_sha256'] == digest(STUDY/'design.json')
            and play['selection_sha256'] == digest(STUDY/'selection.json'), 'Fit, evaluation, or play route differs')
    verify_files({parent.STUDY/'selection.json': spec['parent_selection_sha256'],
                  REPORT/'design.json': fit['design_sha256']})
    ancestor = read(parent.STUDY/'selection.json')
    require(ancestor['selected'] == 'candidate' and ancestor['backend'] == PARENT_BACKEND
            and ancestor['model_sha256'] == spec['parent_model_sha256'] == fit['parent_model_sha256'],
            'Training source differs from selected December 1 policy')
    files = {name: STUDY/name for name in ('design.json','candidate.json','selection.json','play-ready.json')}
    collection = read(STUDY/'collection-summary.json')
    require(collection['complete'] and collection['design_sha256'] == fit['design_sha256'],
            'Incomplete collection used for the fit or evaluation')
    files['collection-summary.json'] = STUDY/'collection-summary.json'
    model = Path(fit['model']['path'])
    require(file_ref(model) == fit['model'] and digest(model) == result['model_sha256'] == fit['model_sha256'],
            'Fitted model differs from selected evaluation')
    files['models/model.json'] = model
    for seed in SEEDS:
        sid = str(seed)
        ref = fit['policies'][sid]
        source = Path(ref['path'])
        candidate = read(source)
        old = ancestor['policies'][sid]
        selected = ref if result['selected'] == 'candidate' else old
        require(file_ref(source) == ref and ref['sha256'] == fit['policy_sha256'][sid] and candidate['seed'] == seed
                and file_ref(_ref(candidate['model'], source.parent)) == fit['model']
                and file_ref(_ref(candidate['baseline'], source.parent)) == old
                and file_ref(result['policies'][sid]['path']) == selected
                and play['policy_sha256'][sid] == result['policy_sha256'][sid] == selected['sha256'],
                'Policy manifest, selected alias or baseline has changed')
        files[f'models/seed-{seed}/source-policy.json'] = source
    sources = dict(fit['sources'], **{'score_poker_river_checked_bet.py': result['scorer_sha256']})
    verify_files({ROOT/'scripts'/name: h for name,h in sources.items()})
    source_dir = ROOT/'scripts'
    for name in {*sources, 'collect_poker_river_checked_bet.py', 'sample_poker_river_checked_bet.py',
                 'run_poker.py', Path(__file__).name}:
        require(Path(name).name == name, 'Expected script basename')
        files['scripts/'+name] = source_dir/name
    return files, fit, result


def reattach(dst, archives):
    require(len(archives) == len(ORDER), 'Supply every archive in manifest dependency order')
    verify_files(dict(zip(archives, ORDER, strict=True)))
    parent_tree = dst/'parent'
    parent_manifest = parent.read_manifest(archives[0])
    require(parent_manifest['checkpoint_mode'] == parent.MODE and
            parent_manifest['dependency_archive_order'] == list(parent.learned.ORDER), 'Incorrect parent manifest')
    restore_files(archives[0], parent_tree, 'recovery-manifest.json', lambda _: True, 100*1024**2, parent_manifest)
    require(parent.reattach(parent_tree, archives[1:]) == PARENT_BACKEND, 'Unexpected recovered parent')
    fit, result = read(dst/'candidate.json'), read(dst/'selection.json')
    chosen = result['selected'] == 'candidate'
    require(result['selected'] in ('candidate','parent') and result['backend'] == (BACKEND if chosen else PARENT_BACKEND),
            'Unrecognized checked-river selection')
    model = dst/'models/model.json'
    verify_files({model: fit['model_sha256']})
    for seed in SEEDS:
        sid, sub = str(seed), f'seed-{seed}'
        directory = model.parent/sub
        original = directory/'source-policy.json'
        old = parent_tree/'models'/sub/'source-policy.json'
        ancestor = parent_tree/'play'/sub/'policy.json'
        source = read(original)
        require(source['seed'] == seed and source['baseline']['sha256'] == digest(old)
                and source['model']['sha256'] == fit['model_sha256'], 'Relocated seed ancestry differs')
        verify_files({original: fit['policy_sha256'][sid], (original if chosen else old): result['policy_sha256'][sid]})
        relocated = directory/'restored-policy.json'
        atomic_json(relocated, dict(source, model=file_ref(model), baseline=file_ref(ancestor)))
        alias = dst/'play'/sub/'policy.json'
        alias.parent.mkdir(parents=True)
        alias.symlink_to(os.path.relpath(relocated if chosen else ancestor, alias.parent))
    return result['backend']


def exercise(dst, fit, result):
    proofs = {}
    for seed in SEEDS:
        sid, sub = str(seed), f'seed-{seed}'
        restored = dst/'models'/sub/'restored-policy.json'
        play = dst/'play'/sub/'policy.json'
        live = CheckedRiverBetPolicy(fit['policies'][sid]['path'])
        recovered = CheckedRiverBetPolicy(restored)
        factory = CheckedRiverBetPolicy if result['selected'] == 'candidate' else RiverValueStepPolicy
        live_play = factory(result['policies'][sid]['path'])
        recovered_play = factory(play)
        expected_changes = sum(cell['changed_decisions'] for key,cell in result['proofs'].items()
                               if key.endswith('/' + sid))
        needed_changes = min(expected_changes, 3)
        count = changed = 0
        example = None
        for raw in sorted((STUDY/'holdout').glob(f'*/{sub}/positions.jsonl.gz')):
            with gzip.open(raw,'rt') as stream:
                for row in map(json.loads,stream):
                    state = row['root_observation']
                    nonce = semantic_seed(row['deal_seed'], row['hero'], state)
                    before = live.parent.decide(state, nonce)
                    candidate = live.decide(state, nonce)
                    selected = live_play.decide(state, nonce)
                    require(same_decision(candidate, recovered.decide(state,nonce))
                            and same_decision(selected,recovered_play.decide(state,nonce)),
                            'Restored candidate or selected policy differs')
                    delta = candidate.get('shifted_check_probability', 0.)
                    if example is None or (changed == 0 and delta > 0.):
                        example = row, nonce, candidate, selected
                    if delta > 0.:
                        require(any(p['action']['kind'] == 'check' and p['probability'] > 0.
                                    for p in before['distribution']), 'Expected positive parent check mass')
                        changed += 1
                    count += 1
                    if count >= 16 and changed >= needed_changes:
                        break
            if count >= 16 and changed >= needed_changes:
                break
        require(count >= 16 and changed >= needed_changes, 'Insufficient real river decision coverage')
        row, nonce, candidate, selected = example
        serve_restored(restored, BACKEND, row, nonce, candidate)
        serve_restored(play, result['backend'], row, nonce, selected)
        proofs[sid] = dict(real_river_decisions=count, changed_check_probabilities=changed, cli_routes=2)
    return proofs


def pack():
    files, fit, result = inputs()
    archives, full_id = dependencies()
    manifest = dict(checkpoint_mode=MODE, restore_dependencies=PARENTS, dependency_archive_order=list(ORDER),
                    selected_backend=result['backend'], files={n: file_meta(p) for n,p in sorted(files.items())})

    def verify(dst):
        reattach(dst, archives)
        return exercise(dst, fit, result)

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
        proof = dict(selected_backend=reattach(dst,args.dependencies))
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
