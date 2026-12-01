"""Recover both December river candidates from one delta and their common incumbent."""
import argparse
import gzip
import json
import os
from pathlib import Path
import tarfile

from controlled_poker_refit import read, verify_files
from evaluate_average_baseline import semantic_seed
from fullhouse_v3_common import ROOT, atomic_json, digest
from plan_poker_backup_retention import DEFAULT_BUDGET
from poker_flop_repair import _ref
from poker_preflop_specialist import file_ref
from poker_river_call_diverse import DiverseRiverCallPolicy
from poker_river_value_step import BINS, RiverValueStepPolicy
from register_poker_fixed_preflop_backup import BackupTarget, INDEX, plan_retention, prepare, register
from snapshot_poker_preflop_dose import file_meta, restore_files
from snapshot_poker_scheduled_window import pack_and_restore
from snapshot_poker_street_progress import SEEDS, require
import snapshot_poker_river_value_step as learned

REL = Path('preflop-followup/480-v1/river-quarter-confirmation-20261201')
STUDY, REPORT = ROOT/'artifacts'/REL, ROOT/'reports'/REL
ARCHIVE = ROOT/'artifacts/exports'/(REL.name + '-policies.tar.gz')
MODE = 'river-value-step-and-quarter-comparison-v1'
TARGET = BackupTarget(STUDY, ARCHIVE, MODE)
EMBEDDED = 'fitted/river-value-step-20261201-policy.tar.gz'
FIRST_SHA = 'c3a82b5a0ad5cf703d1734e1ee864d1850dce7e73cfdd0155570ae7bf181b59f'
COVERAGE_DESIGN = 'ca003655a68cb8f576cfe4c792bca683b0c3065d792141476cc76ccd9e421412'
COVERAGE_SUMMARY = '1d276d36ee4fc5e3de53acb1f9d1dcfe6ff79687cc7f120f9b5b458f79616521'


def read_manifest(archive):
    with tarfile.open(archive, 'r:gz') as tar:
        return json.load(tar.extractfile('recovery-manifest.json'))


def inputs():
    ready = learned.ready_source()
    require(ready['sha256'] == FIRST_SHA and ready['fitting_complete'] and
            ready['primary_evaluation_complete'] and not ready['full_evaluation_complete'] and
            ready['selected'] == 'parent', 'Embedded fitted checkpoint differs from its recorded disposition')
    coverage = learned.STUDY/'coverage'
    verify_files({coverage/'design.json': COVERAGE_DESIGN, learned.REPORT/'coverage/design.json': COVERAGE_DESIGN,
                  coverage/'summary.json': COVERAGE_SUMMARY, learned.REPORT/'coverage/summary.json': COVERAGE_SUMMARY})
    diag = read(coverage/'summary.json')
    fit = read(learned.STUDY/'candidate.json')
    require(diag['complete'] and diag['diagnostic_only'] and not diag['original_all_pressure_gate_substituted'] and
            diag['design_sha256'] == COVERAGE_DESIGN and diag['model_sha256'] == fit['model_sha256'] and
            diag['candidate_sha256'] == digest(learned.STUDY/'candidate.json'), 'Supplementary panel differs from fit')
    candidate, design, selection, play = [read(STUDY/name) for name in
                                          ('candidate.json', 'design.json', 'selection.json', 'play-ready.json')]
    require(candidate['complete'] and candidate['fixed_configuration'] and candidate['new_fits'] == 0 and
            design['new_fits'] == 0 and design['new_selfplay_iterations'] == 0 and
            design['learned_candidate_sha256'] == diag['candidate_sha256'] and
            design['learned_model_sha256'] == selection['learned_model_sha256'] == fit['model_sha256'],
            'Confirmation is not the frozen comparison of the two archived candidates')
    thresholds = design['adoption']
    gates = dict(primary_lower_positive=selection['paired_gain']['lower'] > thresholds['primary_lower_95_bb_per_decision_above'],
                 primary_dealt_positive=selection['paired_gain']['observed_contribution_bb_per_100'] > thresholds['primary_dealt_bb_per_100_above'],
                 mixed_dealt_nonnegative=selection['mixed_gain']['observed_contribution_bb_per_100'] >= thresholds['mixed_equal_field_dealt_bb_per_100_at_least'],
                 four_table_dealt_positive=selection['four_table_gain']['observed_contribution_bb_per_100'] > thresholds['four_field_dealt_bb_per_100_above'],
                 pressure_risk_within_limit=selection['pressure']['risk_upper_bb_per_100'] <= thresholds['pressure_max_upper_loss_bb_per_100'])
    require(selection['gates'] == gates and selection['completed_cells'] == 15, 'Incomplete or inconsistent quarter evaluation')
    chosen = selection['selected'] == 'candidate'
    require(selection['selected'] in ('candidate', 'parent') and selection['complete'] and
            selection['evaluation_complete'] and selection['backend'] == play['backend'] ==
            (learned.LEARNER if chosen else learned.INCUMBENT) and play['complete'] and
            chosen == all(selection['gates'].values()) and
            digest(STUDY/'selection.json') == play['selection_sha256'] and
            digest(STUDY/'candidate.json') == selection['candidate_sha256'] and
            digest(STUDY/'design.json') == selection['design_sha256'],
            'Confirmation, play route or adoption outcomes disagree')
    files = {name: STUDY/name for name in
             ('candidate.json', 'design.json', 'collection-summary.json', 'selection.json', 'play-ready.json')}
    files.update({EMBEDDED: learned.ARCHIVE, 'fitted/coverage/design.json': coverage/'design.json',
                  'fitted/coverage/summary.json': coverage/'summary.json'})
    model = Path(candidate['model']['path'])
    require(file_ref(model) == candidate['model'] and digest(model) == candidate['model_sha256'] ==
            selection['model_sha256'] and read(model)['fractions'] == dict.fromkeys(BINS, .25),
            'Quarter config differs from the verified candidate')
    files['models/model.json'] = model
    base = read(learned.incumbent.STUDY/'selection.json')
    for seed in SEEDS:
        sid = str(seed)
        ref = candidate['policies'][sid]
        path = Path(ref['path'])
        spec = read(path)
        expected = ref if chosen else base['policies'][sid]
        require(spec['seed'] == seed and file_ref(path) == ref and file_ref(_ref(spec['model'], path.parent)) ==
                candidate['model'] and file_ref(_ref(spec['baseline'], path.parent)) == base['policies'][sid] and
                selection['policy_sha256'][sid] == play['policy_sha256'][sid] == expected['sha256'] and
                file_ref(selection['policies'][sid]['path']) == expected, 'Wrong selected seed policy')
        files[f'models/seed-{sid}/source-policy.json'] = path
    script = ROOT/'scripts'
    sources = {'confirm_poker_river_quarter.py': selection['scorer_sha256'],
               'evaluate_poker_river_value_step_coverage.py':
                   read(coverage/'design.json')['source_hashes']['evaluate_poker_river_value_step_coverage.py']}
    verify_files({script/name: sha for name, sha in sources.items()})
    verify_files({script/name: sha for name, sha in design['collection_source_sha256'].items()})
    for name in (*sources, 'register_poker_river_quarter.py', 'collect_poker_river_quarter.py',
                 'poker_river_value_step.py', 'run_poker.py', Path(__file__).name):
        files['scripts/'+name] = script/name
    return files, candidate, selection


def reattach(tree, dependencies):
    nested = tree/EMBEDDED
    verify_files({nested:FIRST_SHA, tree/'fitted/coverage/design.json':COVERAGE_DESIGN,
                  tree/'fitted/coverage/summary.json':COVERAGE_SUMMARY})
    first_tree = tree/'fitted/recovered'
    first_manifest = read_manifest(nested)
    require(first_manifest['checkpoint_mode'] == learned.MODE and
            first_manifest['dependency_archive_order'] == list(learned.ORDER), 'Wrong embedded archive')
    restore_files(nested, first_tree, 'recovery-manifest.json', lambda _: True, 100*1024**2, first_manifest)
    require(learned.reattach(first_tree, dependencies) == learned.INCUMBENT, 'Wrong embedded fit selection')
    result = read(tree/'selection.json')
    candidate = result['selected'] == 'candidate'
    require(result['selected'] in ('candidate', 'parent') and
            result['backend'] == (learned.LEARNER if candidate else learned.INCUMBENT), 'Wrong recovery selection')
    model = tree/'models/model.json'
    verify_files({model: result['model_sha256']})
    for seed in SEEDS:
        sub = f'seed-{seed}'
        folder = tree/'models'/sub
        source = folder/'source-policy.json'
        spec = read(source)
        base = first_tree/'parent/play'/sub/'policy.json'
        base_source = first_tree/'parent/models'/sub/'source-policy.json'
        require(spec['seed'] == seed and spec['baseline']['sha256'] == digest(base_source) and
                spec['model']['sha256'] == digest(model), 'Relocated quarter parent or model differs')
        verify_files({source if candidate else base_source: result['policy_sha256'][str(seed)]})
        restored = folder/'restored-policy.json'
        atomic_json(restored, dict(spec, model=file_ref(model), baseline=file_ref(base)))
        alias = tree/'play'/sub/'policy.json'
        alias.parent.mkdir(parents=True)
        alias.symlink_to(os.path.relpath(restored if candidate else base, alias.parent))
    return result['backend']


def exercise(tree, candidate, result):
    records = {}
    fit = read(learned.STUDY/'candidate.json')
    base = read(learned.incumbent.STUDY/'selection.json')
    for seed in SEEDS:
        sid, sub = str(seed), f'seed-{seed}'
        first_tree = tree/'fitted/recovered'
        live_paths = [base['policies'][sid]['path'], fit['policies'][sid]['path'], candidate['policies'][sid]['path'],
                      result['policies'][sid]['path']]
        restored_paths = [first_tree/'parent/play'/sub/'policy.json', first_tree/'models'/sub/'restored-policy.json',
                          tree/'models'/sub/'restored-policy.json', tree/'play'/sub/'policy.json']
        backends = [learned.INCUMBENT, learned.LEARNER, learned.LEARNER, result['backend']]
        factories = [DiverseRiverCallPolicy if backend == learned.INCUMBENT else RiverValueStepPolicy for backend in backends]
        original = [cls(path) for cls, path in zip(factories, live_paths, strict=True)]
        restored = [cls(path) for cls, path in zip(factories, restored_paths, strict=True)]
        total = changed = 0
        for ledger in sorted((learned.STUDY/'holdout').glob(f'*/{sub}/positions.jsonl.gz')):
            with gzip.open(ledger, 'rt') as stream:
                for row in map(json.loads, stream):
                    state = row['root_observation']
                    rng = semantic_seed(row['deal_seed'], row['hero'], state)
                    expected = [policy.decide(state, rng) for policy in original]
                    for answer, policy in zip(expected, restored, strict=True):
                        require(learned.same_decision(answer, policy.decide(state, rng)), 'Restored policy differs')
                    total += 1
                    masses = sorted(learned.call_mass(r) for r in expected[:3])
                    if min(b-a for a,b in zip(masses, masses[1:])) > 1.e-12:
                        if changed == 0:
                            for path, backend, answer in zip(restored_paths, backends, expected, strict=True):
                                learned.serve_restored(path, backend, row, rng, answer)
                        changed += 1
                    if changed >= 3 and total >= 16:
                        break
            if changed >= 3 and total >= 16:
                break
        require(changed >= 3 and total >= 16, 'Insufficient distinct, exercised call probabilities')
        records[sid] = dict(real_river_decisions=total, three_way_probability_changes=changed, cli_routes=len(backends))
    return records


def pack():
    files, candidate, choice = inputs()
    deps, full_id = learned.dependency_files()
    manifest = dict(checkpoint_mode=MODE, restore_dependencies=learned.PARENTS, dependency_archive_order=list(learned.ORDER),
                    selected_backend=choice['backend'], embedded_fit_sha256=FIRST_SHA, coverage_summary_sha256=COVERAGE_SUMMARY,
                    files={name:file_meta(path) for name,path in sorted(files.items())})

    def verify(tree):
        require(reattach(tree, deps) == choice['backend'], 'Wrong final recovery backend')
        return exercise(tree, candidate, choice)

    count, checks = pack_and_restore(ARCHIVE, files, manifest, verify)
    ready = dict(kind='derived-policy-probe', checkpoint_mode=MODE, run=REL.name, parent_iteration=480,
                 parent_manifest_file_id=full_id, archive=str(ARCHIVE), **file_meta(ARCHIVE),
                 restore_dependencies=learned.PARENTS, embedded_fit_archive_sha256=FIRST_SHA, fitting_complete=True,
                 new_fitting_in_confirmation=0, restoration_verified=True, resumable_selfplay=False,
                 new_selfplay_iterations=0, external_backup=False, selected=choice['selected'], selected_backend=choice['backend'],
                 selection_sha256=digest(STUDY/'selection.json'), decision_restoration=checks, archive_members=count,
                 archive_includes_final_evaluation_summary=True, archive_includes_raw_hands=False,
                 fitted_stage_full_evaluation_complete=False, fitted_stage_supplemental_coverage_included=True,
                 quarter_confirmation_evaluation_complete=True)
    atomic_json(STUDY/'backup-ready.json', ready)
    return {key:ready[key] for key in ('bytes', 'sha256', 'decision_restoration')}


def ready_source():
    ready = read(STUDY/'backup-ready.json')
    require(ready['archive'] == str(ARCHIVE) and ready['checkpoint_mode'] == MODE and ready['restoration_verified'] and
            ready['selection_sha256'] == digest(STUDY/'selection.json') and ready['embedded_fit_archive_sha256'] == FIRST_SHA and
            ready['restore_dependencies'] == learned.PARENTS and file_meta(ARCHIVE) == {k:ready[k] for k in ('bytes','sha256')},
            'Verified combined archive differs from frozen selection')
    return ready


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('action', choices=('pack', 'restore', 'prepare', 'check', 'commit'))
    cli.add_argument('--owner')
    cli.add_argument('--archive', type=Path)
    cli.add_argument('--sha256')
    cli.add_argument('--destination', type=Path)
    cli.add_argument('--dependencies', type=Path, nargs=len(learned.ORDER), help='Paths in manifest dependency_archive_order')
    args = cli.parse_args()
    if args.action == 'pack':
        proof = pack()
    elif args.action == 'restore':
        if not all((args.archive, args.sha256, args.destination, args.dependencies)):
            cli.error('Supply the archive, checksum, dependency archives and an empty destination')
        verify_files({args.archive:args.sha256})
        dst = args.destination.resolve()
        require(not dst.exists() or dst.is_dir() and not any(dst.iterdir()), 'Use an empty restore destination')
        manifest = read_manifest(args.archive)
        require(manifest['checkpoint_mode'] == MODE and manifest['restore_dependencies'] == learned.PARENTS and
                manifest['dependency_archive_order'] == list(learned.ORDER), 'Wrong restore manifest')
        restore_files(args.archive, dst, 'recovery-manifest.json', lambda _: True, 100*1024**2, manifest)
        proof = dict(selected_backend=reattach(dst, args.dependencies))
    elif args.action == 'prepare':
        used = sum(row['bytes'] + row.get('manifest_bytes',0) for row in read(INDEX)['backups'] if not row.get('deleted_remote'))
        require(used + ready_source()['bytes'] <= DEFAULT_BUDGET, 'Upload would exceed managed budget')
        proof = prepare(TARGET, ready_source)
    else:
        if not args.owner:
            cli.error('Supply the approved Drive owner')
        proof = register(args.action, args.owner, TARGET, ready_source, plan_retention)
        if args.action == 'commit':
            ready = ready_source()
            proof.pop('restored_both_street_networks', None)
            for key in ('archive_includes_final_evaluation_summary', 'archive_includes_raw_hands',
                        'fitted_stage_full_evaluation_complete', 'fitted_stage_supplemental_coverage_included',
                        'quarter_confirmation_evaluation_complete', 'selected', 'selected_backend', 'decision_restoration'):
                proof[key] = ready[key]
            for folder in (STUDY, REPORT):
                atomic_json(folder/'backup-verification.json', proof)
    print(json.dumps(proof, indent=2))


if __name__ == '__main__':
    main()
