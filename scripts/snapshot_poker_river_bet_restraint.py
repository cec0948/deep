"""Recover both December 8 river fits from one archive plus the pinned December 1 ancestors."""
import argparse
import gzip
import json
import os
from pathlib import Path

from collect_poker_river_bet_restraint import REPORT, STUDY
from controlled_poker_refit import read, verify_files
from evaluate_average_baseline import semantic_seed
from fullhouse_v3_common import ROOT, atomic_json, digest
from plan_poker_backup_retention import DEFAULT_BUDGET
from poker_flop_repair import _ref
from poker_preflop_specialist import file_ref
from poker_river_bet_restraint import BACKEND, RiverBetRestraintPolicy
from poker_river_value_step import RiverValueStepPolicy
from register_poker_fixed_preflop_backup import BackupTarget, INDEX, plan_retention, prepare, register
from score_poker_river_bet_restraint import frozen
from score_poker_river_checked_bet import gates
from snapshot_poker_preflop_dose import file_meta, restore_files
from snapshot_poker_river_value_step import same_decision, serve_restored
from snapshot_poker_scheduled_window import pack_and_restore
from snapshot_poker_street_progress import SEEDS, require
import snapshot_poker_river_checked_bet as first

ARCHIVE = ROOT/'artifacts/exports'/(STUDY.name + '-policy.tar.gz')
MODE = 'heads-up-river-bet-restraint-combined-v1'
TARGET = BackupTarget(STUDY, ARCHIVE, MODE)
EMBEDDED = 'first/' + first.ARCHIVE.name
FIRST_SHA = 'cba2b2633d84f7c56391aec62b53e8bf6c370cd68b7904ff259908f8528853f0'


def inputs():
    spec, parents, fit = frozen(digest(STUDY/'design.json'))
    ready = first.ready_source()
    verify_files({first.ARCHIVE: FIRST_SHA, first.STUDY/'selection.json': spec['source_selection_sha256']})
    require(ready['sha256'] == FIRST_SHA and ready['selected'] == 'parent'
            and spec['parent_backup_sha256'] == first.PARENT_SHA, 'Unexpected first-stage selection or ancestry')
    result = read(STUDY/'selection.json')
    play = read(STUDY/'play-ready.json')
    tests = gates(result['paired_gain'],result['mixed_gain'],result['four_table_gain'])
    accepted = all(tests.values())
    refs = fit['policies'] if accepted else parents
    require(result['complete'] and result['evaluation_complete'] and result['completed_cells'] == 12
            and fit['new_selfplay_iterations'] == fit['new_training_deals'] == 0
            and result['gates'] == tests and result['selected'] == play['selected'] == ('candidate' if accepted else 'parent')
            and result['backend'] == play['backend'] == (BACKEND if accepted else first.PARENT_BACKEND)
            and play['complete'] and play['evaluation_complete'] and play['selection_sha256'] == digest(STUDY/'selection.json')
            and result['policies'] == refs and result['policy_sha256'] == play['policy_sha256']
            and result['candidate_sha256'] == digest(STUDY/'candidate.json') and result['model_sha256'] == fit['model_sha256']
            and fit['design_sha256'] == result['design_sha256'] == play['design_sha256'], 'Fitting, scoring or routing is incomplete')
    files = {name: STUDY/name for name in ('design.json','candidate.json','collection-summary.json','selection.json','play-ready.json')}
    for name in ('design.json','collection-summary.json','play-ready.json'):
        verify_files({REPORT/name:digest(files[name])})
    require(read(REPORT/'selection.json') == {k:v for k,v in result.items() if k != 'policies'},
            'Published selection differs')
    collection = read(files['collection-summary.json'])
    require(collection['complete'] and collection['design_sha256'] == fit['design_sha256']
            and len(collection['cells']) == 12, 'Incomplete independent holdout collection')
    files[EMBEDDED] = first.ARCHIVE
    model = Path(fit['model']['path'])
    files['models/model.json'] = model
    for seed in SEEDS:
        sid, sub = str(seed), f'seed-{seed}'
        ref = fit['policies'][sid]
        source = Path(ref['path'])
        policy = read(source)
        require(policy['seed'] == seed and file_ref(_ref(policy['model'],source.parent)) == fit['model']
                and file_ref(_ref(policy['baseline'],source.parent)) == parents[sid]
                and file_ref(STUDY/'play'/sub/'policy.json')['sha256'] == result['policy_sha256'][sid]
                == refs[sid]['sha256'], 'Seed policy or selected reference differs')
        files['models/'+sub+'/source-policy.json'] = source
    sources = dict(spec['sources'], **fit['sources'])
    sources['score_poker_river_bet_restraint.py'] = result['scorer_sha256']
    verify_files({ROOT/'scripts'/name:sha for name,sha in sources.items()})
    for name in {*sources,'score_poker_river_checked_bet.py','run_poker.py',Path(__file__).name}:
        require(Path(name).name == name, 'Expected script basename')
        files['scripts/'+name] = ROOT/'scripts'/name
    return files, fit, result


def reattach(dst, archives):
    embedded = dst/EMBEDDED
    verify_files({embedded:FIRST_SHA})
    first_tree = dst/'first/recovered'
    manifest = first.parent.read_manifest(embedded)
    require(manifest['checkpoint_mode'] == first.MODE and manifest['restore_dependencies'] == first.PARENTS
            and manifest['dependency_archive_order'] == list(first.ORDER), 'Unexpected embedded recovery')
    restore_files(embedded,first_tree,'recovery-manifest.json',lambda _:True,100*1024**2,manifest)
    require(first.reattach(first_tree,archives) == first.PARENT_BACKEND, 'First-stage policy differs from training parent')
    fit, result = read(dst/'candidate.json'), read(dst/'selection.json')
    verify_files({first_tree/'selection.json':read(dst/'design.json')['source_selection_sha256']})
    accepted = result['selected'] == 'candidate'
    require(result['selected'] in ('candidate','parent') and result['backend'] == (BACKEND if accepted else first.PARENT_BACKEND),
            'Invalid second-stage selection')
    model = dst/'models/model.json'
    verify_files({model:fit['model_sha256']})
    for seed in SEEDS:
        sid, sub = str(seed), f'seed-{seed}'
        directory = model.parent/sub
        source = directory/'source-policy.json'
        policy = read(source)
        original_parent = first_tree/'parent/models'/sub/'source-policy.json'
        parent = first_tree/'play'/sub/'policy.json'
        require(policy['seed'] == seed and policy['model']['sha256'] == fit['model_sha256'], 'Wrong source policy')
        verify_files({source:fit['policy_sha256'][sid], original_parent: policy['baseline']['sha256']})
        verify_files({source if accepted else original_parent:result['policy_sha256'][sid]})
        restored = directory/'restored-policy.json'
        atomic_json(restored,dict(policy,baseline=file_ref(parent),model=file_ref(model)))
        alias = dst/'play'/sub/'policy.json'
        alias.parent.mkdir(parents=True)
        alias.symlink_to(os.path.relpath(restored if accepted else parent,alias.parent))
    return result['backend']


def exercise(tree, fit, result):
    checks = {}
    for seed in SEEDS:
        sid, sub = str(seed), f'seed-{seed}'
        path = tree/'models'/sub/'restored-policy.json'
        route = tree/'play'/sub/'policy.json'
        original = RiverBetRestraintPolicy(fit['policies'][sid]['path'])
        restored = RiverBetRestraintPolicy(path)
        factory = RiverBetRestraintPolicy if result['selected'] == 'candidate' else RiverValueStepPolicy
        original_play = factory(result['policies'][sid]['path'])
        restored_play = factory(route)
        total = changed = 0
        example = None
        for ledger in sorted((STUDY/'holdout').glob(f'*/{sub}/positions.jsonl.gz')):
            with gzip.open(ledger,'rt') as stream:
                for row in map(json.loads,stream):
                    state = row['root_observation']
                    nonce = semantic_seed(row['deal_seed'],row['hero'],state)
                    candidate = original.decide(state,nonce)
                    selected = original_play.decide(state,nonce)
                    require(same_decision(candidate,restored.decide(state,nonce))
                            and same_decision(selected,restored_play.decide(state,nonce)), 'Restored decision differs')
                    if candidate.get('shifted_bet_probability',0.) > 0.:
                        changed += 1
                        example = row,nonce,candidate,selected
                    total += 1
                    if total >= 16 and changed >= 3:
                        break
            if total >= 16 and changed >= 3:
                break
        require(example is not None and changed >= 3 and total >= 16, 'Missing changed bet-to-check cases')
        row,nonce,candidate,selected = example
        serve_restored(path,BACKEND,row,nonce,candidate)
        serve_restored(route,result['backend'],row,nonce,selected)
        checks[sid] = dict(real_river_decisions=total,changed_bet_probabilities=changed,cli_routes=2)
    return checks


def pack():
    files, fit, result = inputs()
    archives, full_id = first.dependencies()
    manifest = dict(checkpoint_mode=MODE, restore_dependencies=first.PARENTS, dependency_archive_order=list(first.ORDER),
                    first_stage_member=EMBEDDED, first_stage_sha256=FIRST_SHA, selected_backend=result['backend'],
                    files={name:file_meta(path) for name,path in sorted(files.items())})

    def verify(tree):
        reattach(tree,archives)
        inner = tree/'first/recovered'
        return dict(checked_bet=first.exercise(inner,read(inner/'candidate.json'),read(inner/'selection.json')),
                    bet_restraint=exercise(tree,fit,result))

    count, proofs = pack_and_restore(ARCHIVE,files,manifest,verify)
    ready = dict(kind='derived-policy-probe',checkpoint_mode=MODE,run=STUDY.name,parent_iteration=480,
                 parent_manifest_file_id=full_id,archive=str(ARCHIVE),**file_meta(ARCHIVE),restore_dependencies=first.PARENTS,
                 restoration_verified=True,fitting_complete=True,resumable_selfplay=False,new_selfplay_iterations=0,
                 external_backup=False,selected=result['selected'],selected_backend=result['backend'],
                 selection_sha256=digest(STUDY/'selection.json'),embedded_first_stage_sha256=FIRST_SHA,
                 decision_restoration=proofs,archive_members=count,archive_includes_final_evaluation_summary=True,
                 archive_includes_raw_hands=False)
    atomic_json(STUDY/'backup-ready.json',ready)
    return {k:ready[k] for k in ('bytes','sha256','decision_restoration')}


def ready_source():
    ready = read(STUDY/'backup-ready.json')
    require(ready['archive'] == str(ARCHIVE) and ready['checkpoint_mode'] == MODE and ready['restoration_verified']
            and ready['restore_dependencies'] == first.PARENTS and ready['embedded_first_stage_sha256'] == FIRST_SHA
            and ready['selection_sha256'] == digest(STUDY/'selection.json')
            and file_meta(ARCHIVE) == {k:ready[k] for k in ('bytes','sha256')}, 'Verified combined archive changed')
    return ready


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action',choices=('pack','restore','prepare','check','commit'))
    parser.add_argument('--owner')
    parser.add_argument('--archive',type=Path)
    parser.add_argument('--sha256')
    parser.add_argument('--destination',type=Path)
    parser.add_argument('--dependencies',type=Path,nargs=len(first.ORDER),help='Archives in dependency_archive_order')
    args = parser.parse_args()
    if args.action == 'pack':
        proof = pack()
    elif args.action == 'restore':
        if not all((args.archive,args.sha256,args.destination,args.dependencies)):
            parser.error('Supply the archive, checksum, dependency archives and empty destination')
        verify_files({args.archive:args.sha256})
        dst = args.destination.resolve()
        require(not dst.exists() or dst.is_dir() and not any(dst.iterdir()), 'Destination must be empty')
        manifest = first.parent.read_manifest(args.archive)
        require(manifest['checkpoint_mode'] == MODE and manifest['restore_dependencies'] == first.PARENTS
                and manifest['dependency_archive_order'] == list(first.ORDER)
                and manifest['first_stage_sha256'] == FIRST_SHA and manifest['first_stage_member'] == EMBEDDED,
                'Unexpected recovery manifest')
        restore_files(args.archive,dst,'recovery-manifest.json',lambda _:True,100*1024**2,manifest)
        proof = dict(selected_backend=reattach(dst,args.dependencies))
    elif args.action == 'prepare':
        used = sum(r['bytes']+r.get('manifest_bytes',0) for r in read(INDEX)['backups'] if not r.get('deleted_remote'))
        require(used + ready_source()['bytes'] <= DEFAULT_BUDGET, 'Archive exceeds the managed budget')
        proof = prepare(TARGET,ready_source)
    else:
        if not args.owner:
            parser.error('Supply the approved owner')
        proof = register(args.action,args.owner,TARGET,ready_source,plan_retention)
        if args.action == 'commit':
            ready = ready_source()
            proof.pop('restored_both_street_networks',None)
            for key in ('selected','selected_backend','embedded_first_stage_sha256','decision_restoration',
                        'archive_includes_final_evaluation_summary','archive_includes_raw_hands'):
                proof[key] = ready[key]
            for directory in (STUDY,REPORT):
                atomic_json(directory/'backup-verification.json',proof)
    print(json.dumps(proof,indent=2))


if __name__ == '__main__':
    main()
