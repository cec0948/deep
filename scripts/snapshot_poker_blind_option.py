"""Back up the blind-option fit, its evaluation, and references to the frozen parent."""
import argparse
import gzip
import json
import os
from pathlib import Path

from collect_poker_blind_option import (BB, NAME, PARENT_SHA, REPORT, SEEDS, STUDY,
                                       parent_path, require)
from controlled_poker_refit import read, verify_files
from evaluate_average_baseline import semantic_seed
from fullhouse_v3_common import ROOT, atomic_json, digest
from plan_poker_backup_retention import DEFAULT_BUDGET
from poker_blind_option import BACKEND, BlindOptionPolicy
from poker_preflop_specialist import file_ref
from poker_river_response import BACKEND as INCUMBENT, RiverResponsePolicy
from register_poker_fixed_preflop_backup import BackupTarget, INDEX, plan_retention, prepare, register
from score_poker_blind_option import assess, cli_fixture, frozen, model_path
from snapshot_poker_preflop_dose import file_meta, restore_files
from snapshot_poker_river_quarter import read_manifest
from snapshot_poker_river_value_step import same_decision, serve_restored
from snapshot_poker_scheduled_window import pack_and_restore
import snapshot_poker_river_response as parent

ARCHIVE = ROOT/'artifacts/exports'/(NAME+'-policy.tar.gz')
MODE = 'big-blind-option-v1'
TARGET = BackupTarget(STUDY,ARCHIVE,MODE)
ORDER = (PARENT_SHA,*parent.ORDER)
PARENTS = [*parent.PARENTS,dict(parent_backup_sha256=PARENT_SHA,scope='Selected December 14 river response')]


def dependencies():
    archives,full_id = parent.dependencies()
    matches = [v for v in read(INDEX)['backups'] if v['sha256']==PARENT_SHA and not v.get('deleted_remote')]
    require(len(matches)==1,'Expected one verified source model')
    row = matches[0]
    path = Path(row['local_archive'])
    require(row['status']=='complete' and row['selected']=='candidate' and row['checkpoint_mode']==parent.MODE
            and row['restore_dependencies']==parent.PARENTS and row['selected_backend']==INCUMBENT
            and all(row[k] is True for k in ('verified_remote_size','verified_owner_only','restoration_verified'))
            and file_meta(path)==dict(bytes=row['bytes'],sha256=PARENT_SHA),'Parent receipt does not match')
    return [path,*archives],full_id


def inputs():
    files = {k+'.json':STUDY/(k+'.json') for k in ('design','train-summary','holdout-summary',
             'train-audit','holdout-audit','candidate','selection','play-ready')}
    verify_files({REPORT/n:digest(p) for n,p in files.items()})
    sha = digest(files['design.json'])
    spec,fit = frozen(sha)
    result = read(files['selection.json'])
    play = read(files['play-ready.json'])
    require(result['design_sha256']==sha and spec['parent_backup_sha256']==PARENT_SHA
            and play['selection_sha256']==digest(files['selection.json'])
            and result['candidate_sha256']==digest(files['candidate.json'])
            and all(result[k]==v for k,v in assess(spec,fit,result['cells']).items())
            and result['complete'] and result['evaluation_complete'] and play['complete']
            and all(play[k]==result[k] for k in ('policy_sha256','selected','backend','evaluation_complete')),
            'Unverified decision or CLI path')
    for mode in fit['coefficients_sha256']:
        files[f'models/{mode}.json'] = STUDY/f'models/{mode}.json'
    for s in SEEDS:
        file = model_path(s)
        route = STUDY/f'play/seed-{s}/policy.json'
        require(route.resolve(strict=True)==(file if result['selected']=='candidate' else parent_path(s)).resolve()
                and digest(route)==play['policy_sha256'][str(s)],'Play changed')
        files[f'models/seed-{s}/source-policy.json'] = file
    scripts = ROOT/'scripts'
    verify_files({scripts/'score_poker_blind_option.py':result['scorer_sha256']})
    for n in ('collect_poker_blind_option.py','train_poker_blind_option.py','audit_poker_blind_option.py',
              'score_poker_blind_option.py','poker_blind_option.py','run_poker.py',Path(__file__).name):
        files['scripts/'+n] = scripts/n
    return files,fit,result


def reattach(tree, archives):
    verify_files(dict(zip(archives,ORDER,strict=True)))
    base = tree/'parent'
    manifest = read_manifest(archives[0])
    require(manifest['checkpoint_mode']==parent.MODE and manifest['dependency_archive_order']==list(parent.ORDER),
            'Unexpected parent')
    restore_files(archives[0],base,'recovery-manifest.json',lambda _: True,100*1024**2,manifest)
    require(parent.reattach(base,archives[1:])==INCUMBENT,'Wrong parent backend')
    fit,choice = read(tree/'candidate.json'),read(tree/'selection.json')
    chosen = choice['selected']=='candidate'
    require(choice['selected'] in ('candidate','parent') and choice['backend']==(BACKEND if chosen else INCUMBENT)
            and chosen==all(choice['gates'].values()),'Invalid restored decision')
    model = tree/'models'/(fit['validation_winner']+'.json')
    verify_files({model:fit['model_sha256']})
    for s in SEEDS:
        sub = f'seed-{s}'
        source = tree/'models'/sub/'source-policy.json'
        policy = read(source)
        ancestor = base/'models'/sub/'source-policy.json'
        require(policy['seed']==s and policy['model']['sha256']==fit['model_sha256'],'Wrong seed or model')
        verify_files({source:fit['policy_sha256'][str(s)],ancestor:policy['baseline']['sha256']})
        verify_files({source if chosen else ancestor:choice['policy_sha256'][str(s)]})
        prior = base/'play'/sub/'policy.json'
        restored = source.with_name('restored-policy.json')
        atomic_json(restored,dict(policy,baseline=file_ref(prior),model=file_ref(model)))
        route = tree/'play'/sub/'policy.json'
        route.parent.mkdir(parents=True)
        route.symlink_to(os.path.relpath(restored if chosen else prior,route.parent))
    return choice['backend']


def exercise(tree,choice):
    selected = BlindOptionPolicy if choice['selected']=='candidate' else RiverResponsePolicy
    proofs = {}
    for seed in SEEDS:
        sub = f'seed-{seed}'
        path = tree/'models'/sub/'restored-policy.json'
        route = tree/'play'/sub/'policy.json'
        original,restored = BlindOptionPolicy(model_path(seed)),BlindOptionPolicy(path)
        live,recovered = selected(STUDY/'play'/sub/'policy.json'),selected(route)
        changed = 0
        sample = None
        with gzip.open(STUDY/'holdout/public-fullhouse'/sub/'paired.jsonl.gz','rt') as rows:
            for i,row in enumerate(map(json.loads,rows),1):
                state = row['state']
                nonce = semantic_seed(row['card'],BB,state)
                new = original.decide(state,nonce)
                chosen = live.decide(state,nonce)
                require(same_decision(new,restored.decide(state,nonce))
                        and same_decision(chosen,recovered.decide(state,nonce)),'Restored decision differs')
                if new['distribution']!=row['distribution']:
                    sample = cli_fixture(row),nonce,new,chosen
                    changed += 1
                if i>=32 and changed>=3:
                    break
        require(i>=32 and changed>=3,'Insufficient restoration checks')
        fixture,nonce,new,chosen = sample
        serve_restored(path,BACKEND,fixture,nonce,new)
        serve_restored(route,choice['backend'],fixture,nonce,chosen)
        proofs[str(seed)] = dict(decisions=i,changed_distributions=changed,cli_routes=2)
    return proofs


def pack():
    files,fit,result = inputs()
    archives,full_id = dependencies()
    manifest = dict(checkpoint_mode=MODE,restore_dependencies=PARENTS,dependency_archive_order=list(ORDER),
                    selected_backend=result['backend'],files={n:file_meta(p) for n,p in sorted(files.items())})

    def verify(tree):
        require(reattach(tree,archives)==result['backend'],'Unexpected selected route')
        return exercise(tree,result)

    count,proofs = pack_and_restore(ARCHIVE,files,manifest,verify)
    ready = dict(kind='derived-policy-probe',checkpoint_mode=MODE,run=NAME,parent_iteration=480,
                 parent_manifest_file_id=full_id,archive=str(ARCHIVE),**file_meta(ARCHIVE),
                 restore_dependencies=PARENTS,restoration_verified=True,fitting_complete=True,
                 resumable_selfplay=False,new_selfplay_iterations=0,external_backup=False,
                 selected=result['selected'],selected_backend=result['backend'],
                 selection_sha256=digest(STUDY/'selection.json'),decision_restoration=proofs,archive_members=count,
                 archive_includes_final_evaluation_summary=True,archive_includes_raw_hands=False)
    atomic_json(STUDY/'backup-ready.json',ready)
    return {k:ready[k] for k in ('bytes','sha256','decision_restoration')}


def ready_source():
    ready = read(STUDY/'backup-ready.json')
    require(ready['archive']==str(ARCHIVE) and ready['checkpoint_mode']==MODE and ready['restoration_verified']
            and ready['restore_dependencies']==PARENTS and ready['selection_sha256']==digest(STUDY/'selection.json')
            and file_meta(ARCHIVE)=={k:ready[k] for k in ('bytes','sha256')},'Verified recovery changed')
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
        manifest = read_manifest(args.archive)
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
