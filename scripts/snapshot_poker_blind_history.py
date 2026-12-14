"""Back up the blind-history fit, its evaluation, and references to the frozen parent."""
import argparse
import json
import os
from pathlib import Path

from collect_poker_blind_history import (PARENT_SHA, REPORT, SEEDS, STUDY,
                                       parent_path, require)
import confirm_poker_blind_guard as guard
from score_poker_blind_guard import verified_selection
from controlled_poker_refit import read, verify_files
from fullhouse_v3_common import ROOT, atomic_json, digest
from plan_poker_backup_retention import DEFAULT_BUDGET
from poker_blind_history import BACKEND, BlindHistoryPolicy
from poker_preflop_specialist import file_ref
from poker_river_response import BACKEND as INCUMBENT, RiverResponsePolicy
from register_poker_fixed_preflop_backup import BackupTarget, INDEX, plan_retention, prepare, register
from score_poker_blind_history import assess, cli_check, cli_fixture, examples, frozen, model_path
from snapshot_poker_preflop_dose import file_meta, restore_files
from snapshot_poker_river_quarter import read_manifest
from snapshot_poker_river_value_step import same_decision, serve_restored
from snapshot_poker_scheduled_window import pack_and_restore
import snapshot_poker_river_response as parent

ARCHIVE = ROOT/'artifacts/exports'/(guard.NAME+'-policy.tar.gz')
MODE = 'big-blind-history-and-guard-v1'
TARGET = BackupTarget(guard.STUDY,ARCHIVE,MODE)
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


def training_files():
    files = {k+'.json':STUDY/(k+'.json') for k in ('design','train-summary','holdout-summary',
             'train-audit','holdout-audit','candidate','selection','play-ready','window-diagnostic')}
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
    verify_files({scripts/'score_poker_blind_history.py':result['scorer_sha256']})
    diagnostic = read(files['window-diagnostic.json'])
    require(diagnostic['complete'] and diagnostic['selection_sha256']==play['selection_sha256']
            and diagnostic['diagnostic_sha256']==digest(scripts/'diagnose_poker_blind_history.py'),'Invalid diagnostic')
    for n in ('collect_poker_blind_history.py','train_poker_blind_history.py','audit_poker_blind_history.py',
              'score_poker_blind_history.py','poker_blind_history.py','run_poker.py',
              'poker_blind_option.py','collect_poker_blind_option.py','diagnose_poker_blind_history.py',Path(__file__).name):
        files['scripts/'+n] = scripts/n
    return files


def inputs():
    files = {k+'.json':guard.STUDY/(k+'.json') for k in ('design','summary','selection','play-ready')}
    verify_files({guard.REPORT/n:digest(p) for n,p in files.items()})
    spec,result = verified_selection(digest(files['design.json']))
    play = read(files['play-ready.json'])
    require(spec['source_parent_sha256']==PARENT_SHA and play['complete']
            and play['selection_sha256']==digest(files['selection.json'])
            and all(play[k]==result[k] for k in ('policy_sha256','selected','backend','evaluation_complete')),
            'Unverified confirmation')
    files['models/guard.json'] = guard.STUDY/'models/guard.json'
    for s in SEEDS:
        path = guard.model_path(s)
        route = guard.STUDY/f'play/seed-{s}/policy.json'
        require(route.resolve(strict=True)==(path if result['selected']=='candidate' else parent_path(s)).resolve()
                and digest(route)==play['policy_sha256'][str(s)],'Confirmation path changed')
        files[f'models/seed-{s}/source-policy.json'] = path
    for name,path in training_files().items():
        files[name if name.startswith('scripts/') else 'initial/'+name] = path
    for n in ('confirm_poker_blind_guard.py','score_poker_blind_guard.py'):
        files['scripts/'+n] = ROOT/'scripts'/n
    return files,result


def reattach(tree, archives):
    verify_files(dict(zip(archives,ORDER,strict=True)))
    base = tree/'parent'
    manifest = read_manifest(archives[0])
    require(manifest['checkpoint_mode']==parent.MODE and manifest['dependency_archive_order']==list(parent.ORDER),
            'Unexpected parent')
    restore_files(archives[0],base,'recovery-manifest.json',lambda _: True,100*1024**2,manifest)
    require(parent.reattach(base,archives[1:])==INCUMBENT,'Wrong parent backend')
    first = tree/'initial'
    fit = read(first/'candidate.json')
    attach_model(first,base,fit,fit['validation_winner'])
    spec = read(tree/'design.json')
    verify_files({first/'models/pooled.json':spec['source_pooled_sha256']})
    require(read(tree/'models/guard.json')==guard.guarded(read(first/'models/pooled.json')),
            'Restored gated coefficients differ')
    return attach_model(tree,base,spec,'guard')


def attach_model(tree,base,fit,mode):
    choice = read(tree/'selection.json')
    chosen = choice['selected']=='candidate'
    require(choice['selected'] in ('candidate','parent') and choice['backend']==(BACKEND if chosen else INCUMBENT)
            and chosen==all(choice['gates'].values()),'Invalid restored decision')
    model = tree/'models'/(mode+'.json')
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


def exercise(tree,choice,study,policy_path):
    selected = BlindHistoryPolicy if choice['selected']=='candidate' else RiverResponsePolicy
    proofs = {}
    for seed in SEEDS:
        sub = f'seed-{seed}'
        path = tree/'models'/sub/'restored-policy.json'
        route = tree/'play'/sub/'policy.json'
        original,restored = BlindHistoryPolicy(policy_path(seed)),BlindHistoryPolicy(path)
        live,recovered = selected(study/'play'/sub/'policy.json'),selected(route)
        changed = 0
        sample = None
        for i,(row,past,counts,nonce) in enumerate(examples(seed),1):
            state = row['state']
            new = original.decide(state,nonce,counts)
            cold = original.parent.decide(state,nonce)
            args = (state,nonce,counts) if choice['selected']=='candidate' else (state,nonce)
            require(same_decision(new,restored.decide(state,nonce,counts))
                    and same_decision(cold,restored.decide(state,nonce))
                    and same_decision(live.decide(*args),recovered.decide(*args)),'Restored decision differs')
            if new['distribution']!=row['distribution']:
                sample = row,past,nonce,new,cold
                changed += 1
            if i>=32 and changed>=3:
                break
        require(i>=32 and changed>=3,'Insufficient restoration checks')
        row,past,nonce,new,cold = sample
        cli_check(path,row,past,nonce,new,cold)
        if choice['selected']=='candidate':
            cli_check(route,row,past,nonce,new,cold)
        else:
            serve_restored(route,INCUMBENT,cli_fixture(row),nonce,cold)
        proofs[str(seed)] = dict(decisions=i,changed_distributions=changed,cli_routes=2)
    return proofs


def pack():
    files,result = inputs()
    archives,full_id = dependencies()
    manifest = dict(checkpoint_mode=MODE,restore_dependencies=PARENTS,dependency_archive_order=list(ORDER),
                    selected_backend=result['backend'],files={n:file_meta(p) for n,p in sorted(files.items())})

    def verify(tree):
        require(reattach(tree,archives)==result['backend'],'Unexpected selected route')
        original = exercise(tree/'initial',read(tree/'initial/selection.json'),STUDY,model_path)
        confirmed = exercise(tree,result,guard.STUDY,guard.model_path)
        return dict(initial=original,confirmation=confirmed)

    count,proofs = pack_and_restore(ARCHIVE,files,manifest,verify)
    ready = dict(kind='derived-policy-probe',checkpoint_mode=MODE,run=guard.NAME,parent_iteration=480,
                 parent_manifest_file_id=full_id,archive=str(ARCHIVE),**file_meta(ARCHIVE),
                 restore_dependencies=PARENTS,restoration_verified=True,fitting_complete=True,
                 resumable_selfplay=False,new_selfplay_iterations=0,external_backup=False,
                 selected=result['selected'],selected_backend=result['backend'],
                 selection_sha256=digest(guard.STUDY/'selection.json'),decision_restoration=proofs,archive_members=count,
                 archive_includes_final_evaluation_summary=True,archive_includes_raw_hands=False)
    atomic_json(guard.STUDY/'backup-ready.json',ready)
    return {k:ready[k] for k in ('bytes','sha256','decision_restoration')}


def ready_source():
    ready = read(guard.STUDY/'backup-ready.json')
    require(ready['archive']==str(ARCHIVE) and ready['checkpoint_mode']==MODE and ready['restoration_verified']
            and ready['restore_dependencies']==PARENTS and ready['selection_sha256']==digest(guard.STUDY/'selection.json')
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
            for directory in (guard.STUDY, guard.REPORT):
                atomic_json(directory/'backup-verification.json', proof)
    print(json.dumps(proof, indent=2))


if __name__ == '__main__':
    main()
