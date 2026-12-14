"""Continue two showdown estimators using only the registered training split, then select once."""
import argparse
import gzip
import json
import os
from pathlib import Path
import tempfile

import numpy as np

from audit_poker_river_call_learning import payouts
from collect_poker_river_response import ARCHIVED, PRIOR, REPORT, SEEDS, STUDY, design
from controlled_poker_refit import read, utc, verify_files
from fit_poker_diverse_river_calls import continue_fit
from fullhouse_v3_common import atomic_json, digest
from poker_preflop_specialist import file_ref
from poker_river_call_learning import eligible, features
from poker_river_response import FORMAT, RiverResponsePolicy, logits
from poker_river_value_step import RiverValueStepPolicy


def observations(folder, seen, count, source_sha, first_card, limit):
    proof = read(folder/'collection-complete.json')
    raw = folder/'positions.jsonl.gz'
    verify_files({raw:proof['position_ledger_sha256']})
    if (not proof['complete'] or proof['split'] != 'train' or proof['design_sha256'] != source_sha
            or proof['first_card'] != first_card or proof['positions'] != count
            or proof.get('native_settlements',proof.get('forced_terminal_actions')) != 2*count
            or proof['group'] != folder.parent.name or folder.name != f"seed-{proof['seed']}"):
        raise ValueError('Invalid river training input')
    previous = first_card-1
    rows = []
    with gzip.open(raw,'rt') as stream:
        for row in map(json.loads,stream):
            state, card = row['root_observation'], row['deal_seed']
            if (not previous < card < limit or card in seen or row['split'] != 'train'
                    or row['group'] != proof['group'] or row['seed'] != proof['seed']
                    or row['hero'] != (card-first_card)%6 or row['hero'] != state['seat_to_act']
                    or not eligible(state)):
                raise ValueError('Training card, actor or cell mismatch')
            previous = card
            seen.add(card)
            share = payouts(row)
            rows.append((features(state), share, state['pot']+state['amount_owed']))
    if (previous != proof['last_card'] or previous-first_card+1 != proof['attempted_deals']
            or len(rows) != count):
        raise ValueError('Incomplete training ledger')
    return rows


def data(spec, sha):
    seen = set()
    old, new, validation = [], [], []
    for rel, pins in read(ARCHIVED)['training_ledgers'].items():
        raw = STUDY.parent/rel
        folder = raw.parent
        if folder.parent.parent.name != 'train':
            raise ValueError('Only archived training data can be reused')
        original = folder.parents[2]/'design.json'
        verify_files({raw:pins['ledger_sha256'],folder/'collection-complete.json':pins['receipt_sha256'],
                      original:pins['design_sha256']})
        panel = read(original)['collection']['train']
        group = folder.parent.name
        sid = str(read(folder/'collection-complete.json')['seed'])
        if 'by_group' in panel:
            info = panel['by_group'][group][sid]
            bounds = info['start'],info['limit']
        else:
            bounds = panel['ranges'][group][sid]
        old.append(observations(folder,seen,256,pins['design_sha256'],*bounds))
    panel = spec['collection']['train']
    cut = spec['fit']['new_fit_rows_per_cell']
    for group, cells in panel['ranges'].items():
        for sid,bounds in cells.items():
            folder = STUDY/'train'/group/f'seed-{sid}'
            proof = read(folder/'collection-complete.json')
            if (proof['parent_policy_sha256'] != spec['parent_policy_sha256'][sid]
                    or proof['opponent_sha256'] != spec['opponents']['train'][group][sid]):
                raise ValueError('Fresh training source changed')
            rows = observations(folder,seen,panel['positions_per_cell'][group],sha,*bounds)
            new.append(rows[:cut])
            validation.extend(rows[cut:])
    if (len(old) != 15 or len(new) != 9 or len(validation) != 576 or len(seen) != 5280
            or max(seen) >= min(lo for cells in spec['collection']['holdout']['ranges'].values()
                                for lo,_ in cells.values())):
        raise ValueError('Incomplete or overlapping splits')
    return old, new, validation


def weights(old, new, mode):
    blocks = []
    for population in (old,new):
        for cell in population:
            raw = np.sqrt([row[2] for row in cell]) if mode == 'sqrt_pot' else np.ones(len(cell))
            blocks.append(.5 * raw/raw.sum()/len(population))
    return np.concatenate(blocks)


def log_loss(calibration, x, y):
    score = logits(calibration,x)
    loss = np.logaddexp(0.,score)-y*score
    if not np.isfinite(loss).all():
        raise ValueError('Invalid validation probabilities')
    return float(loss.mean())


def freeze(model, refs):
    target = STUDY/'models'
    with tempfile.TemporaryDirectory(dir=STUDY) as tmp:
        staged = Path(tmp)/'models'
        staged.mkdir()
        atomic_json(staged/'model.json',model)
        checksum = digest(staged/'model.json')
        for sid, ref in refs.items():
            folder = staged/f'seed-{sid}'
            folder.mkdir()
            baseline = dict(path=os.path.relpath(ref['path'],target/folder.name),sha256=ref['sha256'])
            atomic_json(folder/'policy.json',dict(format=FORMAT,seed=int(sid),baseline=baseline,
                        model=dict(path='../model.json',sha256=checksum)))
        os.rename(staged,target)
    models = {str(s):file_ref(target/f'seed-{s}'/'policy.json') for s in SEEDS}
    for ref in models.values():
        if RiverResponsePolicy(ref['path']).model != model:
            raise ValueError('Reloaded policy differs from validation winner')
    return file_ref(target/'model.json'), models


def fit(sha):
    spec = design(sha)
    cfg = spec['fit']
    refs = read(PRIOR/'selection.json')['policies']
    verify_files({ref['path']:spec['parent_policy_sha256'][sid] for sid,ref in refs.items()})
    estimators = [RiverValueStepPolicy(ref['path']).parent.model for ref in refs.values()]
    base = estimators[0]
    if any(m != base for m in estimators) or cfg['candidates'] != ['uniform','sqrt_pot']:
        raise ValueError('Wrong starting estimator or candidate list')
    old,new,valid = data(spec,sha)
    x,y,_ = map(np.asarray,zip(*(row for cell in old+new for row in cell)))
    vx,vy,_ = map(np.asarray,zip(*valid))
    models, scores = {}, {}
    for name in cfg['candidates']:
        calibration, metrics = continue_fit(base,x,y,weights(old,new,name))
        scores[name] = dict(validation_log_loss=log_loss(calibration,vx,vy),optimizer=metrics)
        models[name] = calibration
    winner = min(scores,key=lambda k:scores[k]['validation_log_loss'])
    model = dict(format=FORMAT,parent_model_sha256=spec['parent_model_sha256'],
                 fraction=cfg['fraction'],threshold=cfg['threshold'],calibration=models[winner])
    frozen, policies = freeze(model,refs)
    scripts = [Path(__file__),Path(__file__).with_name('poker_river_response.py')]
    record = dict(complete=True, frozen_utc=utc(),design_sha256=sha,
                  parent_model_sha256=spec['parent_model_sha256'],training_positions=len(y),
                  reused_positions=cfg['archive_rows'],fresh_training_positions=len(y)-cfg['archive_rows'],
                  validation_positions=len(vy),new_selfplay_iterations=0,
                  validation_winner=winner, candidates=scores,parent_validation_log_loss=log_loss(base,vx,vy),
                  model_sha256=frozen['sha256'],policy_sha256={sid:p['sha256'] for sid,p in policies.items()},
                  sources={p.name:digest(p) for p in scripts},train_summary_sha256=digest(STUDY/'train-summary.json'))
    atomic_json(REPORT/'candidate.json',record)
    atomic_json(STUDY/'candidate.json',dict(record,model=frozen,policies=policies))
    return record


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('design_sha')
    args = parser.parse_args()
    with (STUDY/'fit.lock').open('x'):
        print(json.dumps(fit(args.design_sha)))
