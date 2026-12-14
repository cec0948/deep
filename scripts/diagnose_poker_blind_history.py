"""Fixed-weight sensitivity to shorter observation windows on the same test blocks."""
from concurrent.futures import ProcessPoolExecutor
import math
from pathlib import Path

from collect_poker_blind_history import REPORT, STUDY, PANELS, require
from controlled_poker_refit import read, utc, verify_files
from fullhouse_v3_common import atomic_json, digest
from poker_blind_history import profile, observation, adjustment
from score_poker_blind_history import frozen, effect
from train_poker_blind_history import blocks, public_history, receipts

WINDOWS = (36,48,72,96)


def check_cell(job):
    spec,sha,model,item = job
    changed = dict.fromkeys(WINDOWS,0)
    scores = {w:[] for w in WINDOWS}
    for block,_,records in blocks(spec,sha,item):
        full = public_history(block)
        for w in WINDOWS:
            counts = profile(dict(full,hands=full['hands'][-w:]))
            total = 0.
            for row,before,pay in records:
                x,allowed = observation(row['state'],counts)
                if not allowed:
                    continue
                after = adjustment(model,x,before)[0]
                total += float((after[:3]-before[:3])@pay)
                changed[w] += int(max(abs(after-before))>1.e-12)
            scores[w].append(total)
    return dict(group=item['group'],seed=item['seed'],windows={
        w:dict(changed=changed[w],**effect(scores[w])) for w in WINDOWS})


def summarize(cells,w):
    stats = [c['windows'][w] for c in cells]
    avg = sum(s['observed_contribution_bb_per_100'] for s in stats)/len(stats)
    half = 1.96*math.sqrt(sum(s['contribution_variance'] for s in stats))/len(stats)
    return dict(changed=sum(s['changed'] for s in stats),bb_per_100=avg,lower=avg-half,upper=avg+half)


def diagnose():
    sha = digest(STUDY/'design.json')
    spec,fit = frozen(sha)
    chosen = read(STUDY/'selection.json')
    verify_files({STUDY/'selection.json':read(STUDY/'play-ready.json')['selection_sha256']})
    model = read(STUDY/'models'/(fit['validation_winner']+'.json'))
    with ProcessPoolExecutor(max_workers=4) as pool:
        cells = list(pool.map(check_cell,[(spec,sha,model,i) for i in receipts(sha,'holdout')]))
    for c,original in zip(cells,chosen['cells'],strict=True):
        require(c['group']==original['group'] and c['seed']==original['seed']
                and c['windows'][36]['changed']==0 and all(math.isclose(v,original[k],abs_tol=1.e-12)
                for k,v in c['windows'][96].items()),'Window check differs from actual policy')
    groups = PANELS['holdout']
    result = dict(complete=True,utc=utc(),selection_sha256=digest(STUDY/'selection.json'),
                  diagnostic_sha256=digest(Path(__file__)),model_sha256=fit['model_sha256'],
                  use='Diagnostic only, same test blocks, no refit or reselection',windows={
                      w:dict(overall=summarize(cells,w),by_field={
                          g:summarize([c for c in cells if c['group']==g],w) for g in groups}) for w in WINDOWS})
    for folder in (STUDY,REPORT):
        atomic_json(folder/'window-diagnostic.json',result)
    return {w:v['overall'] for w,v in result['windows'].items()}


if __name__=='__main__':
    print(diagnose())
