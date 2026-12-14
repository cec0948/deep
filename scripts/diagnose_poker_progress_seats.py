"""Fullhouse-only descriptive seat decomposition on separate card panels."""
import argparse
import gzip
import json

import numpy as np

from benchmark_poker_progress import REPORT, SEEDS, STUDY
from controlled_poker_refit import read, utc, verify_files
from evaluate_average_baseline import interval
from fullhouse_v3_common import atomic_json, digest

POSITIONS = ('BTN','SB','BB','UTG','HJ','CO')


def analyze(private, public, confirm, final):
    design = read(private/'design.json')
    summary = read(private/'summary.json')
    verify_files({private/'design.json':summary['design_sha256'],
                  public/'summary.json':digest(private/'summary.json')})
    if not summary['complete'] or design['button']!=0 or design['training_seeds']!=list(SEEDS):
        raise ValueError('Wrong source for seat decomposition')
    start = design['first_card' if confirm else 'first_deal']
    count = design['original_card_blocks']
    key = 'dec01' if confirm else 'selected'
    first_key = 'first_card' if confirm else 'first_deal'
    matrix = np.full((count,6,len(SEEDS),2),np.nan)
    for proof in summary['raw_receipts']:
        raw = private/str(proof[first_key])/'outcomes.jsonl.gz'
        verify_files({raw:proof['raw_sha256']})
        with gzip.open(raw,'rt') as stream:
            for row in map(json.loads,stream):
                if row.get('field','public-fullhouse')!='public-fullhouse':
                    continue
                i, seat = row['card']-start, row['hero']
                if not 0<=i<count or not np.isnan(matrix[i,seat]).all():
                    raise ValueError('Repeated or wrong card')
                payouts = {}
                for path in row['paths']:
                    if sum(path['utilities']) or set(path['policies']) & payouts.keys():
                        raise ValueError('Incorrect terminal record')
                    payouts.update({name:path['utilities'][seat] for name in path['policies']})
                for n, seed in enumerate(SEEDS):
                    matrix[i,seat,n] = [payouts[f'after120-{seed}'],payouts[f'{key}-{seed}']]
    if not np.isfinite(matrix).all():
        raise ValueError('Missing positions')
    check = matrix.mean(axis=(0,1,2))
    expected = summary['pooled'] if confirm else summary['by_field']['public-fullhouse']['absolute']
    if not np.allclose(check,[expected['after120']['mean'],expected[key]['mean']],rtol=0,atol=1e-9):
        raise ValueError('Aggregate differs from full tournament result')
    source = dict(benchmark_sha256=digest(private/'summary.json'), evaluator_sha256=digest(__file__))
    if final:
        extension = read(private/'final-play.json')
        source['final_play_sha256'] = digest(private/'final-play.json')
        if not extension['complete']:
            raise ValueError('Unfinished published policy')
        if extension['backend']=='river-response':
            seen = set()
            for proof in extension['raw_receipts']:
                raw = private/str(proof[first_key])/'final-changes.json'
                verify_files({raw:proof['changes_sha256']})
                for row in read(raw):
                    if row.get('field','public-fullhouse')!='public-fullhouse':
                        continue
                    i, seat = row['card']-start, row['hero']
                    n = SEEDS.index(int(row['policy'].split('-')[1]))
                    if not 0<=i<count or (i,seat,n) in seen:
                        raise ValueError('Repeated alternative or invalid deal')
                    seen.add((i,seat,n))
                    matrix[i,seat,n,1] = row['utilities' if confirm else 'new_utilities'][seat]
            expected_final = extension if confirm else extension['by_field']['public-fullhouse']
            if abs(matrix[:,:,:,1].mean()-expected_final['absolute']['mean'])>1e-9:
                raise ValueError('Final aggregate does not match')
        elif extension['backend']!='river-value-step':
            raise ValueError('Unknown play policy')
    label = 'final_play' if final else 'dec01'
    def stats(values):
        baseline, current = values.T
        return {'after120':interval(baseline.tolist()),label:interval(current.tolist()),
                label+'_minus_after120':interval((current-baseline).tolist())}
    result = dict(complete=True, completed_utc=utc(), field='public-fullhouse', original_card_blocks=count,
                  units='BB/100 at each seat', source=source, diagnostic_only=True, affects_selection=False,
                  interpretation='Average all fixed training seeds within each card and position. Nominal 95% '
                                 'intervals, no multiplicity adjustment. Positions include the cost of blinds.',
                  seats={name:stats(matrix[:,i].mean(axis=1)) for i,name in enumerate(POSITIONS)},
                  seats_combined=stats(matrix.mean(axis=(1,2))))
    for folder in (private,public):
        atomic_json(folder/('final-seat-diagnostics.json' if final else 'seat-diagnostics.json'),result)
    for position, row in result['seats'].items():
        print(position, {name:[round(value[key],2) for key in ('mean','lower','upper')]
                         for name,value in row.items()})


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--confirm',action='store_true')
    p.add_argument('--final',action='store_true')
    args = p.parse_args()
    relative = 'public-confirmation' if args.confirm else '.'
    analyze(STUDY/relative,REPORT/relative,args.confirm,args.final)
