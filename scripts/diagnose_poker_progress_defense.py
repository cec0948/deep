"""Describe preflop Big Blind exposure before the hero acts, without tuning the policy."""
import gzip
import json
from pathlib import Path

from benchmark_poker_progress import REPORT, SEEDS, STUDY
from controlled_poker_refit import read, verify_files
from evaluate_average_baseline import interval
from fullhouse_v3_common import atomic_json, digest

BB = 2
ACTIONS = ('fold', 'call', 'raise')
STRATA = ('walk', 'limped', 'one_raise_alone', 'one_raise_multiway', 'multiple_raises')


def exposure(prefix):
    if [m['seat'] for m in prefix] != [3, 4, 5, 0, 1]:
        raise ValueError('Unexpected order before the big blind')
    raises = sum(m['kind'] == 'raise' for m in prefix)
    if not raises:
        return 'limped' if any(m['kind'] == 'call' for m in prefix) else 'walk'
    if raises > 1:
        return 'multiple_raises'
    return 'one_raise_multiway' if any(m['kind'] == 'call' for m in prefix) else 'one_raise_alone'


def responses(name):
    return ('check','raise') if name == 'limped' else ACTIONS


def analyze(confirm):
    sub = 'public-confirmation' if confirm else '.'
    src, dst = STUDY/sub, REPORT/sub
    design = read(src/'design.json')
    result = read(src/'summary.json')
    seats = read(dst/'seat-diagnostics.json')
    verify_files({src/'design.json':result['design_sha256'], src/'summary.json':seats['source']['benchmark_sha256']})
    if not result['complete'] or design['button'] != 0 or design['training_seeds'] != list(SEEDS):
        raise ValueError('Unexpected study design')
    key = 'first_card' if confirm else 'first_deal'
    base = 'dec01' if confirm else 'selected'
    buckets = {name:[] for name in STRATA}
    seen = set()
    for proof in result['raw_receipts']:
        raw = src/str(proof[key])/'outcomes.jsonl.gz'
        verify_files({raw:proof['raw_sha256']})
        with gzip.open(raw, 'rt') as stream:
            for row in map(json.loads, stream):
                if row['hero'] != BB or row.get('field','public-fullhouse') != 'public-fullhouse':
                    continue
                if row['card'] in seen:
                    raise ValueError('Repeated original deal')
                seen.add(row['card'])
                prefix = row['paths'][0]['moves'][:5]
                group = exposure(prefix)
                seeds = {}
                for path in row['paths']:
                    if path['moves'][:5] != prefix or sum(path['utilities']):
                        raise ValueError('Opponent history or settlement differs')
                    for seed in SEEDS:
                        if f'{base}-{seed}' not in path['policies']:
                            continue
                        if seed in seeds:
                            raise ValueError('Duplicate training seed')
                        reward = path['utilities'][BB]
                        action = None
                        if group != 'walk':
                            move = path['moves'][5]
                            action = move['kind']
                            if (move['seat'] != BB or action not in responses(group)
                                    or (action == 'fold' and reward != -100)):
                                raise ValueError('Unexpected blind response or fold return')
                        seeds[seed] = (reward,action)
                if set(seeds) != set(SEEDS):
                    raise ValueError('Incomplete deal')
                buckets[group].append(list(seeds.values()))
    if seen != set(range(design[key], design[key]+design['original_card_blocks'])):
        raise ValueError('Missing card block')
    stats = {}
    for name, rows in buckets.items():
        scores = [sum(r for r,_ in hand)/len(hand) for hand in rows]
        item = dict(blocks=len(rows), score_bb_per_100=interval(scores) if len(rows)>1 else None)
        if rows and name != 'walk':
            item['action_counts'] = {a:sum(action == a for hand in rows for _,action in hand) for a in responses(name)}
        if rows and name not in ('walk','limped'):
            item['vs_immediate_fold_bb_per_100'] = interval([s+100 for s in scores]) if len(rows)>1 else None
        stats[name] = item
    all_scores = [sum(r for r,_ in hand)/len(hand) for rows in buckets.values() for hand in rows]
    if abs(interval(all_scores)['mean'] - seats['seats']['BB']['dec01']['mean']) > 1e-9:
        raise ValueError('Original seat score differs')
    report = dict(diagnostic_only=True, affects_selection=False, original_blocks=len(seen),
                  field='public-fullhouse', policy='dec01', groups=stats,
                  source_sha256=digest(src/'summary.json'), script_sha256=digest(Path(__file__)),
                  notes='Exposures defined before first BB decision. All subsequent play included. '
                        'Fold costs 1 BB when facing a raise. Intervals use original cards, counts include '
                        'three fixed policies. Exploratory, no multiple-comparison correction.')
    for folder in (src,dst):
        atomic_json(folder/'defense-diagnostics.json',report)


if __name__ == '__main__':
    for panel in (False,True):
        analyze(panel)
