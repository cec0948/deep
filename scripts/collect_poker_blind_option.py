"""Collect paired check/raise rollouts after limps in six-handed 100 BB poker."""
import argparse
from contextlib import closing
import gzip
import json
from pathlib import Path

from controlled_poker_refit import read, utc, verify_files
from evaluate_average_baseline import semantic_seed, _validate_reply
from fullhouse_runtime import BRIDGE, SOURCE, Bridge, Fullhouse
from fullhouse_v3_common import ROOT, PYTHON, atomic_json, digest
from poker_reference_opponents import ReferenceOpponent, checked_action
from poker_river_response import RiverResponsePolicy
from poker_river_runtime import legal_menu
from poker_solverlike_opponent import SolverLikeOpponent
from run_poker_preflop_confirmation import run_jobs

NAME = 'blind-option-20261214'
REL = Path('preflop-followup/480-v1')/NAME
STUDY, REPORT = ROOT/'artifacts'/REL, ROOT/'reports'/REL
PRIOR = STUDY.with_name('river-response-20261214')
PARENT_SHA = 'ea5559019237748de6b8abd299d0c420bbf4a8ff10cf3d8f70491822fc86918f'
SEEDS = (342, 343, 344)
BB = 2
# Fixed numbers of original deals including walks and raises. Dealer 0, BB 2.
PANELS = {'train': {'self':12000, 'self-tight':6000, 'self-pressure':10000},
          'holdout': {'public-fullhouse':24000, 'tight-value':4000,
                      'public-solverlike':15000, 'public-pressure':18000}}


def require(flag, msg):
    if not flag:
        raise ValueError(msg)


def parent_path(seed):
    return PRIOR/f'play/seed-{seed}/policy.json'


def register():
    play = read(PRIOR/'play-ready.json')
    back = read(PRIOR/'backup-verification.json')
    require(play['complete'] and play['backend']=='river-response' and play['selected']=='candidate'
            and play['evaluation_complete'] and play['selection_sha256']==digest(PRIOR/'selection.json')
            and back['sha256']==PARENT_SHA and back['restoration_verified']
            and back['verified_remote_size'] and back['verified_owner_only'], 'Invalid prior model')
    verify_files({parent_path(s):play['policy_sha256'][str(s)] for s in SEEDS})
    scripts = ['collect_poker_blind_option.py','poker_river_response.py','poker_river_runtime.py',
               'poker_river_value_step.py','poker_river_call_diverse.py','poker_river_call_learning.py',
               'poker_river_dominance.py','poker_flop_repair.py','poker_preflop_specialist.py',
               'evaluate_average_baseline.py','fullhouse_runtime.py','fullhouse_v4_runtime.py',
               'poker_reference_opponents.py','poker_solverlike_opponent.py']
    sources = [BRIDGE, SOURCE/'data/deep_cfr_model.npz', SOURCE/'bots/adversarial/solver_like.py',
               SOURCE/'bot/features.py', SOURCE/'bot/deep_cfr_lookup.py', PRIOR/'play-ready.json',
               PRIOR/'backup-verification.json', *(ROOT/'scripts'/name for name in scripts)]
    start, ranges = 2_320_000_000, {}
    for part, groups in PANELS.items():
        ranges[part] = {}
        for group, size in groups.items():
            ranges[part][group] = {}
            for seed in SEEDS:
                ranges[part][group][str(seed)] = [start, start+size]
                start += 100000
    spec = dict(study=NAME, registered_utc=utc(), seeds=list(SEEDS), parent_backup_sha256=PARENT_SHA,
                parent_policies=play['policy_sha256'], sources={str(p.relative_to(ROOT)):digest(p) for p in sources},
                ranges=ranges, button=0, hero=2, mixed_secondary_seats=[0,4],
                actions=['check','half_pot_raise','pot_raise'], all_in_mass_unchanged=True,
                fit=dict(training_fraction=.75, targets='final BB minus same-deal check BB, no clipping',
                         candidates=['linear','interactions'], l2=[.025,.05], max_move=.35,
                         min_margin_bb=.15, full_margin_bb=1.5, field_seed_weight='equal',
                         selection='higher validation BB per eligible decision, first on ties',
                         require_positive_validation=True),
                adoption=dict(primary=['public-fullhouse','tight-value'], mixed=['public-solverlike','public-pressure'],
                              primary_lower_95_bb_per_decision_above=0, primary_dealt_bb_per_100_above=0,
                              mixed_dealt_bb_per_100_at_least=0, four_field_dealt_bb_per_100_above=0),
                denominator='per 100 all-seat hands = sum of paired BB changes / original BB deals * 100 / 6',
                independent_unit='original deal, disjoint across fields and fixed seeds',
                solverlike_only='No limps facing the big blind, so no eligible decision')
    STUDY.mkdir(parents=True,exist_ok=False)
    REPORT.mkdir(parents=True,exist_ok=False)
    for folder in (STUDY,REPORT):
        atomic_json(folder/'design.json',spec)
    return digest(STUDY/'design.json')


def verified(sha):
    verify_files({folder/'design.json':sha for folder in (STUDY,REPORT)})
    spec = read(STUDY/'design.json')
    verify_files({ROOT/p:d for p,d in spec['sources'].items()})
    verify_files({parent_path(s):spec['parent_policies'][str(s)] for s in SEEDS})
    bounds = sorted(pair for panel in spec['ranges'].values() for group in panel.values() for pair in group.values())
    require(len(bounds)==21 and all(x<y for x,y in bounds) and all(a[1]<=b[0] for a,b in zip(bounds,bounds[1:])),
            'Overlapping or missing card ranges')
    return spec


def lineup(group, seed):
    hero = RiverResponsePolicy(parent_path(seed))
    default = hero if group.startswith('self') else (
        ReferenceOpponent('tight-value') if group=='tight-value' else Fullhouse())
    secondary = default
    if group.endswith('-pressure'):
        secondary = ReferenceOpponent('pressure')
    elif group=='self-tight':
        secondary = ReferenceOpponent('tight-value')
    elif group=='public-solverlike':
        secondary = SolverLikeOpponent()
    return [hero if seat==BB else secondary if seat in (0,4) else default for seat in range(6)]


def act(table, s, card):
    seat = s['seat_to_act']
    reply = table[seat].decide(s,semantic_seed(card,BB,s))
    if isinstance(table[seat],ReferenceOpponent):
        reply.setdefault('ok',True)
    _validate_reply(s,reply)
    return dict(checked_action(s,reply['action']),seat=seat)


def step(engine, action):
    return engine.call(dict(op='step',action=action))


def opening(engine, table, card):
    state = engine.call(dict(op='reset',seed=card,button=0))
    prefix = []
    for seat in (3,4,5,0,1):
        require(not state['terminal'] and state['seat_to_act']==seat,'First orbit out of order')
        move = act(table,state,card)
        if move['kind']=='raise':
            return None, 'raised'
        prefix.append(move)
        state = step(engine,move)
    if state['terminal']:
        require(all(m['kind']=='fold' for m in prefix),'Unexpected terminal hand')
        return None, 'walk'
    require(state['street']=='preflop' and state['seat_to_act']==BB and state['can_check']
            and any(m['kind']=='call' for m in prefix),'Not a blind option')
    return state, prefix


def replay(engine, card, moves):
    state = engine.call(dict(op='reset',seed=card,button=0))
    for move in moves:
        state = step(engine,move)
    return state


def alternatives(state):
    menu = list(legal_menu(state).values())
    require(len(menu)==4 and menu[0]['kind']=='check' and menu[-1]['to']==10000,'Unexpected blind menu')
    return menu[:3]


def rollout(engine, table, card, action):
    moves = [dict(action,seat=BB)]
    state = step(engine,moves[0])
    while not state['terminal']:
        require(len(moves)<512,'Unexpected hand length')
        move = act(table,state,card)
        moves.append(move)
        state = step(engine,move)
    u = state['utilities']
    require(len(u)==6 and sum(u)==0 and all(type(v) is int and -10000<=v<=50000 for v in u),'Invalid settlement')
    return dict(moves=moves,utilities=u)


def collect(sha, part, group, seed):
    spec = verified(sha)
    start,stop = spec['ranges'][part][group][str(seed)]
    require(stop-start == PANELS[part][group],'Deal count differs from plan')
    table = lineup(group,seed)
    folder = STUDY/part/group/f'seed-{seed}'
    folder.mkdir(parents=True,exist_ok=False)
    ledger = folder/'paired.jsonl.gz'
    counts = dict(walk=0,raised=0,limped=0)
    with closing(Bridge()) as engine, gzip.open(ledger,'xt') as out:
        for card in range(start,stop):
            if (card-start)%500==0:
                atomic_json(folder/'progress.json',dict(utc=utc(),scanned=card-start,**counts))
            state,prefix = opening(engine,table,card)
            if state is None:
                counts[prefix] += 1
                continue
            counts['limped'] += 1
            parent = _validate_reply(state,table[BB].decide(state,semantic_seed(card,BB,state)))
            paths = []
            for i,action in enumerate(alternatives(state)):
                if i:
                    require(replay(engine,card,prefix)==state,'Root replay differs')
                paths.append(rollout(engine,table,card,action))
            row = dict(card=card,prefix=prefix,state=state,distribution=parent['distribution'],paths=paths)
            out.write(json.dumps(row,separators=(',',':'),allow_nan=False)+'\n')
    require(sum(counts.values())==stop-start and counts['limped']>0,'Invalid hand accounting')
    proof = dict(complete=True,utc=utc(),design_sha256=sha,part=part,group=group,seed=seed,first_card=start,
                 scanned=stop-start,ledger_sha256=digest(ledger),terminal_paths=3*counts['limped'],**counts)
    atomic_json(folder/'receipt.json',proof)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('phase',choices=['register',*PANELS])
    parser.add_argument('--sha')
    parser.add_argument('--cell',nargs=2)
    args = parser.parse_args()
    part = args.phase
    if part=='register':
        print(register())
        return
    if args.cell:
        collect(args.sha,part,args.cell[0],int(args.cell[1]))
        return
    verified(args.sha)
    if part=='holdout':
        fit = read(STUDY/'candidate.json')
        require(fit['design_sha256']==args.sha and fit['complete'],'Freeze training before holdout')
    cmds = {f'{g}-{s}':[str(PYTHON),str(Path(__file__).resolve()),part,'--sha',args.sha,'--cell',g,str(s)]
            for g in PANELS[part] for s in SEEDS}
    with (STUDY/f'{part}.lock').open('x'):
        run_jobs(STUDY, cmds, 4, part)
    verified(args.sha)
    cells = [read(STUDY/part/g/f'seed-{s}'/'receipt.json') for g in PANELS[part] for s in SEEDS]
    result = dict(complete=True,completed_utc=utc(),cells=cells,design_sha256=args.sha)
    for folder in (STUDY,REPORT):
        atomic_json(folder/f'{part}-summary.json',result)


if __name__=='__main__':
    main()
