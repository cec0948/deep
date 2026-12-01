"""Freeze the fixed-step hypothesis and a separate, prospective population comparison."""
import os
from pathlib import Path

from collect_poker_river_quarter import LEARNED_STUDY, PRIOR, REPORT, STUDY, opponent_for
from controlled_poker_refit import read, utc, verify_files
from fullhouse_runtime import BRIDGE
from fullhouse_v3_common import ROOT, atomic_json, digest
from poker_preflop_specialist import file_ref
from poker_river_value_step import BINS, RiverValueStepPolicy

GROUPS = ('public-fullhouse', 'solverlike', 'fullhouse-river-pressure', 'solverlike-river-tight-value', 'pressure')
SEEDS = (342, 343, 344)


def register():
    selected = read(PRIOR / 'selection.json')
    learned = read(LEARNED_STUDY / 'candidate.json')
    closure = read(LEARNED_STUDY / 'selection.json')
    if not (selected['backend'] == 'river-call-continuation' and selected['selected'] == 'candidate'
            and learned['complete'] and closure['selected'] == 'parent'
            and learned['model_sha256'] == '7a0f72e2eaeb41e52f37cf89013766d25f9504c13ce4ff9dcb1fdc54191bd4ca'):
        raise ValueError('Selected parent or learned comparison changed')
    for record in (selected, learned):
        verify_files({v['path']: v['sha256'] for v in record['policies'].values()})
    verify_files({learned['model']['path']: learned['model_sha256']})
    ranges = {}
    card = 2160000000
    for group in GROUPS:
        ranges[group] = {}
        for seed in SEEDS:
            ranges[group][str(seed)] = [card, card + 250000]
            card += 250000
    scripts = ['register_poker_river_quarter.py', 'collect_poker_river_quarter.py',
               'collect_poker_river_calls.py', 'evaluate_poker_river_value_step_coverage.py',
               'poker_river_value_step.py', 'poker_river_call_diverse.py', 'poker_river_call_learning.py',
               'poker_river_dominance.py', 'collect_poker_river_call_continuation.py',
               'poker_reference_opponents.py', 'poker_solverlike_opponent.py']
    spec = dict(
        study=STUDY.name, registered_utc=utc(), seeds=list(SEEDS),
        hypothesis='A fixed quarter of remaining opposite passive mass, conditional on the selected'
                   ' river model edge, improves play across declared fields on independent cards.',
        source='Fixed before collecting any confirmation payoffs, following the diagnostic comparison'
               ' from the separate four-bin fit. The prior fit retains its incomplete stress gate.',
        fractions={key: .25 for key in BINS}, new_fits=0, new_selfplay_iterations=0,
        parent_selection_sha256=digest(PRIOR/'selection.json'), parent_model_sha256=selected['model_sha256'],
        parent_policy_sha256=selected['policy_sha256'], learned_candidate_sha256=digest(LEARNED_STUDY/'candidate.json'),
        learned_policy_sha256=learned['policy_sha256'], learned_model_sha256=learned['model_sha256'],
        first_stage_selection_sha256=digest(LEARNED_STUDY/'selection.json'),
        collection_source_sha256={name: digest(ROOT/'scripts'/name) for name in scripts},
        native_engine_sha256=digest(BRIDGE), opponents={g: opponent_for(g, SEEDS[0])[1] for g in GROUPS},
        holdout=dict(ranges=ranges, conditional_positions_per_seed=dict(zip(GROUPS[:4], (192,192,128,128))),
                     pressure_deals_per_seed=100000, unit='disjoint original dealt hand',
                     pressure_seats='Reproducibly randomized uniform hero seat independent of cards',
                     before_river='Full table follows each indicated strategy on the specified streets'),
        adoption=dict(primary_fields=list(GROUPS[:2]), mixed_fields=list(GROUPS[2:4]), pressure_field='pressure',
                      primary_lower_95_bb_per_decision_above=0, primary_dealt_bb_per_100_above=0,
                      mixed_equal_field_dealt_bb_per_100_at_least=0, four_field_dealt_bb_per_100_above=0,
                      pressure_max_upper_loss_bb_per_100=1., pressure_family_alpha=.05, pressure_seed_count=3,
                      worst_case_bb_per_eligible=150.,
                      pressure_bound='Mean of per-seed one-sided Clopper-Pearson upper reach bounds,'
                                     ' using alpha .05/3. Multiply by 100 hands and maximum absolute'
                                     ' payoff change 150 BB (600 BB table chips times .25 passive mass).',
                      learned_comparison='Diagnostic only; original 11/27 selected policy is the deployment comparator.',
                      failed_gate='Keep the previous selected policy. No second candidate or retuning on these deals.'))
    STUDY.mkdir(parents=True, exist_ok=False)
    REPORT.mkdir(parents=True, exist_ok=False)
    for folder in (STUDY, REPORT):
        atomic_json(folder/'design.json', spec)
    model = dict(read(learned['model']['path']), fractions=spec['fractions'])
    model_path = STUDY/'models/model.json'
    model_path.parent.mkdir()
    atomic_json(model_path, model)
    model_ref = file_ref(model_path)
    policies = {}
    for sid, ref in selected['policies'].items():
        path = model_path.parent / f'seed-{sid}' / 'policy.json'
        path.parent.mkdir()
        atomic_json(path, dict(format=model['format'], seed=int(sid),
                               baseline=dict(path=os.path.relpath(ref['path'],path.parent), sha256=ref['sha256']),
                               model=dict(path='../model.json', sha256=model_ref['sha256'])))
        if RiverValueStepPolicy(path).fractions != spec['fractions']:
            raise ValueError('Runtime fractions differ from design')
        policies[sid] = file_ref(path)
    record = dict(complete=True, frozen_utc=utc(), design_sha256=digest(STUDY/'design.json'),
                  model_sha256=model_ref['sha256'], policy_sha256={s:r['sha256'] for s,r in policies.items()},
                  fractions=model['fractions'], fixed_configuration=True, new_fits=0)
    atomic_json(REPORT/'candidate.json', record)
    atomic_json(STUDY/'candidate.json', dict(record, model=model_ref, policies=policies))
    print(record['design_sha256'])


if __name__ == '__main__':
    register()
