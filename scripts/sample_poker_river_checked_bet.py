"""Generate paired checked-river counterfactuals on original engine deals."""
from collect_poker_river_calls import settled
from evaluate_average_baseline import _validate_reply, semantic_seed
from poker_river_checked_bet import CHECK, bet_action, bucket, eligible


def response(state, parent, opponent, deal, hero):
    policy = parent if state['seat_to_act'] == hero else opponent
    return _validate_reply(state, policy.decide(state, semantic_seed(deal, hero, state)))


def sample(engine, parent, opponent, deal, hero):
    """Reach one closing check on the parent. Keep hidden labels outside the observation."""
    state = engine.call(dict(op='reset', seed=deal, button=0))
    prefix, seen_holes = [], {}
    while not state['terminal']:
        if state['players'][hero]['is_folded'] or state['players'][hero]['stack'] == 0:
            return None
        actor = state['seat_to_act']
        seen_holes[actor] = state['your_cards']
        reply = response(state, parent, opponent, deal, hero)
        if actor == hero and eligible(state):
            break
        if actor == hero and reply['action']['kind'] == 'fold':
            return None
        move = dict(reply['action'], seat=actor)
        prefix.append(move)
        if len(prefix) > 512:
            raise ValueError('Unexpected length of pre-bet trajectory')
        state = engine.call(dict(op='step', action=move))
    else:
        return None

    villain = next(p['seat'] for p in state['players'] if not p['is_folded'] and p['seat'] != hero)
    if len(set(state['community_cards'] + state['your_cards'] + seen_holes[villain])) != 9:
        raise ValueError('Expected distinct board and live private cards')
    check_terminal = engine.call(dict(op='step', action=dict(CHECK, seat=hero)))
    check_chips = settled(check_terminal, hero)
    replay = engine.call(dict(op='reset', seed=deal, button=0))
    for move in prefix:
        replay = engine.call(dict(op='step', action=move))
    if replay != state:
        raise ValueError('Replayed root differs from original dealt hand')

    bet = bet_action(state)
    after = engine.call(dict(op='step', action=dict(bet, seat=hero)))
    if after['terminal'] or after['seat_to_act'] != villain:
        raise ValueError('Opponent must respond to the opening river bet')
    moves = []
    while not after['terminal']:
        actor = after['seat_to_act']
        if actor not in (hero, villain) or after['street'] != 'river':
            raise ValueError('Unexpected actor or street in heads-up river continuation')
        decision = response(after, parent, opponent, deal, hero)
        move = dict(decision['action'], seat=actor)
        moves.append(move)
        if len(moves) > 512:
            raise ValueError('Unexpected length of river bet continuation')
        after = engine.call(dict(op='step', action=move))
    bet_chips = settled(after, hero)
    distribution = reply['distribution']
    return dict(deal_seed=deal, hero=hero, opponent=villain, prefix=prefix, root_observation=state,
                opponent_cards=seen_holes[villain], parent_distribution=distribution, bucket=bucket(state),
                check_probability=sum(x['probability'] for x in distribution if x['action'] == CHECK),
                bet_action=bet, check_utility_chips=check_chips, bet_utility_chips=bet_chips,
                bet_minus_check_chips=bet_chips-check_chips, bet_continuation=moves,
                check_terminal_utilities=check_terminal['utilities'], bet_terminal_utilities=after['utilities'])
