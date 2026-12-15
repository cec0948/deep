"""Six seats, equal 100 BB stacks. Only the acting player's cards enter policy calls."""

from collections import Counter
import numpy as np
from training import game as g
from bot.features import encode_state_dict
from home_shared import abstract_indices, action_key, legal_menu, validate_request
from home_policy import backbone

CARDS = tuple(r + s for s in "cdhs" for r in "23456789TJQKA")
STREETS = ("preflop", "flop", "turn", "river")


def blinds(button):
    return [
        dict(action="small_blind", seat=(button + 1) % 6, amount=50),
        dict(action="big_blind", seat=(button + 2) % 6, amount=100),
    ]


def public(state, deck, holes, log):
    if state[g.S_TERMINAL]:
        raise ValueError("Hand already finished")
    seat = int(state[g.S_TOACT])
    players = [
        dict(
            seat=i,
            stack=int(state[g.S_STACKS + i]),
            bet_this_street=int(state[g.S_BETS + i]),
            is_folded=bool(state[g.S_FOLDED + i]),
            is_all_in=bool(state[g.S_ALLIN + i]),
        )
        for i in range(6)
    ]
    me = players[seat]
    current = int(state[g.S_CURBET])
    owed = current - me["bet_this_street"]
    high = me["stack"] + me["bet_this_street"]
    low = min(high, current + max(100, int(state[g.S_LAST_FULL_RAISE]))) if high > current else None
    return dict(
        action_log=log,
        amount_owed=owed,
        can_check=owed == 0,
        players=players,
        terminal=False,
        street=STREETS[state[g.S_STREET]],
        seat_to_act=seat,
        dealer=int(state[g.S_DEALER]),
        community_cards=[CARDS[x] for x in deck[12 : state[g.S_DECKIDX]]],
        your_cards=[CARDS[x] for x in holes[seat]],
        pot=int(state[g.S_POT]),
        current_bet=current,
        your_bet_this_street=me["bet_this_street"],
        your_stack=me["stack"],
        min_raise_to=low,
        raise_bounds=[low, high] if low is not None else None,
    )


def advance(state, deck, holes, view, move):
    seat = view["seat_to_act"]
    kind = move["kind"]
    if kind == "raise":
        bounds = view["raise_bounds"]
        if not bounds or not bounds[0] <= move["to"] <= bounds[1]:
            raise ValueError("Illegal raise size")
        amount, code = move["to"], g.BET_50
    elif kind == ("check" if view["can_check"] else "call"):
        amount, code = view["amount_owed"], g.CHECK_CALL
    elif kind == "fold" and not view["can_check"]:
        amount, code = 0, g.FOLD
    else:
        raise ValueError("Illegal action")
    street = state[g.S_STREET]
    g.step(state, deck, holes, code, raise_to=move.get("to"))
    log = view["action_log"] + [dict(action=kind, amount=amount, seat=seat)]
    if state[g.S_STREET] != street:
        log.append(dict(action="deal"))
    return log


def replay(request):
    validate_request(request)
    hero, button = request["hero"], request["button"]
    board = request.get("board", [])
    known = request["hole"] + board
    if any(c not in CARDS for c in known) or len(set(known)) != len(known):
        raise ValueError("Invalid or duplicate cards")
    state, deck, holes = g.new_hand(6, button, np.random.default_rng(0))
    # Placeholder cards are never exposed or used to choose an action.
    indices = [CARDS.index(c) for c in known]
    fixed = dict(zip([2 * hero, 2 * hero + 1, *range(12, 12 + len(board))], indices, strict=True))
    rest = iter(i for i in range(52) if i not in indices)
    deck[:] = [fixed[i] if i in fixed else next(rest) for i in range(52)]
    holes[:] = deck[:12].reshape(6, 2)
    log = blinds(button)
    for move in request.get("actions", []):
        view = public(state, deck, holes, log)
        if move["seat"] != view["seat_to_act"]:
            raise ValueError("Wrong acting seat")
        log = advance(state, deck, holes, view, move)
    view = public(state, deck, holes, log)
    if view["seat_to_act"] != hero or view["community_cards"] != board:
        raise ValueError("Wrong hero or board length for action history")
    return view


def collect(policy, buffers, rng, iteration, traversals):
    """External sampling with the deployed distribution at *every* seat, including the traverser."""
    seat = (iteration - 1) % 6
    buf = buffers[seat]
    before = buf.total_seen
    xs, ys = [], []
    sources = Counter()
    tables = backbone(policy).lookup._equity_tables

    def walk(state, log):
        if state[g.S_TERMINAL]:
            if state[g.S_PAYOFFS : g.S_PAYOFFS + 6].sum() != 0:
                raise ValueError("Chips not conserved")
            return float(state[g.S_PAYOFFS + seat])
        view = public(state, deck, holes, log)
        reply = policy.decide(view, 0)
        sources[reply["policy_source"]] += 1
        dist = reply["distribution"]
        if state[g.S_TOACT] != seat:
            draw = rng.random()
            for row in dist:
                draw -= row["probability"]
                if draw <= 0:
                    break
            history = advance(state, deck, holes, view, row["action"])
            return walk(state, history)

        x, mask = encode_state_dict(view, tables)
        menu = list(legal_menu(view).values())
        indices = abstract_indices(view, menu)
        probs = {action_key(r["action"]): r["probability"] for r in dist}
        weights = np.array([probs.get(action_key(a), 0.0) for a in menu])
        if not np.isclose(weights.sum(), 1.0) or (weights < 0).any():
            raise ValueError("Bad corrected action probabilities")
        # Merged sizes are a single branch. A repair can put mass outside the
        # raw network mask. Include it in EV, but never fit an invalid head.
        branches = {indices[i] for i in np.flatnonzero(mask)} | set(np.flatnonzero(weights))
        if None in branches:
            raise ValueError("Legal mask and menu disagree")
        values = np.zeros(len(menu))
        for j in sorted(branches):
            child = state.copy()
            history = advance(child, deck, holes, view, menu[j])
            values[j] = walk(child, history)
        mean = float(weights @ values)
        target = np.zeros(5, dtype=np.float32)
        for i in np.flatnonzero(mask):
            target[i] = (values[indices[i]] - mean) / 100.0
        xs.append(x)
        ys.append(target)
        return mean

    for _ in range(traversals):
        dealer = int(rng.integers(6))
        state, deck, holes = g.new_hand(6, dealer, rng)
        walk(state, blinds(dealer))
    if not xs or not np.isfinite(xs).all() or not np.isfinite(ys).all():
        raise ValueError("Missing or invalid traversal data")
    buf.add_batch(np.asarray(xs, dtype=np.float32), np.asarray(ys, dtype=np.float32), iteration)
    if buf.total_seen - before != len(xs) or len(buf) != 100_000:
        raise ValueError("Replay size mismatch")
    return dict(
        traverser=seat,
        new_rows=len(xs),
        policy_decisions=dict(sources),
        retained_new_rows=int((buf.iterations == iteration).sum()),
    )
