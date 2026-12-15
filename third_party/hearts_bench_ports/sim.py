"""Port of bench/lib/hearts-sim.js (Bruno Tourwé, MIT; see
third_party/hearts_bench_ports/README.md): belief, the light simulator, and the rules-bot
rollout policy that search-bot plays every seat with."""
from .cards import ALL, ORDER, QS, is_point, points_of, trick_winner_offset
from .cards import played_cards, hard_facts, known_placements
from . import rules_bot


def belief(view):
    played = played_cards(view)
    mine = set(view["hand"])
    excluded, counts = hard_facts(view)
    known = known_placements(view, played)
    seats = [s for s in range(4) if s != view["seat"]]
    fixed = {s: [] for s in seats}
    room = {s: counts[s] for s in seats}
    for card, seat in known.items():
        fixed[seat].append(card)
        room[seat] -= 1
        if room[seat] < 0:
            raise ValueError(f"no world fits this view (seat {seat} holds too few cards)")
    cards = [{"card": c, "seats": [s for s in seats if c not in excluded[s]]}
             for c in ALL if c not in played and c not in mine and c not in known]
    return {"seats": seats, "room": room, "cards": cards, "fixed": fixed}


class State:
    __slots__ = ("root", "hands", "tricks", "trick", "hearts_broken", "taken", "hearts", "queen")


def _collect(seat, cards, taken, hearts, queen):
    for c in cards:
        taken[seat] += points_of(c)
        if c[-1] == "H":
            hearts[seat] += 1
        if c == QS:
            queen[seat] = True


def start_state(view, world):
    st = State()
    st.root = view
    st.hands = [list(view["hand"]) if s == view["seat"] else sorted(world[s], key=ORDER.__getitem__)
                for s in range(4)]
    taken = [0, 0, 0, 0]
    hearts = [0, 0, 0, 0]
    queen = [False, False, False, False]
    for t in view["tricks"]:
        _collect(t["winner"], t["cards"], taken, hearts, queen)
    st.tricks = list(view["tricks"])
    st.trick = {"leader": view["trick"]["leader"], "cards": list(view["trick"]["cards"])}
    st.hearts_broken = view["heartsBroken"]
    st.taken = taken
    st.hearts = hearts
    st.queen = queen
    return st


def to_play(st):
    return (st.trick["leader"] + len(st.trick["cards"])) % 4


def done(st):
    return len(st.tricks) == 13 or (any(st.queen) and sum(st.hearts) == 13)


def legal(st):
    hand = st.hands[to_play(st)]
    first = len(st.tricks) == 0
    cards = st.trick["cards"]
    if not cards:
        if first:
            return ["2C"] if "2C" in hand else []
        if st.hearts_broken:
            return list(hand)
        off = [c for c in hand if c[-1] != "H"]
        return off if off else list(hand)
    lead = cards[0][-1]
    follow = [c for c in hand if c[-1] == lead]
    out = follow if follow else list(hand)
    if first:
        clean = [c for c in out if not is_point(c)]
        if clean:
            out = clean
    return out


def apply(st, card):
    seat = to_play(st)
    hand = st.hands[seat]
    hand.remove(card)
    if card[-1] == "H":
        st.hearts_broken = True
    st.trick["cards"].append(card)
    if len(st.trick["cards"]) == 4:
        tc = st.trick["cards"]
        winner = (st.trick["leader"] + trick_winner_offset(tc)) % 4
        st.tricks.append({"leader": st.trick["leader"], "cards": tc, "winner": winner})
        _collect(winner, tc, st.taken, st.hearts, st.queen)
        st.trick = {"leader": winner, "cards": []}


def copy(st):
    n = State()
    n.root = st.root
    n.hands = [list(h) for h in st.hands]
    n.tricks = list(st.tricks)
    n.trick = {"leader": st.trick["leader"], "cards": list(st.trick["cards"])}
    n.hearts_broken = st.hearts_broken
    n.taken = list(st.taken)
    n.hearts = list(st.hearts)
    n.queen = list(st.queen)
    return n


def score(st):
    for s in range(4):
        if st.hearts[s] == 13 and st.queen[s]:
            return [0 if x == s else 26 for x in range(4)]
    return list(st.taken)


def seat_view(st, legal_cards):
    seat = to_play(st)
    root = st.root
    own = seat == root["seat"]
    return {
        "phase": "play",
        "seat": seat,
        "dealer": root["dealer"],
        "hand": st.hands[seat],
        "legal": legal_cards,
        "passDirection": root["passDirection"],
        "passTarget": root["passTarget"] if own else None,
        "passed": root["passed"] if own else None,
        "receivedFrom": root["receivedFrom"] if own else None,
        "received": root["received"] if own else None,
        "tricks": st.tricks,
        "trick": st.trick,
        "heartsBroken": st.hearts_broken,
        "scores": root["scores"],
        "target": root["target"],
    }


def policy(st):
    options = legal(st)
    if len(options) == 1:
        return options[0]
    return rules_bot.decide(seat_view(st, options))["card"]


def rollout(st):
    while not done(st):
        apply(st, policy(st))
    return score(st)
