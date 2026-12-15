"""Port of bench/engines/moon-attacker.js (Bruno Tourwé, MIT; see
third_party/hearts_bench_ports/README.md). Tries for the moon on every deal until someone
else takes a point, then plays as the rules bot."""
from .cards import suit_of, rank_of, is_point
from . import rules_bot


def choose_pass(view):
    hand = view["hand"]

    def length(s):
        return sum(1 for c in hand if c[-1] == s)

    def score(c):
        return (-5 if c[-1] == "H" else 0) - rank_of(c) * 2 - length(c[-1])

    ordered = sorted(hand, key=lambda c: -score(c))  # stable, like Array.sort
    return {"cards": ordered[:3], "note": "attack"}


def _high(cards):
    return rules_bot.highest(cards)


def _low(cards):
    return rules_bot.lowest(cards)


def decide(view):
    if view["phase"] == "pass":
        return choose_pass(view)
    legal = view["legal"]
    if len(legal) == 1:
        return {"card": legal[0], "note": "forced"}
    table = rules_bot.Table(view)
    me = view["seat"]
    cards = view["trick"]["cards"]
    dead = any(p > 0 for s, p in enumerate(table.captured) if s != me)
    if not dead and any(is_point(c) for c in cards):
        lead = cards[0][-1]
        top = max(rank_of(t) for t in cards if t[-1] == lead)
        if not any(c[-1] == lead and rank_of(c) > top for c in legal):
            dead = True
    if dead:
        return rules_bot.decide(view)

    if not cards:
        bosses = [c for c in legal if table.higher_out(c) == 0]
        return {"card": _high(bosses if bosses else legal), "note": "attack-lead"}
    lead = cards[0][-1]
    following = [c for c in legal if c[-1] == lead]
    if following:
        top = max(rank_of(c) for c in cards if c[-1] == lead)
        over = [c for c in following if rank_of(c) > top]
        return {"card": _high(over) if over else _low(following), "note": "attack-follow"}
    clean = [c for c in legal if not is_point(c)]
    return {"card": _low(clean if clean else legal), "note": "attack-discard"}
