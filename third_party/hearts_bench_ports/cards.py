"""Port of bench/lib/cards.js, facts.js (view-only parts), seeds.js and
view.js's seed (Bruno Tourwé, MIT; see third_party/hearts_bench_ports/README.md)."""
import hashlib
import json

RANKS = ["2", "3", "4", "5", "6", "7", "8", "9", "10", "J", "Q", "K", "A"]
SUITS = ["C", "D", "S", "H"]
QS = "QS"
ALL = [r + s for s in SUITS for r in RANKS]
ORDER = {c: i for i, c in enumerate(ALL)}
_RANK = {r: i for i, r in enumerate(RANKS)}


def suit_of(code):
    return code[-1]


def rank_of(code):
    return _RANK.get(code[:-1], -1)


def is_point(code):
    return code == QS or code[-1] == "H"


def points_of(code):
    return 13 if code == QS else (1 if code[-1] == "H" else 0)


def sort_cards(codes):
    return sorted(codes, key=ORDER.__getitem__)


def trick_winner_offset(cards):
    lead = cards[0][-1]
    best = 0
    for i, c in enumerate(cards):
        if c[-1] == lead and rank_of(c) > rank_of(cards[best]):
            best = i
    return best


# --- seeds.js ---------------------------------------------------------------

def derive(*parts):
    """sha-256 of the parts joined by '|', first 32 hex chars. JS template
    stringification of the parts: ints as decimal, strings as is."""
    text = "|".join(_js_str(p) for p in parts)
    return hashlib.sha256(text.encode("utf-8")).hexdigest()[:32]


def _js_str(p):
    if isinstance(p, bool):
        return "true" if p else "false"
    if p is None:
        return "null"
    return str(p)


def seed_of_view(view_without_seed):
    """view.js seedOfView: derive("seat-seed", JSON.stringify(view)). The
    dict's key order must be the referee's (buildView)."""
    return derive("seat-seed", json.dumps(view_without_seed, separators=(",", ":"),
                                          ensure_ascii=False))


# --- facts.js (view-only parts) ---------------------------------------------

def played_cards(view):
    played = set()
    for t in view["tricks"]:
        played.update(t["cards"])
    played.update(view["trick"]["cards"])
    return played


def hard_facts(view):
    excluded = [set(), set(), set(), set()]
    counts = [13, 13, 13, 13]
    state = {"broken": False}

    def exclude(seat, test):
        ex = excluded[seat]
        for c in ALL:
            if test(c):
                ex.add(c)

    def read_trick(trick, index):
        cards = trick["cards"]
        lead = cards[0][-1] if cards else None
        for offset, card in enumerate(cards):
            seat = (trick["leader"] + offset) % 4
            counts[seat] -= 1
            if offset == 0:
                if card[-1] == "H" and not state["broken"]:
                    exclude(seat, lambda c: c[-1] != "H")
            else:
                if card[-1] != lead:
                    exclude(seat, lambda c: c[-1] == lead)
                if index == 0 and is_point(card):
                    exclude(seat, lambda c: not is_point(c))
            if card[-1] == "H":
                state["broken"] = True

    for i, t in enumerate(view["tricks"]):
        read_trick(t, i)
    read_trick(view["trick"], len(view["tricks"]))
    return excluded, counts


def known_placements(view, played):
    known = {}
    if view.get("passed") and view["phase"] == "play":
        for c in view["passed"]:
            if c not in played:
                known[c] = view["passTarget"]
    return known
