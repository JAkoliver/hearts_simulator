"""Port of bench/engines/rules-bot.js (Bruno Tourwé, MIT; see
third_party/hearts_bench_ports/README.md). A card counter with about twenty named rules,
working only from the seat's view. No randomness and no search.

Every list keeps the original's order, and every "best" pick keeps the
original's tie rule (Array.reduce keeps the earlier card on a tie).
"""
from .cards import ALL, QS, SUITS, suit_of, rank_of, is_point, points_of
from .cards import played_cards, hard_facts, known_placements

AS = "AS"
KS = "KS"
_QH = rank_of("QH")
_QS = rank_of(QS)


class Table:
    __slots__ = ("view", "played", "mine", "unseen", "excluded", "known", "captured",
                 "point_tricks", "by_suit", "queen_live", "_unseen_in")

    def __init__(self, view):
        self.view = view
        played = played_cards(view)
        self.played = played
        mine = set(view["hand"])
        self.mine = mine
        self.unseen = [c for c in ALL if c not in played and c not in mine]
        self.excluded, _ = hard_facts(view)
        self.known = known_placements(view, played)
        captured = [0, 0, 0, 0]
        point_tricks = [0, 0, 0, 0]
        for t in view["tricks"]:
            value = sum(points_of(c) for c in t["cards"])
            if value:
                captured[t["winner"]] += value
                point_tricks[t["winner"]] += 1
        self.captured = captured
        self.point_tricks = point_tricks
        by_suit = {"C": [], "D": [], "S": [], "H": []}
        for c in view["hand"]:
            by_suit[c[-1]].append(c)
        self.by_suit = by_suit
        self.queen_live = QS not in played
        self._unseen_in = {s: [c for c in self.unseen if c[-1] == s] for s in SUITS}

    def unseen_in(self, suit):
        return self._unseen_in[suit]

    def higher_out(self, card):
        r = rank_of(card)
        return sum(1 for c in self._unseen_in[card[-1]] if rank_of(c) > r)

    def lower_out(self, card):
        r = rank_of(card)
        return sum(1 for c in self._unseen_in[card[-1]] if rank_of(c) < r)

    def seat_void(self, seat, suit):
        u = self._unseen_in[suit]
        ex = self.excluded[seat]
        return len(u) > 0 and all(c in ex for c in u)


def read_table(view):
    return Table(view)


def highest(cards):
    best = cards[0]
    for c in cards[1:]:
        if rank_of(c) > rank_of(best):
            best = c
    return best


def lowest(cards):
    best = cards[0]
    for c in cards[1:]:
        if rank_of(c) < rank_of(best):
            best = c
    return best


def _first_max(cards, score):
    best = cards[0]
    bs = score(best)
    for c in cards[1:]:
        s = score(c)
        if s > bs:
            best, bs = c, s
    return best


def _first_min(cards, score):
    best = cards[0]
    bs = score(best)
    for c in cards[1:]:
        s = score(c)
        if s < bs:
            best, bs = c, s
    return best


def losers(table, hand):
    count = 0
    for suit in SUITS:
        cards = sorted((c for c in hand if c[-1] == suit), key=rank_of, reverse=True)
        out = len(table.unseen_in(suit))
        for i, card in enumerate(cards):
            above = table.higher_out(card)
            others = max(0, out - i * 3)
            if above > i and others > 0:
                count += 1
    return count


def can_win_trick(table):
    view = table.view
    cards = view["trick"]["cards"]
    if not cards:
        return True
    lead = cards[0][-1]
    top = max(rank_of(c) for c in cards if c[-1] == lead)
    return any(c[-1] == lead and rank_of(c) > top for c in view["legal"])


def shooting(table):
    view = table.view
    me = view["seat"]
    captured = table.captured
    if any(p > 0 for s, p in enumerate(captured) if s != me):
        return False
    if any(is_point(c) for c in view["trick"]["cards"]) and not can_win_trick(table):
        return False
    hearts_out = len(table.unseen_in("H"))
    boss_hearts = sum(1 for c in table.by_suit["H"] if table.higher_out(c) == 0)
    lost = losers(table, view["hand"])
    if captured[me] >= 13 and lost <= 1:
        return True
    return lost <= 1 and (hearts_out == 0 or boss_hearts >= 2) and len(table.by_suit["H"]) >= 4


def moon_threat(table):
    view = table.view
    captured = table.captured
    point_tricks = table.point_tricks
    won = [0, 0, 0, 0]
    led_high_heart = [False, False, False, False]
    for t in view["tricks"]:
        won[t["winner"]] += 1
        c0 = t["cards"][0]
        if c0[-1] == "H" and rank_of(c0) >= _QH:
            led_high_heart[t["leader"]] = True
    open_ = view["trick"]["cards"]
    if open_ and open_[0][-1] == "H" and rank_of(open_[0]) >= _QH:
        led_high_heart[view["trick"]["leader"]] = True
    for s in range(4):
        if s == view["seat"]:
            continue
        if not all(o == s or p == 0 for o, p in enumerate(captured)):
            continue
        if ((captured[s] >= 5 and point_tricks[s] >= 2) or (captured[s] >= 13 and won[s] >= 3)
                or (captured[s] >= 1 and won[s] >= 4) or (led_high_heart[s] and won[s] >= 2)):
            return s
    return None


# --- Passing ----------------------------------------------------------------

def pass_danger(card, hand, direction):
    suit = card[-1]
    rank = rank_of(card)
    in_suit = [c for c in hand if c[-1] == suit]
    if suit == "S":
        guards = sum(1 for c in in_suit if rank_of(c) < _QS)
        if card == QS:
            if guards >= 3:
                return 10
            if direction == "left":
                return 30 if guards == 2 else 72
            return 88 if direction == "across" else 95
        if card == AS or card == KS:
            if guards >= 3:
                return 22
            return 60 if QS in hand else 88 - guards * 8
        return rank
    if suit == "H":
        low = sum(1 for c in in_suit if rank_of(c) <= 5)
        base = 70 + rank if rank >= 11 else (42 + rank if rank >= 8 else rank)
        return base - 22 if low >= 3 else base
    return rank * 3.2 + (22 if len(in_suit) <= 2 else (12 if len(in_suit) == 3 else 0))


def choose_pass(view):
    hand = list(view["hand"])
    full = view["hand"]
    moon_hand = (sum(1 for c in full if c[-1] == "H") >= 6
                 and sum(1 for c in full if c[-1] == "H" and rank_of(c) >= 10) >= 3
                 and sum(1 for c in full if rank_of(c) >= 11) >= 6)
    direction = view["passDirection"]
    picks = []
    for _ in range(3):
        if moon_hand:
            def score(c):
                return -100 if rank_of(c) >= 9 else 12 - rank_of(c)
        else:
            def score(c, hand=hand):
                return pass_danger(c, hand, direction)
        best = _first_max(hand, score)
        picks.append(best)
        hand.remove(best)
    return {"cards": picks, "note": "P7" if moon_hand else "P1-6"}


# --- Leading ----------------------------------------------------------------

def choose_lead(table, shoot, threat):
    view = table.view
    legal = view["legal"]
    queen_live = table.queen_live
    mine = table.mine
    by_suit = table.by_suit

    if shoot:
        bosses = [c for c in legal if table.higher_out(c) == 0]
        if bosses:
            non_hearts = [c for c in bosses if c[-1] != "H"]
            hearts = [c for c in bosses if c[-1] == "H"]
            return {"card": highest(hearts) if hearts else highest(non_hearts), "note": "L1"}
        return {"card": highest(legal), "note": "L1"}

    if threat is not None:
        hearts = [c for c in legal if c[-1] == "H"]
        if hearts:
            boss = [c for c in hearts if table.higher_out(c) == 0]
            if boss:
                return {"card": lowest(boss), "note": "L2"}
            if table.higher_out(highest(hearts)) <= 1:
                return {"card": highest(hearts), "note": "L8"}

    if queen_live and QS not in mine and AS not in mine and KS not in mine:
        under = [c for c in legal if c[-1] == "S"]
        if under:
            return {"card": highest(under), "note": "L3"}

    seat = view["seat"]

    def cost(card):
        suit = card[-1]
        out = table.unseen_in(suit)
        above = table.higher_out(card)
        below = table.lower_out(card)
        if len(out) == 0:
            p_win = 1
        elif above == 0:
            p_win = 1
        else:
            q = (below + 1) / (len(out) + 1)
            p_win = q * q
        voids_out = 0
        for s in range(4):
            if s != seat and table.seat_void(s, suit):
                voids_out += 1
        thin = 2 - len(out) / 2 if len(out) < 3 else 0
        dump = 1 + (voids_out + thin) * (6 if queen_live else 3)
        c = p_win * dump + rank_of(card) / 100
        if suit == "S":
            if queen_live and rank_of(card) > _QS:
                c += 20
            if card == QS:
                c += 30
            if QS in mine and rank_of(card) < _QS:
                c += 3
        if suit == "H":
            c += 0.6 + rank_of(card) / 12
        if suit != "H" and len(by_suit[suit]) == 1:
            c -= 0.25
        return c

    return {"card": _first_min(legal, cost), "note": "L4-7"}


# --- Following --------------------------------------------------------------

def choose_follow(table, shoot, threat):
    view = table.view
    queen_live = table.queen_live
    mine = table.mine
    legal = view["legal"]
    cards = view["trick"]["cards"]
    leader = view["trick"]["leader"]
    lead = cards[0][-1]
    top = _first_max([c for c in cards if c[-1] == lead], rank_of)
    winner_seat = (leader + cards.index(top)) % 4
    last = len(cards) == 3
    points_here = any(is_point(c) for c in cards)
    rtop = rank_of(top)
    under = [c for c in legal if rank_of(c) < rtop]
    over = [c for c in legal if rank_of(c) > rtop]

    if shoot:
        if over:
            return {"card": lowest(over) if last else highest(over), "note": "F1"}
        return {"card": lowest(legal), "note": "F1"}

    if threat is not None:
        if threat == winner_seat and points_here and over:
            return {"card": lowest(over), "note": "F2"}
        runner_to_come = not any((leader + i) % 4 == threat for i in range(len(cards)))
        boss = [c for c in over if table.higher_out(c) == 0]
        if runner_to_come and boss and (points_here or lead == "H"):
            return {"card": lowest(boss), "note": "F12"}
        if lead == "H":
            return {"card": lowest(legal), "note": "F13"}

    if len(view["tricks"]) == 0:
        return {"card": highest(legal), "note": "F3"}

    if lead == "S":
        if QS in legal and rtop > _QS:
            return {"card": QS, "note": "F4"}
        safe = [c for c in legal if c != QS]
        if queen_live:
            her_seat = table.known.get(QS)
            her_turn_past = her_seat is not None and any(
                (leader + i) % 4 == her_seat for i in range(len(cards)))
            high_spades = [c for c in safe if rank_of(c) > _QS]
            if (last or her_turn_past) and high_spades:
                return {"card": highest(high_spades), "note": "F11"}
            low = [c for c in safe if rank_of(c) < _QS]
            if low:
                return {"card": highest(low), "note": "F5"}
            if safe:
                return {"card": highest(safe) if last and QS not in mine else lowest(safe),
                        "note": "F6"}
            return {"card": QS, "note": "F6"}
        if QS in cards:
            if under:
                return {"card": highest(under), "note": "F7"}
            return {"card": highest(legal), "note": "F7"}

    if under and (points_here or not last):
        return {"card": highest(under), "note": "F8"}

    if last and not points_here:
        hl = highest(legal)
        rest = [c for c in view["hand"] if c != hl and c[-1] != "H"]
        exit_ = any(table.lower_out(c) < len(table.unseen_in(c[-1])) for c in rest)
        if over and (exit_ or not under):
            return {"card": highest(over), "note": "F9"}
        if under:
            return {"card": highest(under), "note": "F9"}

    if not under:
        if last:
            return {"card": highest(legal), "note": "F10"}
        yet_to_play = [(leader + i) % 4 for i in range(len(cards) + 1, 4)]
        safe_early = (len(table.unseen_in(lead)) >= 6
                      and not any(table.seat_void(s, lead) for s in yet_to_play)
                      and lead != "H")
        return {"card": highest(legal) if safe_early else lowest(legal), "note": "F10"}
    return {"card": highest(under), "note": "F8"}


# --- Discarding -------------------------------------------------------------

def choose_discard(table, shoot, threat):
    view = table.view
    queen_live = table.queen_live
    by_suit = table.by_suit
    legal = view["legal"]
    cards = view["trick"]["cards"]
    lead = cards[0][-1]
    top = _first_max([c for c in cards if c[-1] == lead], rank_of)
    winner_seat = (view["trick"]["leader"] + cards.index(top)) % 4

    non_points = [c for c in legal if not is_point(c)]
    if shoot:
        return {"card": lowest(non_points if non_points else legal), "note": "D1"}
    if threat == winner_seat and non_points:
        return {"card": highest(non_points), "note": "D2"}

    if view.get("target") is not None:
        scores = view["scores"]
        me = scores[view["seat"]]
        lowest_other = min(sc for s, sc in enumerate(scores) if s != view["seat"])
        pts = 0
        for c in legal:
            pts = max(pts, points_of(c))
        ends = scores[winner_seat] + pts + sum(points_of(c) for c in cards) >= view["target"]
        if ends and me > lowest_other and non_points:
            return {"card": highest(non_points), "note": "M1"}

    if QS in legal:
        return {"card": QS, "note": "D3"}
    if queen_live and AS in legal:
        return {"card": AS, "note": "D4"}
    if queen_live and KS in legal:
        return {"card": KS, "note": "D4"}

    def score(c):
        suit = c[-1]
        if suit == "H":
            return 20 + rank_of(c) * 1.5
        return rank_of(c) + (6 if len(by_suit[suit]) <= 2 else 0)

    return {"card": _first_max(legal, score), "note": "D5-6"}


def decide(view):
    if view["phase"] == "pass":
        return choose_pass(view)
    legal = view["legal"]
    if len(legal) == 1:
        return {"card": legal[0], "note": "forced"}
    table = Table(view)
    shoot = shooting(table)
    threat = moon_threat(table)
    cards = view["trick"]["cards"]
    if not cards:
        return choose_lead(table, shoot, threat)
    lead = cards[0][-1]
    if any(c[-1] == lead for c in legal):
        return choose_follow(table, shoot, threat)
    return choose_discard(table, shoot, threat)
