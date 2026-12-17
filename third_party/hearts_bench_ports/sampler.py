"""Port of bench/lib/sampler.js (Bruno Tourwé, MIT; see
third_party/hearts_bench_ports/README.md): uniform sampling of hidden hands by class
counting, and sfc32 (fastRng). Uses v8math so every weight equals the
original's to the bit."""
from . import v8math

MAX_SEATS = 3
_NEG_INF = float("-inf")


def _log_factorials(n):
    out = [0.0]
    for i in range(1, n + 1):
        out.append(out[i - 1] + v8math.log(float(i)))
    return out


LOG_FACT = _log_factorials(64)


def splits(n, allowed, room):
    out = []
    if len(allowed) == 0:
        return [[]] if n == 0 else []
    take = [0] * len(allowed)
    last = len(allowed) - 1

    def walk(i, left):
        if i == last:
            if left <= room[allowed[i]]:
                take[i] = left
                out.append(take[:])
            return
        for k in range(0, min(left, room[allowed[i]]) + 1):
            take[i] = k
            walk(i + 1, left - k)

    walk(0, n)
    return out


def log_add(a, b):
    if a == _NEG_INF:
        return b
    if b == _NEG_INF:
        return a
    m = a if a > b else b
    return m + v8math.log(v8math.exp(a - m) + v8math.exp(b - m))


class Prepared:
    __slots__ = ("seats", "room", "classes", "ways", "log_worlds")

    def count(self, i, r):
        classes = self.classes
        if i == len(classes):
            return 0.0 if all(x == 0 for x in r) else _NEG_INF
        k = tuple(r)
        memo = self.ways[i]
        if k in memo:
            return memo[k]
        cards, allowed = classes[i]
        n = len(cards)
        acc = _NEG_INF
        for take in splits(n, allowed, r):
            nxt = list(r)
            multi = LOG_FACT[n]
            for j, t in enumerate(take):
                nxt[allowed[j]] -= t
                multi -= LOG_FACT[t]
            acc = log_add(acc, multi + self.count(i + 1, nxt))
        memo[k] = acc
        return acc


def prepare(inp):
    seats = inp["seats"]
    if len(seats) > MAX_SEATS:
        raise ValueError("the sampler handles at most 3 hidden seats")
    index = {s: i for i, s in enumerate(seats)}
    room = [inp["room"][s] for s in seats]
    groups = {}
    for entry in inp["cards"]:
        mask = 0
        for s in entry["seats"]:
            if s in index:
                mask |= 1 << index[s]
        groups.setdefault(mask, []).append(entry["card"])
    classes = [(cards, [i for i in range(len(seats)) if mask & (1 << i)])
               for mask, cards in groups.items()]
    total = sum(len(c) for c, _ in classes)
    if total != sum(room):
        raise ValueError(f"no world fits: {total} cards for {sum(room)} places")
    p = Prepared()
    p.seats = seats
    p.room = room
    p.classes = classes
    p.ways = [dict() for _ in classes]
    p.log_worlds = p.count(0, room)
    if p.log_worlds == _NEG_INF:
        raise ValueError("no world fits the facts")
    return p


def shuffle(lst, rng):
    for i in range(len(lst) - 1, 0, -1):
        j = rng.next_int(i + 1)
        lst[i], lst[j] = lst[j], lst[i]
    return lst


def draw(p, rng):
    seats = p.seats
    room = list(p.room)
    hands = [[] for _ in seats]
    for i, (cards, allowed) in enumerate(p.classes):
        here = p.count(i, room)
        n = len(cards)
        options = []
        for take in splits(n, allowed, room):
            nxt = list(room)
            multi = LOG_FACT[n]
            for j, t in enumerate(take):
                nxt[allowed[j]] -= t
                multi -= LOG_FACT[t]
            options.append((take, nxt, v8math.exp(multi + p.count(i + 1, nxt) - here)))
        u = rng.next_float()
        pick = options[-1]
        for o in options:
            if u < o[2]:
                pick = o
                break
            u -= o[2]
        order = shuffle(list(cards), rng)
        at = 0
        for j, t in enumerate(pick[0]):
            for _ in range(t):
                hands[allowed[j]].append(order[at])
                at += 1
        room = list(pick[1])
    return {s: hands[i] for i, s in enumerate(seats)}


class FastRng:
    """sfc32, seeded from 32 hex chars, as sampler.js fastRng."""
    __slots__ = ("a", "b", "c", "d")

    def __init__(self, hex_seed):
        h = str(hex_seed).ljust(32, "0")
        self.a, self.b, self.c, self.d = (int(h[k:k + 8], 16) & 0xFFFFFFFF for k in (0, 8, 16, 24))
        for _ in range(12):
            self.next_float()

    def next_float(self):
        M = 0xFFFFFFFF
        a, b, c, d = self.a, self.b, self.c, self.d
        t = (a + b) & M
        a = b ^ (b >> 9)
        b = (c + ((c << 3) & M)) & M
        c = ((c << 21) & M) | (c >> 11)
        d = (d + 1) & M
        t = (t + d) & M
        c = (c + t) & M
        self.a, self.b, self.c, self.d = a, b, c, d
        return t / 4294967296

    def next_int(self, n):
        return int(self.next_float() * n)
