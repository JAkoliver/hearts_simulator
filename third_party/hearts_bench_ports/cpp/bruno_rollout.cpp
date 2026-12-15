// C++ port of the rollout loop of search-bot: bench/lib/hearts-sim.js (light
// simulator, rollout) and the play half of bench/engines/rules-bot.js, from
// Bruno Tourwé's hearts-bench-findings @ 67b285e (MIT; see
// third_party/hearts_bench_ports/LICENSE and README.md). Not affiliated with
// or endorsed by him; any error in the port is ours.
//
// It replaces only the inner loop of search_bot.flat_search: for each
// sampled world and each candidate card, play the card and roll the deal out
// with rules-bot in all four seats, summing the root seat's points. World
// sampling, the root policy move and the margin rule stay in Python.
//
// Exactness. Cards are ids suit*13 + rank (suits C, D, S, H; ranks 2..A),
// which is the originals' card order, so a hand held as a 64-bit mask and
// scanned upward is the same list in the same order: every "first best"
// tie rule (Array.reduce keeps the earlier card) carries over. The only
// floating point is in the lead cost and the discard score: plain IEEE
// double +, *, / written in the original's evaluation order, built with
// /fp:strict (no contraction), so the values are the originals' to the bit.
// Fidelity is checked against the Python port (totals, decision by decision)
// and against the originals (prereg check A1).
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

#include <cstdint>
#include <stdexcept>
#include <vector>
#if defined(_MSC_VER)
#include <intrin.h>
#endif

namespace py = pybind11;
using u64 = std::uint64_t;

namespace {

inline int popc(u64 x) {
#if defined(_MSC_VER)
    return static_cast<int>(__popcnt64(x));
#else
    return __builtin_popcountll(x);
#endif
}

inline int ctz(u64 x) {
#if defined(_MSC_VER)
    unsigned long i;
    _BitScanForward64(&i, x);
    return static_cast<int>(i);
#else
    return __builtin_ctzll(x);
#endif
}

constexpr int C = 0, S = 2, H = 3;
constexpr u64 bit(int c) { return u64{1} << c; }
constexpr u64 SUIT_MASK(int s) { return u64{0x1FFF} << (13 * s); }
constexpr u64 ALL = (u64{1} << 52) - 1;
constexpr int QS = 2 * 13 + 10, KS = 2 * 13 + 11, AS = 2 * 13 + 12, TWO_C = 0;
constexpr int R_Q = 10;  // rank index of a queen (QH and QS alike)
constexpr u64 HEARTS = SUIT_MASK(H);
constexpr u64 POINTS = HEARTS | bit(QS);

inline int suit_of(int c) { return c / 13; }
inline int rank_of(int c) { return c % 13; }
inline bool is_point(int c) { return c == QS || suit_of(c) == H; }
inline int points_of(int c) { return c == QS ? 13 : (suit_of(c) == H ? 1 : 0); }

struct Root {
    int seat;
    u64 passed;       // cards the root seat passed (empty on hold / none)
    int pass_target;  // seat they went to, -1 when none
    int scores[4];
    bool has_target;
    int target;
};

struct St {
    u64 hands[4];
    u64 played;          // every card in a completed or the open trick
    int leader;
    int tc[4];
    int tn;              // cards in the open trick
    int ntricks;
    bool hearts_broken;  // sim state (from the view, then any heart played)
    int taken[4];        // points per seat from completed tricks (= captured)
    int hearts[4];
    bool queen[4];
    int point_tricks[4];
    int won[4];
    bool led_hh[4];      // led a heart >= Q in a completed trick
    u64 excl[4];         // facts.js hardFacts: cards a seat cannot hold
    bool facts_broken;   // hardFacts' own "broken" (a heart has been played)
};

// facts.js hardFacts, one card at a time, in the order readTrick walks them.
inline void observe(St& s, int seat, int card, int offset, int lead_suit, int trick_index) {
    const int su = suit_of(card);
    if (offset == 0) {
        if (su == H && !s.facts_broken) s.excl[seat] |= ALL & ~HEARTS;
    } else {
        if (su != lead_suit) s.excl[seat] |= SUIT_MASK(lead_suit);
        if (trick_index == 0 && is_point(card)) s.excl[seat] |= ALL & ~POINTS;
    }
    if (su == H) s.facts_broken = true;
}

inline int trick_winner_offset(const int* cards) {
    const int lead = suit_of(cards[0]);
    int best = 0;
    for (int i = 1; i < 4; ++i)
        if (suit_of(cards[i]) == lead && rank_of(cards[i]) > rank_of(cards[best])) best = i;
    return best;
}

inline void finish_trick(St& s, int winner) {
    int value = 0;
    for (int i = 0; i < 4; ++i) {
        const int c = s.tc[i];
        value += points_of(c);
        if (suit_of(c) == H) s.hearts[winner] += 1;
        if (c == QS) s.queen[winner] = true;
    }
    s.taken[winner] += value;
    if (value) s.point_tricks[winner] += 1;
    s.won[winner] += 1;
    if (suit_of(s.tc[0]) == H && rank_of(s.tc[0]) >= R_Q) s.led_hh[s.leader] = true;
    s.ntricks += 1;
    s.leader = winner;
    s.tn = 0;
}

inline int to_play(const St& s) { return (s.leader + s.tn) % 4; }

// hearts-sim.js apply
inline void play(St& s, int card) {
    const int seat = to_play(s);
    s.hands[seat] &= ~bit(card);
    if (suit_of(card) == H) s.hearts_broken = true;
    const int lead = s.tn == 0 ? suit_of(card) : suit_of(s.tc[0]);
    observe(s, seat, card, s.tn, lead, s.ntricks);
    s.tc[s.tn++] = card;
    s.played |= bit(card);
    if (s.tn == 4) finish_trick(s, (s.leader + trick_winner_offset(s.tc)) % 4);
}

// hearts-sim.js done / score
inline bool done(const St& s) {
    if (s.ntricks == 13) return true;
    const bool q = s.queen[0] || s.queen[1] || s.queen[2] || s.queen[3];
    return q && s.hearts[0] + s.hearts[1] + s.hearts[2] + s.hearts[3] == 13;
}

inline int score_of(const St& s, int seat) {
    for (int x = 0; x < 4; ++x)
        if (s.hearts[x] == 13 && s.queen[x]) return x == seat ? 0 : 26;
    return s.taken[seat];
}

// hearts-sim.js legal
inline u64 legal(const St& s) {
    const u64 h = s.hands[to_play(s)];
    const bool first = s.ntricks == 0;
    if (s.tn == 0) {
        if (first) return h & bit(TWO_C);
        if (s.hearts_broken) return h;
        const u64 off = h & ~HEARTS;
        return off ? off : h;
    }
    const u64 follow = h & SUIT_MASK(suit_of(s.tc[0]));
    u64 out = follow ? follow : h;
    if (first) {
        const u64 clean = out & ~POINTS;
        if (clean) out = clean;
    }
    return out;
}

// rules-bot.js highest / lowest over a list in card order: the first card
// of strictly higher (lower) rank wins.
inline int highest(u64 m) {
    int best = ctz(m);
    m &= m - 1;
    while (m) {
        const int c = ctz(m);
        m &= m - 1;
        if (rank_of(c) > rank_of(best)) best = c;
    }
    return best;
}

inline int lowest(u64 m) {
    int best = ctz(m);
    m &= m - 1;
    while (m) {
        const int c = ctz(m);
        m &= m - 1;
        if (rank_of(c) < rank_of(best)) best = c;
    }
    return best;
}

// rules-bot.js readTable, for the seat to play in a rollout state.
struct Table {
    const St& s;
    const Root& r;
    int seat;
    u64 mine, unseen, legal;
    bool queen_live;
    int her_seat;  // known.get("QS"), -1 when unknown

    Table(const St& st, const Root& root, u64 lg) : s(st), r(root), legal(lg) {
        seat = to_play(st);
        mine = st.hands[seat];
        unseen = ALL & ~st.played & ~mine;
        queen_live = !(st.played & bit(QS));
        // knownPlacements: only the root seat's own view carries its pass.
        her_seat = -1;
        if (seat == root.seat && root.passed && (root.passed & bit(QS)) && !(st.played & bit(QS)))
            her_seat = root.pass_target;
    }
    u64 unseen_in(int su) const { return unseen & SUIT_MASK(su); }
    int higher_out(int c) const {
        return popc(unseen & SUIT_MASK(suit_of(c)) & ~((bit(c) << 1) - 1));
    }
    int lower_out(int c) const { return popc(unseen & SUIT_MASK(suit_of(c)) & (bit(c) - 1)); }
    bool seat_void(int seat_, int su) const {
        const u64 u = unseen_in(su);
        return u && (u & ~s.excl[seat_]) == 0;
    }
};

int losers(const Table& t, u64 hand) {
    int count = 0;
    for (int su = 0; su < 4; ++su) {
        const int out = popc(t.unseen_in(su));
        u64 m = hand & SUIT_MASK(su);
        int i = 0;
        while (m) {  // rank-descending: highest bit first
            int c = 63;
#if defined(_MSC_VER)
            unsigned long k;
            _BitScanReverse64(&k, m);
            c = static_cast<int>(k);
#else
            c = 63 - __builtin_clzll(m);
#endif
            m &= ~bit(c);
            const int above = t.higher_out(c);
            const int others = out - i * 3 > 0 ? out - i * 3 : 0;
            if (above > i && others > 0) count += 1;
            ++i;
        }
    }
    return count;
}

bool can_win_trick(const Table& t) {
    const St& s = t.s;
    if (s.tn == 0) return true;
    const int lead = suit_of(s.tc[0]);
    int top = -1;
    for (int i = 0; i < s.tn; ++i)
        if (suit_of(s.tc[i]) == lead && rank_of(s.tc[i]) > top) top = rank_of(s.tc[i]);
    u64 m = t.legal & SUIT_MASK(lead);
    while (m) {
        const int c = ctz(m);
        m &= m - 1;
        if (rank_of(c) > top) return true;
    }
    return false;
}

bool shooting(const Table& t) {
    const St& s = t.s;
    const int me = t.seat;
    for (int x = 0; x < 4; ++x)
        if (x != me && s.taken[x] > 0) return false;
    bool pts = false;
    for (int i = 0; i < s.tn; ++i) pts = pts || is_point(s.tc[i]);
    if (pts && !can_win_trick(t)) return false;
    const int hearts_out = popc(t.unseen_in(H));
    int boss_hearts = 0;
    for (u64 m = t.mine & HEARTS; m; m &= m - 1)
        if (t.higher_out(ctz(m)) == 0) ++boss_hearts;
    const int lost = losers(t, t.mine);
    if (s.taken[me] >= 13 && lost <= 1) return true;
    return lost <= 1 && (hearts_out == 0 || boss_hearts >= 2) && popc(t.mine & HEARTS) >= 4;
}

int moon_threat(const Table& t) {
    const St& s = t.s;
    bool led_hh[4] = {s.led_hh[0], s.led_hh[1], s.led_hh[2], s.led_hh[3]};
    if (s.tn > 0 && suit_of(s.tc[0]) == H && rank_of(s.tc[0]) >= R_Q) led_hh[s.leader] = true;
    for (int x = 0; x < 4; ++x) {
        if (x == t.seat) continue;
        bool alone = true;
        for (int o = 0; o < 4; ++o)
            if (o != x && s.taken[o] != 0) alone = false;
        if (!alone) continue;
        const int cap = s.taken[x], pt = s.point_tricks[x], w = s.won[x];
        if ((cap >= 5 && pt >= 2) || (cap >= 13 && w >= 3) || (cap >= 1 && w >= 4) ||
            (led_hh[x] && w >= 2))
            return x;
    }
    return -1;
}

int choose_lead(const Table& t, bool shoot, int threat) {
    const u64 legal = t.legal;
    if (shoot) {
        u64 bosses = 0;
        for (u64 m = legal; m; m &= m - 1)
            if (t.higher_out(ctz(m)) == 0) bosses |= bit(ctz(m));
        if (bosses) {
            const u64 hearts = bosses & HEARTS;
            return hearts ? highest(hearts) : highest(bosses & ~HEARTS);
        }
        return highest(legal);
    }
    if (threat >= 0) {
        const u64 hearts = legal & HEARTS;
        if (hearts) {
            u64 boss = 0;
            for (u64 m = hearts; m; m &= m - 1)
                if (t.higher_out(ctz(m)) == 0) boss |= bit(ctz(m));
            if (boss) return lowest(boss);
            if (t.higher_out(highest(hearts)) <= 1) return highest(hearts);
        }
    }
    if (t.queen_live && !(t.mine & (bit(QS) | bit(AS) | bit(KS)))) {
        const u64 under = legal & SUIT_MASK(S);
        if (under) return highest(under);
    }
    // L4-7: the lowest cost, first card on a tie.
    int best = -1;
    double best_cost = 0.0;
    for (u64 m = legal; m; m &= m - 1) {
        const int card = ctz(m);
        const int su = suit_of(card);
        const int out = popc(t.unseen_in(su));
        const int above = t.higher_out(card);
        const int below = t.lower_out(card);
        double p_win;
        if (out == 0) {
            p_win = 1.0;
        } else if (above == 0) {
            p_win = 1.0;
        } else {
            const double q = static_cast<double>(below + 1) / static_cast<double>(out + 1);
            p_win = q * q;
        }
        int voids_out = 0;
        for (int x = 0; x < 4; ++x)
            if (x != t.seat && t.seat_void(x, su)) ++voids_out;
        const double thin = out < 3 ? 2.0 - static_cast<double>(out) / 2.0 : 0.0;
        const double dump = 1.0 + (static_cast<double>(voids_out) + thin) * (t.queen_live ? 6.0 : 3.0);
        double c = p_win * dump + static_cast<double>(rank_of(card)) / 100.0;
        if (su == S) {
            if (t.queen_live && rank_of(card) > R_Q) c += 20.0;
            if (card == QS) c += 30.0;
            if ((t.mine & bit(QS)) && rank_of(card) < R_Q) c += 3.0;
        }
        if (su == H) {
            const double add = 0.6 + static_cast<double>(rank_of(card)) / 12.0;
            c += add;
        }
        if (su != H && popc(t.mine & SUIT_MASK(su)) == 1) c -= 0.25;
        if (best < 0 || c < best_cost) {
            best = card;
            best_cost = c;
        }
    }
    return best;
}

int choose_follow(const Table& t, bool shoot, int threat) {
    const St& s = t.s;
    const u64 legal = t.legal;
    const int leader = s.leader;
    const int lead = suit_of(s.tc[0]);
    int top_i = 0;  // first max of the lead-suit cards (ranks are distinct)
    for (int i = 1; i < s.tn; ++i)
        if (suit_of(s.tc[i]) == lead && rank_of(s.tc[i]) > rank_of(s.tc[top_i])) top_i = i;
    const int top = s.tc[top_i];
    const int winner_seat = (leader + top_i) % 4;
    const bool last = s.tn == 3;
    bool points_here = false;
    for (int i = 0; i < s.tn; ++i) points_here = points_here || is_point(s.tc[i]);
    const int rtop = rank_of(top);
    u64 under = 0, over = 0;
    for (u64 m = legal; m; m &= m - 1) {
        const int c = ctz(m);
        if (rank_of(c) < rtop) under |= bit(c);
        if (rank_of(c) > rtop) over |= bit(c);
    }

    if (shoot) {
        if (over) return last ? lowest(over) : highest(over);
        return lowest(legal);
    }
    if (threat >= 0) {
        if (threat == winner_seat && points_here && over) return lowest(over);
        bool runner_to_come = true;
        for (int i = 0; i < s.tn; ++i)
            if ((leader + i) % 4 == threat) runner_to_come = false;
        u64 boss = 0;
        for (u64 m = over; m; m &= m - 1)
            if (t.higher_out(ctz(m)) == 0) boss |= bit(ctz(m));
        if (runner_to_come && boss && (points_here || lead == H)) return lowest(boss);
        if (lead == H) return lowest(legal);
    }
    if (s.ntricks == 0) return highest(legal);

    if (lead == S) {
        if ((legal & bit(QS)) && rtop > R_Q) return QS;
        const u64 safe = legal & ~bit(QS);
        if (t.queen_live) {
            bool her_turn_past = false;
            if (t.her_seat >= 0)
                for (int i = 0; i < s.tn; ++i)
                    if ((leader + i) % 4 == t.her_seat) her_turn_past = true;
            u64 high = 0, low = 0;
            for (u64 m = safe; m; m &= m - 1) {
                const int c = ctz(m);
                if (rank_of(c) > R_Q) high |= bit(c);
                if (rank_of(c) < R_Q) low |= bit(c);
            }
            if ((last || her_turn_past) && high) return highest(high);
            if (low) return highest(low);
            if (safe) return (last && !(t.mine & bit(QS))) ? highest(safe) : lowest(safe);
            return QS;
        }
        bool qs_in_trick = false;
        for (int i = 0; i < s.tn; ++i) qs_in_trick = qs_in_trick || s.tc[i] == QS;
        if (qs_in_trick) return under ? highest(under) : highest(legal);
    }

    if (under && (points_here || !last)) return highest(under);

    if (last && !points_here) {
        const int hl = highest(legal);
        const u64 rest = t.mine & ~bit(hl) & ~HEARTS;
        bool exit_ = false;
        for (u64 m = rest; m; m &= m - 1) {
            const int c = ctz(m);
            if (t.lower_out(c) < popc(t.unseen_in(suit_of(c)))) {
                exit_ = true;
                break;
            }
        }
        if (over && (exit_ || !under)) return highest(over);
        if (under) return highest(under);
    }

    if (!under) {
        if (last) return highest(legal);
        bool any_void = false;
        for (int i = s.tn + 1; i < 4; ++i)
            if (t.seat_void((leader + i) % 4, lead)) any_void = true;
        const bool safe_early = popc(t.unseen_in(lead)) >= 6 && !any_void && lead != H;
        return safe_early ? highest(legal) : lowest(legal);
    }
    return highest(under);
}

int choose_discard(const Table& t, bool shoot, int threat) {
    const St& s = t.s;
    const Root& r = t.r;
    const u64 legal = t.legal;
    const int lead = suit_of(s.tc[0]);
    int top_i = 0;
    for (int i = 1; i < s.tn; ++i)
        if (suit_of(s.tc[i]) == lead && rank_of(s.tc[i]) > rank_of(s.tc[top_i])) top_i = i;
    const int winner_seat = (s.leader + top_i) % 4;

    const u64 non_points = legal & ~POINTS;
    if (shoot) return lowest(non_points ? non_points : legal);
    if (threat == winner_seat && non_points) return highest(non_points);

    if (r.has_target) {
        const int me = r.scores[t.seat];
        int lowest_other = 0;
        bool first = true;
        for (int x = 0; x < 4; ++x)
            if (x != t.seat && (first || r.scores[x] < lowest_other)) {
                lowest_other = r.scores[x];
                first = false;
            }
        int pts = 0;
        for (u64 m = legal; m; m &= m - 1)
            if (points_of(ctz(m)) > pts) pts = points_of(ctz(m));
        int in_trick = 0;
        for (int i = 0; i < s.tn; ++i) in_trick += points_of(s.tc[i]);
        const bool ends = r.scores[winner_seat] + pts + in_trick >= r.target;
        if (ends && me > lowest_other && non_points) return highest(non_points);
    }

    if (legal & bit(QS)) return QS;
    if (t.queen_live && (legal & bit(AS))) return AS;
    if (t.queen_live && (legal & bit(KS))) return KS;

    int best = -1;
    double best_score = 0.0;
    for (u64 m = legal; m; m &= m - 1) {
        const int c = ctz(m);
        const int su = suit_of(c);
        double sc;
        if (su == H)
            sc = 20.0 + static_cast<double>(rank_of(c)) * 1.5;
        else
            sc = static_cast<double>(rank_of(c) + (popc(t.mine & SUIT_MASK(su)) <= 2 ? 6 : 0));
        if (best < 0 || sc > best_score) {
            best = c;
            best_score = sc;
        }
    }
    return best;
}

// rules-bot.js decide, play phase, more than one legal card.
int decide(const St& s, const Root& r, u64 lg) {
    const Table t(s, r, lg);
    const bool shoot = shooting(t);
    const int threat = moon_threat(t);
    if (s.tn == 0) return choose_lead(t, shoot, threat);
    if (lg & SUIT_MASK(suit_of(s.tc[0]))) return choose_follow(t, shoot, threat);
    return choose_discard(t, shoot, threat);
}

// hearts-sim.js rollout: policy in every seat until done; root seat's points.
int rollout(St& s, const Root& r) {
    while (!done(s)) {
        const u64 lg = legal(s);
        if (!lg) throw std::runtime_error("rollout reached a state with no legal card");
        const int card = (lg & (lg - 1)) ? decide(s, r, lg) : ctz(lg);
        play(s, card);
    }
    return score_of(s, r.seat);
}

u64 mask_of(const std::vector<int>& ids) {
    u64 m = 0;
    for (int c : ids) {
        if (c < 0 || c >= 52) throw std::invalid_argument("card id out of range");
        m |= bit(c);
    }
    return m;
}

}  // namespace

struct Prepared {
    Root r;
    St base;
    u64 own;
};

Prepared prepare_root(int seat, const std::vector<py::tuple>& tricks, int trick_leader,
                      const std::vector<int>& trick_cards, bool hearts_broken,
                      const std::vector<int>& hand, const std::vector<int>& scores, int target,
                      const std::vector<int>& passed, int pass_target);

// Totals of the root seat's rollout points per candidate, summed over worlds:
// search-core.js flatSearch's inner loop. tricks: [(leader, [4 ids], winner)];
// trick: (leader, [ids]); worlds: [[mask seat0..3]] (root seat's ignored);
// target < 0 means none; pass_target < 0 means none.
std::vector<long long> rollout_totals(int seat, const std::vector<py::tuple>& tricks,
                                      int trick_leader, const std::vector<int>& trick_cards,
                                      bool hearts_broken, const std::vector<int>& hand,
                                      const std::vector<int>& scores, int target,
                                      const std::vector<int>& passed, int pass_target,
                                      const std::vector<std::vector<u64>>& worlds,
                                      const std::vector<int>& candidates) {
    const Prepared p = prepare_root(seat, tricks, trick_leader, trick_cards, hearts_broken, hand,
                                    scores, target, passed, pass_target);
    const Root& r = p.r;
    std::vector<long long> totals(candidates.size(), 0);
    py::gil_scoped_release release;
    for (const auto& w : worlds) {
        if (w.size() != 4) throw std::invalid_argument("a world needs 4 hand masks");
        St start = p.base;
        for (int x = 0; x < 4; ++x) start.hands[x] = x == seat ? p.own : w[x];
        for (std::size_t k = 0; k < candidates.size(); ++k) {
            St st = start;
            play(st, candidates[k]);
            totals[k] += rollout(st, r);
        }
    }
    return totals;
}

// One rollout's card sequence (after the candidate) and the root seat's
// points: for checking the port play by play.
std::pair<std::vector<int>, int> rollout_trace(int seat, const std::vector<py::tuple>& tricks,
                                               int trick_leader, const std::vector<int>& trick_cards,
                                               bool hearts_broken, const std::vector<int>& hand,
                                               const std::vector<int>& scores, int target,
                                               const std::vector<int>& passed, int pass_target,
                                               const std::vector<u64>& world, int candidate) {
    const Prepared p = prepare_root(seat, tricks, trick_leader, trick_cards, hearts_broken, hand,
                                    scores, target, passed, pass_target);
    if (world.size() != 4) throw std::invalid_argument("a world needs 4 hand masks");
    St st = p.base;
    for (int x = 0; x < 4; ++x) st.hands[x] = x == seat ? p.own : world[x];
    play(st, candidate);
    std::vector<int> seq;
    while (!done(st)) {
        const u64 lg = legal(st);
        if (!lg) throw std::runtime_error("rollout reached a state with no legal card");
        const int card = (lg & (lg - 1)) ? decide(st, p.r, lg) : ctz(lg);
        seq.push_back(card);
        play(st, card);
    }
    return {seq, score_of(st, seat)};
}

Prepared prepare_root(int seat, const std::vector<py::tuple>& tricks, int trick_leader,
                      const std::vector<int>& trick_cards, bool hearts_broken,
                      const std::vector<int>& hand, const std::vector<int>& scores, int target,
                      const std::vector<int>& passed, int pass_target) {
    Root r{};
    r.seat = seat;
    r.passed = mask_of(passed);
    r.pass_target = pass_target;
    if (scores.size() != 4) throw std::invalid_argument("scores must have 4 entries");
    for (int i = 0; i < 4; ++i) r.scores[i] = scores[i];
    r.has_target = target >= 0;
    r.target = target;

    St base{};
    base.leader = 0;
    for (const auto& t : tricks) {
        const int leader = t[0].cast<int>();
        const auto cards = t[1].cast<std::vector<int>>();
        const int winner = t[2].cast<int>();
        if (cards.size() != 4) throw std::invalid_argument("a completed trick needs 4 cards");
        base.leader = leader;
        base.tn = 0;
        for (int i = 0; i < 4; ++i) {
            const int c = cards[i];
            observe(base, (leader + i) % 4, c, i, suit_of(cards[0]), base.ntricks);
            base.tc[base.tn++] = c;
            base.played |= bit(c);
        }
        if ((leader + trick_winner_offset(base.tc)) % 4 != winner)
            throw std::invalid_argument("trick winner disagrees with the cards");
        finish_trick(base, winner);
    }
    base.leader = trick_leader;
    base.tn = 0;
    for (std::size_t i = 0; i < trick_cards.size(); ++i) {
        const int c = trick_cards[i];
        observe(base, (trick_leader + static_cast<int>(i)) % 4, c, static_cast<int>(i),
                suit_of(trick_cards[0]), base.ntricks);
        base.tc[base.tn++] = c;
        base.played |= bit(c);
    }
    base.hearts_broken = hearts_broken;
    return Prepared{r, base, mask_of(hand)};
}

PYBIND11_MODULE(_bruno_rollout, m) {
    m.doc() = "search-bot's rollout loop in C++ (port of Bruno Tourwe's MIT bench code)";
    m.def("rollout_totals", &rollout_totals);
    m.def("rollout_trace", &rollout_trace);
}
