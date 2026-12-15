"""Mixed evaluation field driver (docs/mixed_eval_field_prereg.md §4, §5, §8).

A candidate and the reference (v6.2) each take the SAME seat of the SAME
deal (run P) or match (runs L, Z), against the SAME three held-out
opponents drawn by a fixed, seeded schedule (§5). Built on the two existing
paired loops: orchestrator's neutral raw deal loop (P: one HeartsEnv per
arm per chunk, deals in sequence, zero match context exactly as
_obs_for_net gives it) and match_eval's match loop (L/Z: one MatchEnv per
arm per match).

Run types (§5):
  P  single deals, zero context for every net (as neutral raw)  -> G1, G2
  L  matches to 100, true context                               -> G3, G4
  Z  matches to 100, the candidate SEAT's 6 match-context inputs
     zeroed (both arms; opponents unchanged)                    -> G4

Held-out members (§3): H1 nets v3-m7 and v4-m10 (the match gate's anchor
adapters); H2 our ports of Bruno Tourwé's rules-bot, search-bot and
moon-attacker (third_party/hearts_bench_ports; not affiliated with or
endorsed by him). Each member has a base and a noise variant (name + '~'):
nets sample at temperature 1.0, scripted bots play a uniformly random legal
card with probability 0.25 (a pass is one decision: three uniformly random
cards). Noise is drawn from a generator keyed by (unit seed, deal number,
seat, step within the deal), so two arms draw identical noise for as long as
their play is identical (common random numbers; exact A/A, §6 A3).

Scripted members see a view built exactly like his referee's buildView
(bench/lib/view.js at 67b285e): same keys in the same order, his card codes,
and the seed hash of that JSON (search-bot seeds its sampler from it). P
deals carry his single-deal defaults (scores 0, target null, dealNumber 0,
dealer = unit index mod 4); L/Z carry the true match scores, target 100,
the match's deal number and a dealer that moves one seat per deal.

Output: one JSONL file per chunk, written under a tmp name and renamed when
complete (resumable). Rows hold no statistic beyond the raw outcome of each
arm; analysis lives elsewhere.
"""
import hashlib
import json
import os
import time

import numpy as np
import torch

import hearts_env
from hearts_match_env import MatchEnv
from hearts_net import net_from_checkpoint
from match_eval import V4_ANCHOR, _V4Seat
from orchestrator import NEUTRAL_OPPONENT, _LegacySeat
from third_party.hearts_bench_ports import moon_attacker, rules_bot, search_bot
from third_party.hearts_bench_ports.cards import (
    RANKS, SUITS, seed_of_view, sort_cards, trick_winner_offset)

REFERENCE = os.path.join('Hall_of_Fame', 'hearts_model_milestone_1797095013.pth')  # v6.2, d6990fa1
EARLY_V5M = os.path.join('Hall_of_Fame', 'hearts_model_milestone_1784120250.pth')   # H?, §3

TAU = 1.0          # §3 noise variant, nets
EPSILON = 0.25     # §3 noise variant, scripted bots
TARGET = 100

# Seed layout inside one use's block (§9: a Stage B use owns 1,000,000 seeds).
P_SEED_OFFSET = 0            # P chunk c plays HeartsEnv(seed = block + c)
M_SEED_OFFSET = 500_000      # L/Z match i plays MatchEnv(seed = block + 500,000 + i)
RUN_TYPES = ('P', 'L', 'Z')

# Pass direction: engine index (HeartsEnv) -> his name; his offsets.
DIR_NAME = ('left', 'right', 'across', 'hold')
OFFSET = {'left': 1, 'across': 2, 'right': 3}


def card_code(i):
    return RANKS[i % 13] + SUITS[i // 13]


def card_id(code):
    return SUITS.index(code[-1]) * 13 + RANKS.index(code[:-1])


# ---------------------------------------------------------------------------
# Members (§3)
# ---------------------------------------------------------------------------
# name -> (tier, family, kind). Families follow §3 as written (H2 is one
# hand-written family); §6 A4 may merge further before A5.
MEMBERS = {
    'v3m7':   ('H1', 'v3m7', 'net'),
    'v4m10':  ('H1', 'v4m10', 'net'),
    'rules':  ('H2', 'bruno', 'script'),
    'search': ('H2', 'bruno', 'script'),
    'moon':   ('H2', 'bruno', 'script'),
    'v5m_early': ('H?', 'v5m_early', 'net'),   # field member only if A4 qualifies it
}
DEFAULT_FAMILIES = {'v3m7': ['v3m7'], 'v4m10': ['v4m10'],
                    'bruno': ['rules', 'search', 'moon']}

_SCRIPT_DECIDE = {'rules': rules_bot.decide, 'moon': moon_attacker.decide,
                  'search': search_bot.decide}


# ---------------------------------------------------------------------------
# His view, from our engine state
# ---------------------------------------------------------------------------
class DealLog:
    """Public record of one deal, as his referee keeps it (log.passed,
    log.tricks, log.trick), fed by every action stepped in our engine."""

    def __init__(self, direction):
        self.direction = direction
        self.picks = [[], [], [], []]
        self.tricks = []
        self.trick = {'leader': 0, 'cards': []}
        self.hearts_broken = False
        self.started = False
        self.pass_queue = {}       # scripted seat -> remaining pass card ids

    def record(self, seat, action, passing):
        code = card_code(action)
        if passing:
            self.picks[seat].append(code)
            return
        if not self.started:
            # referee: log.trick = { leader: state.currentPlayerIndex } after passing
            self.trick = {'leader': seat, 'cards': []}
            self.started = True
        cards = self.trick['cards'] + [code]
        self.trick = {'leader': self.trick['leader'], 'cards': cards}
        if code[-1] == 'H':
            self.hearts_broken = True
        if len(cards) == 4:
            winner = (self.trick['leader'] + trick_winner_offset(cards)) % 4
            self.tricks = self.tricks + [{'leader': self.trick['leader'],
                                          'cards': cards, 'winner': winner}]
            self.trick = {'leader': winner, 'cards': []}


def build_view(log, seat, hand_ids, legal_ids, passing, ctx):
    """bench/lib/view.js buildView, key for key."""
    dirname = DIR_NAME[log.direction]
    offset = OFFSET.get(dirname)
    frm = None if offset is None else (seat - offset + 4) % 4
    show = (not passing) and offset is not None
    view = {
        'type': 'decide',
        'protocol': 1,
        'phase': 'pass' if passing else 'play',
        'seat': seat,
        'dealer': ctx['dealer'],
        'dealNumber': ctx['deal_number'],
        'hand': sort_cards([card_code(a) for a in hand_ids]),
        'legal': [] if passing else sort_cards([card_code(a) for a in legal_ids]),
        'passDirection': dirname,
        'passTarget': None if offset is None else (seat + offset) % 4,
        'passed': sort_cards(log.picks[seat]) if show else None,
        'receivedFrom': frm,
        'received': sort_cards(log.picks[frm]) if show else None,
        'tricks': log.tricks,
        'trick': log.trick,
        'heartsBroken': log.hearts_broken,
        'scores': list(ctx['scores']),
        'target': ctx['target'],
    }
    view['seed'] = seed_of_view(view)
    return view


# ---------------------------------------------------------------------------
# Seat agents
# ---------------------------------------------------------------------------
def _rng(key):
    return np.random.default_rng(np.random.SeedSequence([int(k) for k in key]))


class Decision:
    __slots__ = ('env', 'menv', 'seat', 'passing', 'legal', 'key', 'zero_ctx',
                 'log', 'ctx')


FULL_FORWARD = os.environ.get('MIXED_FIELD_FULL_FORWARD') == '1'
_FAST_KINDS = ('moonhead2', 'mlp2', 'moonhead2lead')


def _hybrid_logits(net, x, mask):
    """Gate first, then only the net that plays (batch of one).

    Same branch logic as HeartsHybrid.forward for the gate kinds in
    _FAST_KINDS; each net that does run gets the same input and mask as in
    the full forward, so its logits are the same numbers, and the full
    forward's torch.where only selects among them. The nulls script checks
    bit equality against the full forward on every decision of its units
    (MIXED_FIELD_FULL_FORWARD=1 turns this path off)."""
    kind, _, arg = net.gate.partition(':')
    alive = bool((x[0, 873:876] > 0.5).any())

    def champ():
        return net.champion(x[:, :556], mask)[0]

    def spec():
        sdim = 882 if getattr(net.specialist, 'obs_dim', 556) == 882 else 556
        return net.specialist(x[:, :sdim], mask)[0]

    if kind == 'moonhead2' or kind == 'moonhead2lead':
        parts = arg.split(':')
        t_lo, t_hi = float(parts[0]), float(parts[1])
        lead = kind == 'moonhead2lead' and bool(_is_lead(x))
        src = parts[2] if kind == 'moonhead2lead' else None
        if alive or (lead and src == 'a'):
            lr, _, _, ml, _ = net.router.forward_aux(x, mask)
            pmax = float(torch.sigmoid(ml[:, 1:]).max(dim=1).values[0])
            if alive and pmax > t_hi:
                return spec()
            if alive and pmax > t_lo:
                return lr
            if lead and src == 'a':
                return lr
        if lead:
            if src != 'b':
                raise ValueError(f'moonhead2lead: unknown lead src {src}')
            ldim = 882 if getattr(net.lead, 'obs_dim', 556) == 882 else 556
            return net.lead(x[:, :ldim], mask)[0]
        return champ()
    if kind == 'mlp2':
        if not alive:
            return champ()
        t_lo, theta = (float(v) for v in arg.split(':'))
        _, _, _, ml, _ = net.router.forward_aux(x, mask)
        pmax = float(torch.sigmoid(ml[:, 1:]).max(dim=1).values[0])
        if not pmax > t_lo:
            return champ()
        q = float(torch.sigmoid(net.router2(x)).squeeze(1)[0])
        return spec() if q > theta else champ()
    raise ValueError(kind)


def _is_lead(x):
    """HeartsHybrid.lead_rule for a batch of one."""
    return (x[0, 160] > 0.5) & (x[0, 185] < 0.5)


class NetAgent:
    def __init__(self, net, tau=None):
        self.net = net
        self.tau = tau
        self.v2 = getattr(net, 'obs_dim', 0) == 882
        gate = getattr(net, 'gate', None)
        self.fast = (not FULL_FORWARD and gate is not None
                     and gate.partition(':')[0] in _FAST_KINDS)

    def logits(self, obs, mask):
        x = torch.from_numpy(obs).unsqueeze(0)
        with torch.no_grad():
            if self.fast:
                return _hybrid_logits(self.net, x, mask)
            return self.net(x, mask)[0]

    def _obs(self, d):
        base = np.asarray(d.env.observe(), dtype=np.float32)
        if d.menv is None:
            # P: orchestrator._obs_for_net exactly (neutral raw)
            if not self.v2:
                return base
            return np.concatenate([base[:550], np.zeros(6, np.float32),
                                   np.asarray(d.env.observe_ext(), dtype=np.float32)])
        ctx = (np.zeros(6, np.float32) if d.zero_ctx
               else d.menv.match_ctx(d.seat))
        obs = np.concatenate([base, ctx])
        if self.v2:
            obs = np.concatenate([obs, np.asarray(d.env.observe_ext(), dtype=np.float32)])
        return obs

    def act(self, d):
        mask = torch.zeros((1, 52), dtype=torch.bool)
        mask[0, d.legal] = True
        logits = self.logits(self._obs(d), mask)
        if self.tau is None:
            return int(torch.argmax(logits, dim=1).item())
        z = logits[0].double()[d.legal].numpy() / self.tau
        p = np.exp(z - z.max())
        p /= p.sum()
        return int(d.legal[int(_rng(d.key).choice(len(d.legal), p=p))])


class ScriptAgent:
    def __init__(self, name, eps=None):
        self.name = name
        self.decide = _SCRIPT_DECIDE[name]
        self.eps = eps

    def act(self, d):
        log = d.log
        if d.passing:
            q = log.pass_queue.get(d.seat)
            if q is None:                                  # the seat's one pass decision
                hand = [a for a in d.legal]
                rng = _rng(d.key) if self.eps else None
                if rng is not None and rng.random() < self.eps:
                    q = [int(a) for a in rng.choice(hand, 3, replace=False)]
                else:
                    view = build_view(log, d.seat, hand, [], True, d.ctx)
                    q = [card_id(c) for c in self.decide(view)['cards']]
                log.pass_queue[d.seat] = q
            return q.pop(0)
        if self.eps:
            rng = _rng(d.key)
            if rng.random() < self.eps:
                return int(d.legal[int(rng.integers(len(d.legal)))])
        obs = np.asarray(d.env.observe(), dtype=np.float32)
        hand = [int(a) for a in np.flatnonzero(obs[:52] > 0.5)]
        if bool(obs[164] > 0.5) != log.hearts_broken:
            raise RuntimeError('view adapter: hearts-broken disagrees with the engine')
        view = build_view(log, d.seat, hand, d.legal, False, d.ctx)
        return card_id(self.decide(view)['card'])


_NET_CACHE = {}


def _load_net(spec):
    if spec not in _NET_CACHE:
        torch.set_num_threads(1)
        if spec == 'v3m7':
            net = _LegacySeat(torch.jit.load(NEUTRAL_OPPONENT))
        elif spec == 'v4m10':
            net = _V4Seat(torch.jit.load(V4_ANCHOR))
        elif spec == 'v5m_early':
            net = net_from_checkpoint(EARLY_V5M)
        else:
            net = net_from_checkpoint(spec)
        net.eval()
        _NET_CACHE[spec] = net
    return _NET_CACHE[spec]


def make_agent(spec):
    """'v3m7', 'rules~', ... (a member, '~' = noise variant) or a checkpoint
    path (a candidate/reference net, argmax)."""
    noisy = spec.endswith('~')
    name = spec[:-1] if noisy else spec
    if name in MEMBERS:
        if MEMBERS[name][2] == 'script':
            return ScriptAgent(name, EPSILON if noisy else None)
        return NetAgent(_load_net(name), TAU if noisy else None)
    if noisy:
        raise ValueError(f'noise variant of a non-member: {spec}')
    return NetAgent(_load_net(spec))


# ---------------------------------------------------------------------------
# Seating schedule (§5)
# ---------------------------------------------------------------------------
class Schedule:
    """Blocks of 3F tables for F families: F homogeneous tables (one per
    family, three seats of one member slot) and 2F mixed tables (the cyclic
    triples {f, f+1, f+2}, twice), so every family fills exactly 9 of the
    block's 9F opponent seats. A member slot is (member, base|variant);
    a family's homogeneous tables and its mixed seats each cycle through its
    slots in order, so base and variant (and the members of a family) split
    the family's share evenly. Table order and the order of the three
    opponents round the table are shuffled per block by a seeded generator."""

    def __init__(self, families=None, seed=0):
        families = families or DEFAULT_FAMILIES
        self.names = sorted(families)
        F = len(self.names)
        if F < 3:
            raise ValueError('the schedule needs at least 3 families (§6 A4 minimum)')
        self.slots = {f: [m + v for m in families[f] for v in ('', '~')]
                      for f in self.names}
        self.F, self.B = F, 3 * F
        self.seed = int(seed)
        self._cache = {}

    def _block(self, b):
        if b in self._cache:
            return self._cache[b]
        F = self.F
        rng = _rng((self.seed, 0x5C4ED, b))
        tables = [('h', f) for f in range(F)]
        tables += [('m', (f, (f + 1) % F, (f + 2) % F)) for f in range(F)] * 2
        order = rng.permutation(len(tables))
        used = {f: 0 for f in range(F)}
        out = []
        for t in order:
            kind, arg = tables[t]
            if kind == 'h':
                fam = self.names[arg]
                slot = self.slots[fam][b % len(self.slots[fam])]
                seats = [slot] * 3
            else:
                seats = []
                for f in arg:
                    fam = self.names[f]
                    k = b * 6 + used[f]
                    used[f] += 1
                    seats.append(self.slots[fam][k % len(self.slots[fam])])
                seats = [seats[i] for i in rng.permutation(3)]
            out.append(seats)
        if len(self._cache) > 64:
            self._cache.clear()
        self._cache[b] = out
        return out

    def table(self, idx):
        """The three opponents of unit idx, in seat order after the
        candidate seat (left, across, right of it)."""
        return list(self._block(idx // self.B)[idx % self.B])

    def family_of(self, slot):
        name = slot.rstrip('~')
        for f in self.names:
            if any(s.rstrip('~') == name for s in self.slots[f]):
                return f
        raise KeyError(slot)


def seating(schedule, idx):
    seat = idx % 4
    opp = schedule.table(idx)
    specs = [None] * 4
    for k in range(3):
        specs[(seat + 1 + k) % 4] = opp[k]
    return seat, specs


# ---------------------------------------------------------------------------
# Playing
# ---------------------------------------------------------------------------
def _deal_hash(env):
    """Hash of the four dealt hands (absolute seats), read at deal start."""
    p = env.get_current_player()
    own = np.asarray(env.observe(), dtype=np.float32)[:52] > 0.5
    opp = np.asarray(env.observe_opponent_hands(), dtype=np.float32) > 0.5
    hands = [None] * 4
    hands[p] = own
    for k in range(3):
        hands[(p + 1 + k) % 4] = opp[k * 52:(k + 1) * 52]
    return hashlib.sha1(np.packbits(np.stack(hands)).tobytes()).hexdigest()[:12]


def _play_one_deal(env, menv, agents, key0, deal_no, zero_seat, ctx):
    """Play the deal currently dealt in env to its end; returns
    (round scores, decision counts per seat). menv is None for P."""
    log = DealLog(env.get_pass_direction())
    step = 0
    counts = [0, 0, 0, 0]
    while True:
        cp = env.get_current_player()
        passing = env.is_passing()
        legal = [int(a) for a in env.get_legal_actions() if a != -1]
        d = Decision()
        d.env, d.menv, d.seat, d.passing, d.legal = env, menv, cp, passing, legal
        d.key = (key0, deal_no, cp, step)
        d.zero_ctx = (cp == zero_seat)
        d.log, d.ctx = log, ctx
        a = agents[cp].act(d)
        if a not in legal:                                  # null F3
            raise RuntimeError(f'illegal action {a} by seat {cp} (legal {legal})')
        log.record(cp, a, passing)
        counts[cp] += 1
        step += 1
        if menv is None:
            if env.step(a).done:
                return np.asarray(env.get_round_scores(), dtype=np.int64), counts
        else:
            deal_done, _, round_scores = menv.step(a)
            if deal_done:
                return round_scores.astype(np.int64), counts
        if not passing and not log.trick['cards'] and env.get_current_player() != log.trick['leader']:
            raise RuntimeError('view adapter: trick winner disagrees with the engine')


def _moon_seat(scores):
    s = np.sort(scores)
    return int(np.argmin(scores)) if (s[0] == 0 and np.all(s[1:] == 26)) else -1


def play_p_chunk(cand, ref, schedule, block_seed, chunk, n_units, chunk_size):
    """Run P, one chunk: deals chunk*chunk_size .. +n_units, one HeartsEnv
    per arm seeded block_seed + P_SEED_OFFSET + chunk (the neutral raw loop)."""
    env_seed = block_seed + P_SEED_OFFSET + chunk
    envs = {'a': hearts_env.HeartsEnv(seed=env_seed), 'b': hearts_env.HeartsEnv(seed=env_seed)}
    rows = []
    for i in range(n_units):
        idx = chunk * chunk_size + i
        row = {'i': idx}
        for arm, test in (('a', cand), ('b', ref)):
            seat, specs = seating(schedule, idx)
            specs[seat] = test
            agents = [make_agent(s) for s in specs]
            env = envs[arm]
            env.reset()
            h = _deal_hash(env)
            ctx = {'scores': [0, 0, 0, 0], 'target': None, 'deal_number': 0, 'dealer': idx % 4}
            pts, counts = _play_one_deal(env, None, agents, env_seed, i, -1, ctx)
            row[arm] = {'seat': seat, 'specs': specs[:seat] + ['*'] + specs[seat + 1:],
                        'h': h, 'pts': pts.tolist(), 'moon': _moon_seat(pts), 'n': counts}
        rows.append(row)
    return rows


def play_match(menv, agents, key0, zero_seat, start_dealer):
    menv.reset_match()
    hashes, moons, counts = [], [], [0, 0, 0, 0]
    while True:
        h = _deal_hash(menv.env)
        dn = menv.deals_played
        ctx = {'scores': [int(x) for x in menv.match_scores], 'target': TARGET,
               'deal_number': dn, 'dealer': (start_dealer + dn) % 4}
        pts, c = _play_one_deal(menv.env, menv, agents, key0, dn, zero_seat, ctx)
        hashes.append(h)
        moons.append(_moon_seat(pts))
        counts = [x + y for x, y in zip(counts, c)]
        if menv.match_over:
            return {'place': menv.placements().tolist(),
                    'final': [int(x) for x in menv.match_scores],
                    'deals': menv.deals_played, 'moons': moons, 'h': hashes, 'n': counts}


def play_match_chunk(run, cand, ref, schedule, block_seed, chunk, n_units, chunk_size):
    """Runs L and Z, one chunk: match idx plays MatchEnv(seed = block_seed +
    M_SEED_OFFSET + idx) for each arm (match_eval's loop). L and Z use the
    same seeds and schedule, so they pair by match (G4)."""
    rows = []
    for i in range(n_units):
        idx = chunk * chunk_size + i
        mseed = block_seed + M_SEED_OFFSET + idx
        row = {'i': idx}
        for arm, test in (('a', cand), ('b', ref)):
            seat, specs = seating(schedule, idx)
            specs[seat] = test
            agents = [make_agent(s) for s in specs]
            out = play_match(MatchEnv(seed=mseed), agents, mseed,
                             seat if run == 'Z' else -1, idx % 4)
            out['seat'] = seat
            out['specs'] = specs[:seat] + ['*'] + specs[seat + 1:]
            row[arm] = out
        rows.append(row)
    return rows


# ---------------------------------------------------------------------------
# Chunks on disk
# ---------------------------------------------------------------------------
def chunk_path(out_dir, run, chunk):
    return os.path.join(out_dir, f'{run}_{chunk:05d}.jsonl')


def run_chunk(job):
    """One worker job; module-level for multiprocessing (spawn)."""
    run, cand, ref, families, sched_seed, block_seed, chunk, n_units, chunk_size, out_dir = job
    torch.set_num_threads(1)
    schedule = Schedule(families, sched_seed)
    t0 = time.time()
    if run == 'P':
        rows = play_p_chunk(cand, ref, schedule, block_seed, chunk, n_units, chunk_size)
    else:
        rows = play_match_chunk(run, cand, ref, schedule, block_seed, chunk, n_units, chunk_size)
    os.makedirs(out_dir, exist_ok=True)
    path = chunk_path(out_dir, run, chunk)
    tmp = path + '.tmp'
    with open(tmp, 'w', newline='\n') as f:
        for r in rows:
            f.write(json.dumps(r, separators=(',', ':')) + '\n')
    os.replace(tmp, path)
    return chunk, len(rows), time.time() - t0
