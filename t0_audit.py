"""T0 information audit - Part A readout (docs/information_audit_t0_prereg.md §3, §5).

    python t0_audit.py partA <dir-with-u*.tbk> [--json out.json]

Reads `--bank-select all` threat-bank files (two seeds per state, s = 0 is
seed A, s = 1 is seed B; see search_eval.cpp and threat_bank.py), and
computes, for D (gate_lo == 0) and G (gate_lo == 1) separately:
  - cross-fitted loss L = 1/2 [Q_B(argmax Q_A) - Q_B(champ)]
                        + 1/2 [Q_A(argmax Q_B) - Q_A(champ)]
  - headline H = mean L over D, SE clustered by match (file, match)
  - confirmed-loss rate: Q_A(a*) - Q_A(c) > 2 SE_A (a* = argmax Q_A) and
    Q_B(a*) > Q_B(c)
  - argmax disagreement rate (champ != argmax Q_A)
  - the registered bins (§3.4) with share of decisions, share of loss,
    mean L (clustered SE), confirmed rate, concentration
and applies the §5 reading: hot bins, and O3 (no hot bin, or UB95(H) <
0.001 equity per decision). O1/O2 need Part B and are joined in Part C.
"""
import argparse
import glob
import json
import os
import sys

import numpy as np

from threat_bank import REC, header

O3_THRESHOLD = 0.001          # signed 2026-12-12
QS = 36                        # card id of the queen of spades (suit*13 + rank-2; S = 2)


def load_pairs(paths):
    """One row per judged state with both seeds; cluster id per (file, match)."""
    rows = []
    for fi, p in enumerate(sorted(paths)):
        sel, key, _ = header(p)
        assert (sel, key) == (1, 1), f'{p}: not an all-mode, decision-keyed file'
        raw = open(p, 'rb').read()
        n = (len(raw) - 32) // REC.itemsize
        r = np.frombuffer(raw[32:32 + n * REC.itemsize], dtype=REC)
        by = {}
        for x in r:
            by.setdefault(int(x['state_id']), {})[int(x['search_seed']) % 8] = x
        for sid, d in by.items():
            if 0 in d and 1 in d:
                rows.append((fi, d[0], d[1]))
    return rows


def features(a):
    """Registered bin values (§3.4) from one record."""
    o, mask = a['obs'], a['mask'].astype(bool)
    hand = o[0:52] > 0.5
    table = o[52:104] > 0.5
    seen = o[104:156] > 0.5
    pos = int(np.argmax(o[160:164]))                      # cards already in the trick
    trick = 14 - int(hand.sum())
    if pos == 0:
        follow = 'lead (n/a)'
    else:
        led = np.where((o[608:660] > 0.5) & table)[0]
        led_suit = int(led[0]) // 13 if len(led) else -1
        has = led_suit >= 0 and hand[led_suit * 13:(led_suit + 1) * 13].any()
        follow = 'follows suit' if has else 'void (discard)'
    if hand[QS]:
        qs = 'in own hand'
    elif table[QS] or seen[QS]:
        qs = 'played or captured'
    else:
        qs = 'unseen'
    pts = int(table[39:52].sum()) + (13 if table[QS] else 0)
    alive = bool((o[873:876] > 0.5).any())
    top = float(np.max(a['totals']))
    nl = int(mask.sum())
    return {
        'trick number': '1' if trick == 1 else '2-4' if trick <= 4 else '5-8' if trick <= 8 else '9-13',
        'position in trick': ['lead', '2nd', '3rd', '4th'][pos],
        'following vs discarding': follow,
        'Q-spades status': qs,
        'points in current trick': '0' if pts == 0 else '>0',
        'hearts broken': 'yes' if o[164] > 0.5 else 'no',
        'opponent moon-alive (gate off)': 'at least one' if alive else 'none',
        'match stage (highest total)': '<50' if top < 50 else '50-79' if top < 80 else '>=80',
        'legal moves': '2' if nl == 2 else '3-4' if nl <= 4 else '>=5',
    }


def per_state(fi, a, b):
    ma, mb = a['mean'].astype(np.float64), b['mean'].astype(np.float64)
    m = a['mask'].astype(bool)
    qa = np.where(m, ma, -np.inf); qb = np.where(m, mb, -np.inf)
    c = int(a['act_champ'])
    sa, sb = int(np.argmax(qa)), int(np.argmax(qb))
    L = 0.5 * (mb[sa] - mb[c]) + 0.5 * (ma[sb] - ma[c])
    se_a = float(np.hypot(a['se'][sa], a['se'][c]))
    confirmed = (ma[sa] - ma[c]) > 2 * se_a and mb[sa] > mb[c]
    return {'cluster': (fi, int(a['match'])), 'L': float(L), 'confirmed': bool(confirmed),
            'disagree': sa != c, 'gate': int(a['gate_lo']), 'f': features(a)}


def cmean(x, cl):
    """Mean and match-clustered SE (CR0 with the G/(G-1) correction)."""
    x = np.asarray(x, dtype=np.float64)
    n = len(x)
    if n == 0:
        return None, None
    mu = float(x.mean())
    sums = {}
    for v, c in zip(x - mu, cl):
        sums[c] = sums.get(c, 0.0) + v
    g = len(sums)
    if g < 2:
        return mu, None
    var = sum(s * s for s in sums.values()) / n ** 2 * g / (g - 1)
    return mu, float(np.sqrt(var))


def summarize(S):
    L = [s['L'] for s in S]; cl = [s['cluster'] for s in S]
    mu, se = cmean(L, cl)
    return {'n': len(S), 'clusters': len(set(cl)), 'mean_L': mu, 'se': se,
            'ub95': None if se is None else mu + 1.96 * se,
            'confirmed_rate': float(np.mean([s['confirmed'] for s in S])) if S else None,
            'argmax_disagreement': float(np.mean([s['disagree'] for s in S])) if S else None}


def partA(d, out_json=None):
    paths = glob.glob(os.path.join(d, 'u*.tbk'))
    states = [per_state(*t) for t in load_pairs(paths)]
    D = [s for s in states if s['gate'] == 0]
    G = [s for s in states if s['gate'] == 1]
    res = {'files': len(paths), 'states': len(states), 'D': summarize(D), 'G': summarize(G)}
    total = sum(s['L'] for s in D)
    bins, hot = {}, []
    for axis in (D[0]['f'] if D else {}):
        bins[axis] = {}
        for val in sorted({s['f'][axis] for s in D}):
            B = [s for s in D if s['f'][axis] == val]
            sm = summarize(B)
            share_n = len(B) / len(D)
            share_L = sum(s['L'] for s in B) / total if total != 0 else None
            conc = share_L / share_n if share_L is not None else None
            sm.update({'share_decisions': share_n, 'share_loss': share_L, 'concentration': conc})
            is_hot = (conc is not None and conc >= 1.5 and share_L >= 0.10
                      and sm['se'] is not None and sm['mean_L'] > 2 * sm['se'])
            sm['hot'] = bool(is_hot)
            if is_hot:
                hot.append(f'{axis} = {val}')
            bins[axis][val] = sm
    res['bins'] = bins
    res['hot_bins'] = hot
    ub = res['D']['ub95']
    res['O3_flat'] = bool(not hot or (ub is not None and ub < O3_THRESHOLD))
    res['O3_threshold'] = O3_THRESHOLD
    txt = json.dumps(res, indent=1)
    print(txt)
    if out_json:
        open(out_json, 'w').write(txt + '\n')
    return res


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('cmd', choices=['partA'])
    ap.add_argument('dir')
    ap.add_argument('--json')
    a = ap.parse_args()
    partA(a.dir, a.json)
    sys.exit(0)
