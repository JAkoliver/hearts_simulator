"""Judge calibration check (docs/judge_calibration_prereg.md, signed
2026-12-14 00:35 PST): reader, null contracts and the registered analysis.

Calib units (equity_data/judge_calib/units/uNNN.cal, SearchEval
--judge-calib) replay T0 Part A unit by unit. For every picked decision they
carry, per legal card, the realized outcome of forcing that card on the TRUE
deal and finishing it in three worlds: F1 (the judge's own rollout policy
and equity scoring: E1 equity, P1 deal points), F2 (the r14 screen's field:
v6.2 at the seat, v3-m7 anchors: P2 deal points), F0 (the actual table:
E0, P0). Gains are reported so higher = better: equity as is, points negated.

  python judge_calib.py nulls --json equity_data/judge_calib/nulls.json
        N1, N4, N5 and, on the units present, N2, N3, N6; N7 on u000.
        Reads no gain of any card.
  python judge_calib.py run --nulls equity_data/judge_calib/nulls.json \
        --json equity_data/judge_calib/readout.json
        Re-checks N2, N3, N6 on all 48 units, then the registered readout.
"""
import argparse
import csv
import ctypes
import glob
import hashlib
import json
import math
import os
import sys
import time

import numpy as np

PARTA = 'equity_data/t0_audit/partA'
UNITS = 'equity_data/judge_calib/units'
OUT = 'equity_data/judge_calib'
N_UNITS = 48
EXPECT = {'D': 10234, 'LEAD': 2760, 'QS-HAND': 1608}
T0_MEAN_L = 0.00384           # T0 headline (information_audit_t0_results.md), for the consistency line
CARRIER_NULLS = 'equity_data/carrier_check/nulls.json'
N4_SEED, N4_DEALS = 5_570_000, 200
V62_PTH = 'equity_data/exploiter_r11/r11_E50_ensemble.pth'
ANCHOR = 'legacy_v3_pass238/hearts_ai_grandmaster_v3_milestone7.pt'
BOOT_N, BOOT_SEED = 2000, 20261215
ALPHA = 0.05
N6_PER_UNIT = 50
N7_MIN_SHARE = 0.10

CAL = np.dtype([
    ('did', '<u4'), ('sid', '<u4'), ('match', '<u2'), ('deal', 'u1'), ('seat', 'u1'),
    ('gate_lo', 'u1'), ('gate_hi', 'u1'), ('n6', 'u1'), ('pad', 'u1'), ('n_legal', '<u2'),
    ('act_champ', '<i2'), ('act_arma', '<i2'), ('act_b1', '<i2'), ('act_ens', '<i2'),
    ('pad2', '<u2'), ('pmax', '<f4'), ('totals', '<f4', (4,)), ('actual', '<f4', (4,)),
    ('obs', '<f4', (882,)), ('mask', 'u1', (52,)),
    ('E1', '<f4', (52,)), ('P1', '<f4', (52,)), ('P2', '<f4', (52,)),
    ('E0', '<f4', (52,)), ('P0', '<f4', (52,)),
])
assert CAL.itemsize == 4684, CAL.itemsize
WORLDS = ('F1E', 'F1P', 'F2P', 'F0E', 'F0P')
FIELD = {'F1E': ('E1', 1.0), 'F1P': ('P1', -1.0), 'F2P': ('P2', -1.0),
         'F0E': ('E0', 1.0), 'F0P': ('P0', -1.0)}


def lowpri():
    if os.name == 'nt' and not os.environ.get('HEARTS_NO_LOWPRI'):
        k = ctypes.windll.kernel32
        k.SetPriorityClass(k.GetCurrentProcess(), 0x00004000)   # BELOW_NORMAL


def log(msg):
    print(f'[{time.strftime("%H:%M:%S")}] {msg}', flush=True)


def md5(path):
    h = hashlib.md5()
    with open(path, 'rb') as f:
        for chunk in iter(lambda: f.read(1 << 20), b''):
            h.update(chunk)
    return h.hexdigest()


def load_cal(path):
    raw = open(path, 'rb').read()
    assert raw[:4] == b'CAL1', path
    assert int(np.frombuffer(raw[6:8], dtype='<u2')[0]) == CAL.itemsize
    n = (len(raw) - 32) // CAL.itemsize
    assert 32 + n * CAL.itemsize == len(raw), f'{path}: trailing bytes'
    return np.frombuffer(raw[32:], dtype=CAL).copy(), int(np.frombuffer(raw[8:12], dtype='<u4')[0])


def load_tbk_seed0(path):
    from threat_bank import REC
    raw = open(path, 'rb').read()
    base = int(np.frombuffer(raw[8:12], dtype='<u4')[0])
    n = (len(raw) - 32) // REC.itemsize
    r = np.frombuffer(raw[32:32 + n * REC.itemsize], dtype=REC)
    return r[(r['search_seed'] % 8) == 0], base


# ---------------------------------------------------------------- null contracts
def n1():
    a = open(f'{OUT}/n1_u000.tbk', 'rb').read()
    b = open(f'{PARTA}/u000.tbk', 'rb').read()
    from threat_bank import REC
    n_rec = (len(a) - 32) // REC.itemsize
    ok = n_rec == 60 and len(a) == 32 + 60 * REC.itemsize and a == b[:len(a)]
    return {'records': n_rec, 'bytes': len(a), 'prefix_equal': a == b[:len(a)], 'pass': ok}


def guard_stats(u):
    """The unit's exact-argmax guard report lines (SearchEval stdout)."""
    for p in (f'{UNITS}/u{u:03d}.log', f'{OUT}/probe_u{u:03d}.log'):
        if os.path.exists(p):
            out = {}
            for line in open(p, errors='replace'):
                if line.startswith('guard '):
                    f = line.split()
                    out[f[1]] = {f[i]: float(f[i + 1]) for i in range(2, len(f) - 1, 2)}
            if out:
                return out
    return None


def n2_n3_n6(u):
    """Replay identity with Part A, history reproduction, true-hands consistency."""
    c, cbase = load_cal(f'{UNITS}/u{u:03d}.cal')
    t, tbase = load_tbk_seed0(f'{PARTA}/u{u:03d}.tbk')
    res = {'unit': u, 'cal': int(len(c)), 'tbk_states': int(len(t)), 'base_equal': cbase == tbase}
    ok2 = cbase == tbase and len(c) == len(t)
    if ok2:
        did_t = (t['search_seed'].astype(np.int64) // 64) - tbase // 64
        checks = {
            'sid': np.array_equal(c['sid'], t['state_id']),
            'did': np.array_equal(c['did'].astype(np.int64), did_t),
        }
        for f in ('match', 'deal', 'seat', 'gate_lo', 'gate_hi', 'act_champ', 'act_arma',
                  'act_b1', 'pmax'):
            checks[f] = c[f].tobytes() == t[f].astype(c[f].dtype).tobytes() if f != 'pmax' \
                else c['pmax'].tobytes() == t['pmax'].tobytes()
        checks['act_ens'] = np.array_equal(c['act_ens'], t['act_ens'])
        checks['n_legal'] = np.array_equal(c['n_legal'], t['n_legal'])
        checks['totals'] = c['totals'].tobytes() == t['totals'].tobytes()
        checks['obs'] = c['obs'].tobytes() == t['obs'].tobytes()
        checks['mask'] = c['mask'].tobytes() == t['mask'].tobytes()
        res['n2_fields'] = {k: bool(v) for k, v in checks.items()}
        ok2 = all(checks.values())
    res['n2'] = bool(ok2)
    idx = np.arange(len(c))
    p0 = c['P0'][idx, c['act_ens']]
    act = c['actual'][idx, c['seat']]
    res['n3_mismatch'] = int((p0 != act).sum())
    res['n3'] = res['n3_mismatch'] == 0 and len(c) > 0
    tested = int((c['n6'] != 0).sum())
    res['n6_tested'], res['n6_fail'] = tested, int((c['n6'] == 2).sum())
    res['n6'] = tested == min(N6_PER_UNIT, len(c)) and res['n6_fail'] == 0
    res['guard'] = guard_stats(u)
    return res


def n4():
    """Python neutral_raw_eval seats vs the C++ F2 seats, same 200 deals."""
    import torch
    import hearts_env
    from hearts_net import net_from_checkpoint
    from orchestrator import play_round, _LegacySeat
    torch.set_num_threads(1)
    cpp = list(csv.DictReader(open(f'{OUT}/n4_cpp.csv')))
    assert len(cpp) == N4_DEALS
    base = net_from_checkpoint(V62_PTH).eval()
    neutral = _LegacySeat(torch.jit.load(ANCHOR)).eval()
    env = hearts_env.HeartsEnv(seed=N4_SEED)
    mism, seat_mism = 0, 0
    for i in range(N4_DEALS):
        seat = i % 4
        seats = [neutral] * 4
        seats[seat] = base
        sc = list(play_round(env, seats))
        row = [int(cpp[i][f's{k}']) for k in range(4)]
        mism += int(sc != row)
        seat_mism += int(sc[seat] != row[seat])
    return {'deals': N4_DEALS, 'seed': N4_SEED, 'deal_mismatches': mism,
            'seat_point_mismatches': seat_mism, 'pass': mism == 0}


def states_and_b(device):
    """Carrier check's D states and its four action vectors (N5)."""
    import carrier_check as cc
    S = cc.states()
    acts = {'a': S['arma'], 'champ': S['champ']}
    for x, dim in (('b', 882), ('c', 556)):
        net = cc.load_arm(x, device)
        acts[x], _ = cc.argmax(net, S['obs'][:, :dim], S['mask'], device)
        del net
    amd5 = hashlib.md5(np.stack([acts[k] for k in ('champ', 'a', 'b', 'c')]).tobytes()).hexdigest()
    return S, acts, amd5


def n7(u=0):
    c, _ = load_cal(f'{UNITS}/u{u:03d}.cal')
    out = {}
    for w in ('E1', 'P1', 'P2'):
        v = c[w].astype(np.float64)
        rng = np.nanmax(v, axis=1) - np.nanmin(v, axis=1)
        out[w] = float((rng > 0).mean())
    out['pass'] = all(out[w] > N7_MIN_SHARE for w in ('E1', 'P1', 'P2'))
    return out


def nulls(out_json):
    t_all = time.time()
    res = {'script_md5': md5(__file__)}
    ok = {}
    res['n1'] = n1(); ok['N1'] = res['n1']['pass']
    log(f'N1 {"PASS" if ok["N1"] else "FAIL"}: {res["n1"]}')
    present = [u for u in range(N_UNITS) if os.path.exists(f'{UNITS}/u{u:03d}.cal')]
    per = [n2_n3_n6(u) for u in present]
    res['units_checked'] = present
    res['per_unit'] = per
    ok['N2'] = bool(per) and all(r['n2'] for r in per)
    ok['N3'] = bool(per) and all(r['n3'] for r in per)
    ok['N6'] = bool(per) and all(r['n6'] for r in per)
    log(f'N2 {ok["N2"]} N3 {ok["N3"]} N6 {ok["N6"]} on units {present}')
    t = time.time()
    res['n4'] = n4(); ok['N4'] = res['n4']['pass']
    res['n4']['seconds'] = round(time.time() - t, 1)
    log(f'N4 {"PASS" if ok["N4"] else "FAIL"}: {res["n4"]}')
    t = time.time()
    device = json.load(open(CARRIER_NULLS))['device']
    _, _, amd5 = states_and_b(device)
    want = json.load(open(CARRIER_NULLS))['actions_md5']
    res['n5'] = {'device': device, 'actions_md5': amd5, 'carrier_check': want,
                 'pass': amd5 == want, 'seconds': round(time.time() - t, 1)}
    ok['N5'] = res['n5']['pass']
    log(f'N5 {"PASS" if ok["N5"] else "FAIL"}: {amd5} vs {want}')
    if 0 in present:
        res['n7'] = n7(0); ok['N7'] = res['n7']['pass']
        log(f'N7 {"PASS" if ok["N7"] else "FAIL"}: {res["n7"]}')
    else:
        ok['N7'] = False
    res['ok'] = ok
    res['all_pass'] = all(ok.values())
    res['seconds_total'] = round(time.time() - t_all, 1)
    txt = json.dumps(res, indent=1)
    if out_json:
        open(out_json, 'w').write(txt + '\n')
    log(f'ALL PASS {res["all_pass"]}')
    return res['all_pass']


# ---------------------------------------------------------------- analysis
def cmean(x, cl):
    from t0_audit import cmean as _c
    return _c(x, cl)


def p_one_sided(mu, se):
    return None if not se else 0.5 * math.erfc((mu / se) / math.sqrt(2))


def holm(ps, alpha=ALPHA):
    order = sorted(range(len(ps)), key=lambda i: ps[i])
    rej = [False] * len(ps)
    for k, i in enumerate(order):
        if ps[i] <= alpha / (len(ps) - k):
            rej[i] = True
        else:
            break
    return rej


def cluster_sums(vals, cl_idx, G):
    return np.bincount(cl_idx, weights=vals, minlength=G)


def boot_ratio(num, den, cl_idx, G, rng):
    """Percentile CI of sum(num)/sum(den) under match-cluster resampling."""
    sn, sd = cluster_sums(num, cl_idx, G), cluster_sums(den, cl_idx, G)
    out = np.empty(BOOT_N)
    for b in range(BOOT_N):
        w = np.bincount(rng.integers(0, G, G), minlength=G)
        out[b] = (w @ sn) / (w @ sd)
    return float(np.percentile(out, 2.5)), float(np.percentile(out, 97.5))


def run(nulls_json, out_json):
    t_all = time.time()
    nj = json.load(open(nulls_json))
    assert nj['all_pass'], 'null contracts did not all pass - halt'
    per = [n2_n3_n6(u) for u in range(N_UNITS)]
    bad = [r['unit'] for r in per if not (r['n2'] and r['n3'] and r['n6'])]
    assert not bad, f'N2/N3/N6 fail on units {bad} - halt'
    log('N2, N3, N6 pass on all 48 units')

    device = json.load(open(CARRIER_NULLS))['device']
    S, acts, amd5 = states_and_b(device)
    assert amd5 == nj['n5']['actions_md5'], 'arm b actions changed since the nulls - halt'
    n = len(S['champ'])
    assert n == EXPECT['D']

    # align calib D records with carrier_check's D order: (file index, state id)
    cal = []
    for u in range(N_UNITS):
        c, _ = load_cal(f'{UNITS}/u{u:03d}.cal')
        cal.append(c[c['gate_lo'] == 0])
    C = np.concatenate(cal)
    fi_c = np.concatenate([np.full(len(x), u) for u, x in enumerate(cal)])
    assert len(C) == n
    assert all(int(fi_c[i]) == S['cluster'][i][0] for i in range(n))
    assert np.array_equal(C['act_champ'].astype(np.int64), S['champ'])
    assert C['obs'].tobytes() == S['obs'].tobytes()

    idx = np.arange(n)
    qa, qb = S['qa'], S['qb']
    qa_m = np.where(S['mask'], qa, -np.inf)
    qb_m = np.where(S['mask'], qb, -np.inf)
    JA, JB = qa_m.argmax(1), qb_m.argmax(1)
    c = S['champ']
    L = 0.5 * ((qb[idx, JA] - qb[idx, c]) + (qa[idx, JB] - qa[idx, c]))
    Qbar = 0.5 * (qa + qb)
    pred = {'J': L, 'b': Qbar[idx, acts['b']] - Qbar[idx, c], 'a': Qbar[idx, acts['a']] - Qbar[idx, c]}

    R = {w: C[f].astype(np.float64) * s for w, (f, s) in FIELD.items()}
    for w in WORLDS:
        for x in (c, JA, JB, acts['a'], acts['b']):
            assert np.isfinite(R[w][idx, x]).all(), f'{w}: realized NaN on a compared card - halt'
    G = {}
    for w in WORLDS:
        r = R[w]
        G[(w, 'J')] = 0.5 * ((r[idx, JA] - r[idx, c]) + (r[idx, JB] - r[idx, c]))
        G[(w, 'b')] = r[idx, acts['b']] - r[idx, c]
        G[(w, 'a')] = r[idx, acts['a']] - r[idx, c]

    cl = S['cluster']
    keys = sorted(set(cl))
    kidx = {k: i for i, k in enumerate(keys)}
    cl_idx = np.array([kidx[k] for k in cl])
    NG = len(keys)
    rng = np.random.default_rng(BOOT_SEED)
    lead, qs = S['LEAD'], S['QS-HAND']
    bins = {'D': np.ones(n, bool), 'LEAD': lead, 'QS-HAND': qs, 'REST': ~lead & ~qs}

    res = {'script_md5': md5(__file__), 'nulls_json': nulls_json, 'actions_md5': amd5,
           'n': n, 'clusters': NG, 'mean_L_consistency': {'here': float(L.mean()), 't0': T0_MEAN_L}}

    # primary
    gF1E, gF1P, gF2P = G[('F1E', 'J')], G[('F1P', 'J')], G[('F2P', 'J')]
    kappa = float(gF1E.sum() / L.sum())
    lo, hi = boot_ratio(gF1E, L, cl_idx, NG, rng)
    band = 'TRACKS' if lo >= 0.5 else ('FAILS' if hi <= 0.25 else 'PARTIAL')
    res['T1'] = {'kappa': kappa, 'ci95': [lo, hi], 'band': band,
                 'G_F1E_J': cmean(gF1E, cl), 'mean_L': float(L.mean())}
    tests = {}
    for name, g in (('T2', gF1P), ('T3', gF2P)):
        mu, se = cmean(g, cl)
        tests[name] = {'mean_pts_saved': mu, 'se': se, 'z': mu / se, 'p_one_sided': p_one_sided(mu, se)}
    rej = holm([tests['T2']['p_one_sided'], tests['T3']['p_one_sided']])
    for name, r in zip(('T2', 'T3'), rej):
        tests[name]['holm_rejects'] = bool(r)
        tests[name]['read'] = ('positive' if r else
                               'negative' if tests[name]['z'] <= -1.645 else 'inconclusive')
    res['T2'], res['T3'] = tests['T2'], tests['T3']
    t2p, t3p = tests['T2']['read'] == 'positive', tests['T3']['read'] == 'positive'
    if band == 'FAILS':
        reading = 'R-D'
    elif band == 'PARTIAL':
        reading = 'R-E'
    elif not t2p:
        reading = 'R-C'
    elif not t3p:
        reading = 'R-B'
    else:
        reading = 'R-A'
    res['reading'] = reading
    if band == 'PARTIAL':
        res['reading_conditional'] = ('R-C' if not t2p else 'R-B' if not t3p else 'R-A')

    # secondary
    sec = {}
    for x in ('J', 'b', 'a'):
        for w in WORLDS:
            for bn, m in bins.items():
                clb = [cl[i] for i in np.where(m)[0]]
                mu, se = cmean(G[(w, x)][m], clb)
                sec[f'{x}|{w}|{bn}'] = {'n': int(m.sum()), 'mean': mu, 'se': se,
                                        'z': None if not se else mu / se,
                                        'pred_equity': float(pred[x][m].mean())}
    res['secondary_gains'] = sec
    kb = {}
    for bn in ('LEAD', 'QS-HAND', 'REST'):
        m = bins[bn]
        sub_idx = np.unique(cl_idx[m], return_inverse=True)[1]
        lo2, hi2 = boot_ratio(gF1E[m], L[m], sub_idx, int(sub_idx.max()) + 1, rng)
        kb[bn] = {'kappa': float(gF1E[m].sum() / L[m].sum()), 'ci95': [lo2, hi2]}
    res['kappa_by_bin'] = kb

    # ranking slope: within-state deviations over all legal cards, seed B instruments seed A
    mask = S['mask']
    cnt = mask.sum(1, keepdims=True)
    def dev(v):
        v = np.where(mask, v, 0.0)
        return np.where(mask, v - v.sum(1, keepdims=True) / cnt, 0.0)
    xa, xb = dev(np.nan_to_num(qa)), dev(np.nan_to_num(qb))
    slopes = {}
    for w in ('F1E', 'F1P', 'F2P'):
        y = dev(np.nan_to_num(R[w]))
        for bn in ('D', 'LEAD'):
            m = bins[bn]
            num = (y * xb).sum(1)[m]
            den = (xa * xb).sum(1)[m]
            sub_idx = np.unique(cl_idx[m], return_inverse=True)[1]
            lo3, hi3 = boot_ratio(num, den, sub_idx, int(sub_idx.max()) + 1, rng)
            slopes[f'{w}|{bn}'] = {'beta_iv': float(num.sum() / den.sum()), 'ci95': [lo3, hi3],
                                   'units': 'gain per judge-equity unit'}
    res['ranking_slope'] = slopes
    diff_c = (JA != c) | (JB != c)
    res['share_J_ne_c'] = float(diff_c.mean())
    res['share_J_ne_c_and_realized_differs'] = {
        w: float((diff_c & ((R[w][idx, JA] != R[w][idx, c]) | (R[w][idx, JB] != R[w][idx, c]))).mean())
        for w in WORLDS}
    res['seconds_total'] = round(time.time() - t_all, 1)
    txt = json.dumps(res, indent=1)
    if out_json:
        open(out_json, 'w').write(txt + '\n')
    print(txt)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('cmd', choices=['nulls', 'run'])
    ap.add_argument('--json', default=None)
    ap.add_argument('--nulls', default=f'{OUT}/nulls.json')
    a = ap.parse_args()
    lowpri()
    if a.cmd == 'nulls':
        sys.exit(0 if nulls(a.json) else 1)
    run(a.nulls, a.json)


if __name__ == '__main__':
    main()
