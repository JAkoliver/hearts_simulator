"""Field split diagnostic (docs/field_split_prereg.md, signed 2026-12-14
12:16 PST): reader, null contracts, the M rule and the registered analysis.

Field split units (equity_data/field_split/units/uNNN.fsp, SearchEval
--field-split M) replay T0 Part A exactly as the judge calibration check's
units do. For every picked decision they carry, per legal card, world and
field, the deal points P and match equity E of forcing that card and
finishing the deal. Worlds: 0 = the true deal, 1..M-1 = the judge's own
belief-weighted samples (common to all fields and cards). Fields f:
  0 = F0 (seat table, opps table)    1 = F3 (seat screen, opps table)
  2 = F4 (seat table, opps anchors)  3 = F2 (seat screen, opps anchors)
Gains are points saved (-P), so higher = better for the deciding seat.

  python field_split.py nulls --json equity_data/field_split/nulls.json
        N1-N4, N6, N7 on the units present, N5 (u000 repeat). Reads no gain.
  python field_split.py mselect --json equity_data/field_split/m_select.json
        The §10 M rule on u000 (M0 = 32): variances only, never a mean.
  python field_split.py n5b --m M
        Nested-world check: the M-world u000 repeat equals the 32-world
        probe truncated to M. Reads no gain.
  python field_split.py run --nulls ... --mselect ... --json ...
        Re-checks N1-N4 on all 48 units, then the registered readout.
"""
import argparse
import hashlib
import json
import math
import os
import sys
import time

import numpy as np

import judge_calib as jc

CAL_UNITS = 'equity_data/judge_calib/units'
OUT = 'equity_data/field_split'
UNITS = f'{OUT}/units'
N_UNITS = 48
M0 = 32
M_GRID_FIT = (1, 2, 4, 8, 12, 16, 24, 32)
M_CHOICES = (8, 12, 16, 24, 32)
M_RATIO_SQ = 1.05 ** 2 - 1.0          # b/(a*M) <= 0.1025  <=>  SE(M)/SE(inf) <= 1.05
N4_PER_UNIT = 50
N7_MIN_SHARE = 0.10
ALPHA = 0.05
FIELDS = ('F0', 'F3', 'F4', 'F2')     # record order f = 0..3


def fsp_dtype(m):
    dt = np.dtype([
        ('did', '<u4'), ('sid', '<u4'), ('match', '<u2'), ('deal', 'u1'), ('seat', 'u1'),
        ('gate_lo', 'u1'), ('gate_hi', 'u1'), ('n4', 'u1'), ('M', 'u1'), ('n_legal', '<u2'),
        ('act_champ', '<i2'), ('act_arma', '<i2'), ('act_b1', '<i2'), ('act_ens', '<i2'),
        ('pad2', '<u2'), ('pmax', '<f4'), ('totals', '<f4', (4,)), ('actual', '<f4', (4,)),
        ('whash', '<u8'), ('obs', '<f4', (882,)), ('mask', 'u1', (52,)),
        ('P', 'i1', (4, m, 52)), ('E', '<f4', (4, m, 52)),
    ])
    assert dt.itemsize == 3652 + 1040 * m, dt.itemsize
    return dt


def load_fsp(path):
    raw = open(path, 'rb').read()
    assert raw[:4] == b'FSP1', path
    m = raw[20]
    rsz = int(np.frombuffer(raw[24:28], dtype='<u4')[0])
    dt = fsp_dtype(m)
    assert rsz == dt.itemsize
    n = (len(raw) - 32) // rsz
    assert 32 + n * rsz == len(raw), f'{path}: trailing bytes'
    hdr = {'base': int(np.frombuffer(raw[8:12], dtype='<u4')[0]), 'M': m,
           'offset': int(np.frombuffer(raw[28:32], dtype='<u4')[0])}
    return np.frombuffer(raw[32:], dtype=dt).copy(), hdr


def guard_stats(u):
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


# ---------------------------------------------------------------- null contracts
def unit_nulls(u, expect_m=None):
    """N1 replay vs the calibration .cal, N2 corners, N3 history, N4 world samples."""
    r, hdr = load_fsp(f'{UNITS}/u{u:03d}.fsp')
    c, cbase = jc.load_cal(f'{CAL_UNITS}/u{u:03d}.cal')
    res = {'unit': u, 'M': hdr['M'], 'states': int(len(r)), 'cal_states': int(len(c))}
    ok1 = hdr['base'] == cbase and len(r) == len(c) and (expect_m is None or hdr['M'] == expect_m)
    if ok1:
        chk = {}
        for f in ('did', 'sid', 'match', 'deal', 'seat', 'gate_lo', 'gate_hi', 'n_legal',
                  'act_champ', 'act_arma', 'act_b1', 'act_ens', 'pmax', 'totals', 'actual',
                  'obs', 'mask'):
            chk[f] = r[f].tobytes() == c[f].astype(r[f].dtype).tobytes()
        res['n1_fields'] = chk
        ok1 = all(chk.values())
    res['n1'] = bool(ok1)
    legal = c['mask'].astype(bool)
    p_f0 = r['P'][:, 0, 0, :].astype(np.float32)
    p_f2 = r['P'][:, 3, 0, :].astype(np.float32)
    e_f0 = r['E'][:, 0, 0, :]
    n2 = (len(r) == len(c) and
          np.array_equal(p_f0[legal], c['P0'][legal]) and
          np.array_equal(p_f2[legal], c['P2'][legal]) and
          e_f0[legal].tobytes() == c['E0'][legal].tobytes() and
          bool((r['P'][~np.broadcast_to(legal[:, None, None, :], r['P'].shape)] == -1).all()))
    res['n2'] = bool(n2)
    idx = np.arange(len(r))
    res['n3_mismatch'] = int((r['P'][idx, 0, 0, r['act_ens']] != r['actual'][idx, r['seat']]).sum())
    res['n3'] = res['n3_mismatch'] == 0 and len(r) > 0
    tested = int((r['n4'] != 0).sum())
    res['n4_tested'], res['n4_fail'] = tested, int((r['n4'] == 2).sum())
    need = min(N4_PER_UNIT, len(r)) if hdr['M'] > 1 else 0
    res['n4'] = tested == need and res['n4_fail'] == 0
    res['guard'] = guard_stats(u)
    g = res['guard'] or {}
    res['n6'] = (set(g) == {'diag', 'screen', 'anchor'} and
                 all(v['verify_argmax_mismatch'] == 0 and v['maxdiff'] <= 1e-3 for v in g.values()))
    return res


def n5_repeat():
    """u000 run twice (the repeat stops after 20 states): byte-identical prefix."""
    a = open(f'{UNITS}/u000.fsp', 'rb').read()
    b = open(f'{OUT}/n5_u000_repeat.fsp', 'rb').read()
    _, hdr = load_fsp(f'{OUT}/n5_u000_repeat.fsp')
    n = (len(b) - 32) // (3652 + 1040 * hdr['M'])
    return {'repeat_records': n, 'prefix_equal': a[:len(b)] == b, 'pass': n == 20 and a[:len(b)] == b}


def n7(u=0):
    r, _ = load_fsp(f'{UNITS}/u{u:03d}.fsp')
    out = {}
    for fi, name in ((1, 'F3'), (2, 'F4')):
        v = r['P'][:, fi, 0, :].astype(np.float64)
        v = np.where(r['mask'].astype(bool), v, np.nan)
        out[name] = float(((np.nanmax(v, 1) - np.nanmin(v, 1)) > 0).mean())
    out['pass'] = all(out[k] > N7_MIN_SHARE for k in ('F3', 'F4'))
    return out


def nulls(out_json):
    t0 = time.time()
    res = {'script_md5': jc.md5(__file__)}
    present = [u for u in range(N_UNITS) if os.path.exists(f'{UNITS}/u{u:03d}.fsp')]
    per = [unit_nulls(u) for u in present]
    res['units_checked'], res['per_unit'] = present, per
    ok = {k: bool(per) and all(p[k.lower()] for p in per) for k in ('N1', 'N2', 'N3', 'N4', 'N6')}
    res['n5'] = n5_repeat(); ok['N5'] = res['n5']['pass']
    res['n7'] = n7(0); ok['N7'] = res['n7']['pass']
    res['ok'], res['all_pass'] = ok, all(ok.values())
    res['seconds_total'] = round(time.time() - t0, 1)
    if out_json:
        open(out_json, 'w').write(json.dumps(res, indent=1) + '\n')
    jc.log(f'nulls {ok} ALL PASS {res["all_pass"]}')
    return res['all_pass']


def n5b(m):
    """Nested worlds: the M-world repeat of u000 equals the 32-world probe, truncated."""
    big, _ = load_fsp(f'{UNITS}/u000.fsp')
    small, hdr = load_fsp(f'{OUT}/n5b_u000_m{m}.fsp')
    assert hdr['M'] == m
    k = len(small)
    ok = (k == 20 and np.array_equal(small['P'], big['P'][:k, :, :m, :]) and
          small['E'].tobytes() == np.ascontiguousarray(big['E'][:k, :, :m, :]).tobytes())
    res = {'M': m, 'records': k, 'pass': bool(ok)}
    jc.log(f'N5b {res}')
    return res


# ---------------------------------------------------------------- J and contrasts
def load_states():
    """Carrier check's D states (order = units, then state), with J_A, J_B."""
    import carrier_check as cc
    S = cc.states()
    idx = np.arange(len(S['champ']))
    qa_m = np.where(S['mask'], S['qa'], -np.inf)
    qb_m = np.where(S['mask'], S['qb'], -np.inf)
    S['JA'], S['JB'] = qa_m.argmax(1), qb_m.argmax(1)
    S['L'] = 0.5 * ((S['qb'][idx, S['JA']] - S['qb'][idx, S['champ']]) +
                    (S['qa'][idx, S['JB']] - S['qa'][idx, S['champ']]))
    return S


def world_gains(rec, cards, champ, key='P'):
    """[state, field, world] gain of `cards` over champ: points saved (P) or equity (E)."""
    n = len(rec)
    i = np.arange(n)
    v = rec[key].astype(np.float64)
    s = -1.0 if key == 'P' else 1.0
    out = s * (v[i, :, :, cards] - v[i, :, :, champ])      # -> [n, 4, M]
    assert np.isfinite(out).all(), 'non-finite outcome on a compared card - halt'
    return out


def j_gains(rec, S_sub, key='P'):
    gA = world_gains(rec, S_sub['JA'], S_sub['champ'], key)
    gB = world_gains(rec, S_sub['JB'], S_sub['champ'], key)
    return 0.5 * (gA + gB)


def contrasts(g):
    """g: [..., 4 fields] -> dict of per-state contrasts (fields F0, F3, F4, F2)."""
    f0, f3, f4, f2 = g[..., 0], g[..., 1], g[..., 2], g[..., 3]
    return {'D_O': 0.5 * ((f4 - f0) + (f2 - f3)),
            'D_S': 0.5 * ((f3 - f0) + (f2 - f4)),
            'I': (f2 - f4) - (f3 - f0),
            'D_T': f2 - f0}


def u000_subset(S):
    m = np.array([cl[0] == 0 for cl in S['cluster']])
    return {k: (v[m] if isinstance(v, np.ndarray) and len(v) == len(m) else v) for k, v in S.items()}, m


def mselect(out_json):
    """§10: variances of the per-state contrasts D_O, D_S on u000 only."""
    rec, hdr = load_fsp(f'{UNITS}/u000.fsp')
    assert hdr['M'] == M0
    D = rec[rec['gate_lo'] == 0]
    S = load_states()
    Ss, _ = u000_subset(S)
    assert len(D) == len(Ss['champ'])
    assert np.array_equal(D['act_champ'].astype(np.int64), Ss['champ'])
    assert D['obs'].tobytes() == Ss['obs'].tobytes()
    g = j_gains(D, Ss)                                   # [n, 4, M0]
    C = contrasts(np.moveaxis(g, 1, -1))                 # each [n, M0]
    res = {'script_md5': jc.md5(__file__), 'unit': 0, 'states_D': int(len(D)), 'M0': M0, 'fit': {}}
    ratios = []
    for name in ('D_O', 'D_S'):
        x = C[name]
        V = np.array([x[:, :m].mean(1).var(ddof=1) for m in M_GRID_FIT])   # variance only
        A = np.stack([np.ones(len(M_GRID_FIT)), 1.0 / np.array(M_GRID_FIT)], 1)
        (a, b), *_ = np.linalg.lstsq(A, V, rcond=None)
        res['fit'][name] = {'a': float(a), 'b': float(b),
                            'V_by_M': {str(m): float(v) for m, v in zip(M_GRID_FIT, V)},
                            'se_ratio_by_M': ({str(m): float(math.sqrt((a + b / m) / a)) for m in M_CHOICES}
                                              if a > 0 else None)}
        ratios.append(b / a if a > 0 else math.inf)
    r = max(ratios)
    res['b_over_a_max'] = r
    chosen = next((m for m in M_CHOICES if r / m <= M_RATIO_SQ), M_CHOICES[-1])
    res['M'] = chosen
    if out_json:
        open(out_json, 'w').write(json.dumps(res, indent=1) + '\n')
    jc.log(f'M rule: b/a max {r:.3f} -> M = {chosen}')
    return res


# ---------------------------------------------------------------- analysis
def zread(mu, se, direction=-1):
    """One-sided test of direction*mean > 0; returns z (signed as the mean) and p."""
    z = mu / se
    p = 0.5 * math.erfc((direction * z) / math.sqrt(2))
    return z, p


def run(nulls_json, msel_json, out_json):
    t0 = time.time()
    nj, ms = json.load(open(nulls_json)), json.load(open(msel_json))
    assert nj['all_pass'], 'null contracts did not all pass - halt'
    M = ms['M']
    per = [unit_nulls(u, expect_m=(M0 if u == 0 else M)) for u in range(N_UNITS)]
    bad = [p['unit'] for p in per if not all(p[k] for k in ('n1', 'n2', 'n3', 'n4', 'n6'))]
    assert not bad, f'N1-N4/N6 fail on units {bad} - halt'
    jc.log(f'N1-N4, N6 pass on all 48 units; M = {M}')

    S = load_states()
    n = len(S['champ'])
    recs = []
    for u in range(N_UNITS):
        r, _ = load_fsp(f'{UNITS}/u{u:03d}.fsp')
        r = r[r['gate_lo'] == 0]
        recs.append((r['P'][:, :, :M, :], r['E'][:, :, :M, :], r))
    P = np.concatenate([x[0] for x in recs])
    E = np.concatenate([x[1] for x in recs])
    base = np.concatenate([x[2][['act_champ', 'obs']] for x in recs])
    assert len(P) == n
    assert np.array_equal(base['act_champ'].astype(np.int64), S['champ'])
    assert np.ascontiguousarray(base['obs']).tobytes() == S['obs'].tobytes()
    rec = np.zeros(n, dtype=[('P', 'i1', (4, M, 52)), ('E', '<f4', (4, M, 52))])
    rec['P'], rec['E'] = P, E

    import carrier_check as cc
    device = json.load(open(jc.CARRIER_NULLS))['device']
    acts = {'a': S['arma']}
    net = cc.load_arm('b', device)
    acts['b'], _ = cc.argmax(net, S['obs'][:, :882], S['mask'], device)
    del net

    cl = S['cluster']
    lead, qs = S['LEAD'], S['QS-HAND']
    bins = {'D': np.ones(n, bool), 'LEAD': lead, 'QS-HAND': qs, 'REST': ~lead & ~qs}

    def cm(x, m=None):
        if m is None:
            return jc.cmean(x, cl)
        return jc.cmean(x[m], [cl[i] for i in np.where(m)[0]])

    res = {'script_md5': jc.md5(__file__), 'nulls_json': nulls_json, 'mselect_json': msel_json,
           'M': M, 'n': n, 'clusters': len(set(cl))}

    gJ = j_gains(rec, S)                                  # [n, 4, M]
    gJm = gJ.mean(2)                                      # [n, 4]
    C = contrasts(gJm)

    # primary
    mu, se = cm(C['D_T'])
    z, p = zread(mu, se, -1)
    P0 = {'mean': mu, 'se': se, 'z': z, 'p_one_sided': p, 'rejects': p <= ALPHA}
    res['P0'] = P0
    tests = {}
    for name, key in (('Q1', 'D_O'), ('Q2', 'D_S')):
        mu, se = cm(C[key])
        z, p = zread(mu, se, -1)
        tests[name] = {'contrast': key, 'mean': mu, 'se': se, 'z': z, 'p_one_sided': p}
    rej = jc.holm([tests['Q1']['p_one_sided'], tests['Q2']['p_one_sided']])
    for name, r in zip(('Q1', 'Q2'), rej):
        tests[name]['holm_rejects'] = bool(r)
        tests[name]['read'] = ('positive' if r else
                               'wrong-sign' if tests[name]['z'] >= 1.645 else 'inconclusive')
    res['Q1'], res['Q2'] = tests['Q1'], tests['Q2']
    if not P0['rejects']:
        reading = 'Z'
        res['Q_status'] = 'secondary only (P0 did not reject)'
    else:
        q1, q2 = tests['Q1']['read'] == 'positive', tests['Q2']['read'] == 'positive'
        reading = 'OS' if (q1 and q2) else 'O' if q1 else 'S' if q2 else 'N'
    res['reading'] = reading
    res['interaction_I'] = dict(zip(('mean', 'se'), cm(C['I'])))

    # secondary
    sec = {}
    gains = {'J': gJm}
    for x in ('b', 'a'):
        gains[x] = world_gains(rec, acts[x], S['champ']).mean(2)
    for x, g in gains.items():
        for fi, fname in enumerate(FIELDS):
            for bn, m in bins.items():
                mu, se = cm(g[:, fi], m)
                sec[f'{x}|{fname}|{bn}'] = {'n': int(m.sum()), 'mean': mu, 'se': se,
                                            'z': None if not se else mu / se}
    res['gains_points'] = sec
    cb = {}
    for x, g in gains.items():
        Cx = contrasts(g)
        for key in ('D_O', 'D_S', 'I', 'D_T'):
            for bn, m in bins.items():
                mu, se = cm(Cx[key], m)
                cb[f'{x}|{key}|{bn}'] = {'mean': mu, 'se': se, 'z': None if not se else mu / se}
    res['contrasts_by_bin'] = cb
    # world 0 only (ties back to the calibration check)
    C0 = contrasts(gJ[:, :, 0])
    res['world0_only'] = {k: dict(zip(('mean', 'se'), cm(C0[k]))) for k in ('D_T', 'D_O', 'D_S', 'I')}
    res['world0_only']['G'] = {f: dict(zip(('mean', 'se'), cm(gJ[:, i, 0]))) for i, f in enumerate(FIELDS)}
    # equity (true totals)
    gE = j_gains(rec, S, key='E').mean(2)
    CE = contrasts(gE)
    res['equity'] = {'G': {f: dict(zip(('mean', 'se'), cm(gE[:, i]))) for i, f in enumerate(FIELDS)},
                     **{k: dict(zip(('mean', 'se'), cm(CE[k]))) for k in ('D_T', 'D_O', 'D_S', 'I')}}
    # ranking slope (seed B instruments seed A), world-averaged points saved
    mask = S['mask']
    cnt = mask.sum(1, keepdims=True)

    def dev(v):
        v = np.where(mask, v, 0.0)
        return np.where(mask, v - v.sum(1, keepdims=True) / cnt, 0.0)

    xa, xb = dev(np.nan_to_num(S['qa'])), dev(np.nan_to_num(S['qb']))
    Pm = -rec['P'].astype(np.float64).mean(2)            # [n, 4, 52] points saved
    keys = sorted(set(cl))
    kidx = {k: i for i, k in enumerate(keys)}
    cl_idx = np.array([kidx[k] for k in cl])
    rng = np.random.default_rng(jc.BOOT_SEED)
    slopes = {}
    for fi, fname in enumerate(FIELDS):
        y = dev(np.where(mask, Pm[:, fi, :], 0.0))
        for bn in ('D', 'LEAD'):
            m = bins[bn]
            num, den = (y * xb).sum(1)[m], (xa * xb).sum(1)[m]
            sub = np.unique(cl_idx[m], return_inverse=True)[1]
            lo, hi = jc.boot_ratio(num, den, sub, int(sub.max()) + 1, rng)
            slopes[f'{fname}|{bn}'] = {'beta_iv': float(num.sum() / den.sum()), 'ci95': [lo, hi]}
    res['ranking_slope'] = slopes
    # how much M bought: variance decomposition of the contrasts on all states
    vd = {}
    for key in ('D_O', 'D_S', 'D_T'):
        x = contrasts(np.moveaxis(gJ, 1, -1))[key]          # [n, M]
        within = float(x.var(1, ddof=1).mean()) if M > 1 else None
        between_of_means = float(x.mean(1).var(ddof=1))
        vd[key] = {'mean_within_state_var': within, 'var_of_state_means': between_of_means,
                   'a_est': None if within is None else between_of_means - within / M}
    res['variance_decomposition'] = vd
    res['seconds_total'] = round(time.time() - t0, 1)
    txt = json.dumps(res, indent=1)
    if out_json:
        open(out_json, 'w').write(txt + '\n')
    print(txt)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('cmd', choices=['nulls', 'mselect', 'n5b', 'run'])
    ap.add_argument('--json', default=None)
    ap.add_argument('--nulls', default=f'{OUT}/nulls.json')
    ap.add_argument('--mselect', default=f'{OUT}/m_select.json')
    ap.add_argument('--m', type=int, default=None)
    a = ap.parse_args()
    jc.lowpri()
    if a.cmd == 'nulls':
        sys.exit(0 if nulls(a.json) else 1)
    if a.cmd == 'mselect':
        mselect(a.json)
        return
    if a.cmd == 'n5b':
        sys.exit(0 if n5b(a.m)['pass'] else 1)
    run(a.nulls, a.mselect, a.json)


if __name__ == '__main__':
    main()
