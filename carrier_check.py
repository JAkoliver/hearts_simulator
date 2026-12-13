"""Information carrier check (docs/information_carrier_check_prereg.md, signed
2026-12-13 13:34 PST).

On T0 Part A's judged D states (equity_data/t0_audit/partA/u*.tbk, two
seeds per state, judge values for every legal card), compare each
student's argmax with the champion's recorded action by the judge:

  Delta_x(s) = Qbar(s, a_x) - Qbar(s, act_champ)     x in {a, b, c}
  I(s)       = Qbar(s, a_b) - Qbar(s, a_c)

Qbar = mean of the two seeds' judge values. Arm a's action is the
recorded act_arma (null contract 1 checks it against a9653255 in Python);
arms b and c are forward passes on the stored FLOAT obs (b: 882, c: 556).
A u8/255 re-quantised argmax is computed and only its agreement with
the float argmax is reported.

Usage:
  python carrier_check.py nulls --json nulls.json   # contracts 1-4; prints NO
                                                     #   judge comparison of any
                                                     #   student; also the timing
  python carrier_check.py run --nulls nulls.json --json readout.json
"""
import argparse
import ctypes
import glob
import hashlib
import json
import math
import os
import sys
import time

import numpy as np
import torch

from t0_audit import load_pairs, features, cmean
from v6_distill import build_net, eval_holdout
from cloud.shard_check import V3_REC

PARTA = 'equity_data/t0_audit/partA'
BANK_GLOB = 'expert_data/v6_bank/gen_*_t*.bin'
HOLDOUT_MOD = 20
ARMS = {
    'a': ('v6_stage3/arma_lr1e-4.ep3.pth', 'a965325533fb50f28b1204e4d3992039'),
    'b': ('v6_stage3/armb_lr3e-4.ep4.pth', '8b1d1551c1e2551344422d4246756c5c'),
    'c': ('v6_stage3/armc_lr3e-4.ep2.pth', '8fc48fe9dae09ae2a67a1882f442d89b'),
}
RECORDED_TM = {   # v6_stage3/arm{b,c}_lr3e-4.json, holdout teacher_match
    'b': ('v6_stage3/armb_lr3e-4.json', '4'),
    'c': ('v6_stage3/armc_lr3e-4.json', '2'),
}
EXPECT_BINS = {'D': 10234, 'LEAD': 2760, 'QS-HAND': 1608}
NULL1_N, NULL1_SEED = 200, 0
TM_TOL = 0.001
BOOT_N, BOOT_SEED = 2000, 20261214
ALPHA = 0.05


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


def load_arm(x, device):
    path, want = ARMS[x]
    got = md5(path)
    assert got == want, f'arm {x}: md5 {got} != {want}'
    net = build_net(x)
    net.load_state_dict(torch.load(path, map_location='cpu', weights_only=True))
    return net.to(device).eval()


@torch.no_grad()
def argmax(net, obs, mask, device, batch=512):
    """Masked argmax plus the count of exact top-logit ties."""
    acts, ties = [], 0
    for i in range(0, len(obs), batch):
        o = torch.from_numpy(np.ascontiguousarray(obs[i:i + batch])).float().to(device)
        m = torch.from_numpy(np.ascontiguousarray(mask[i:i + batch])).bool().to(device)
        lg, _ = net(o, m)
        lg = lg.masked_fill(~m, -float('inf'))
        top = lg.max(dim=1, keepdim=True).values
        ties += int(((lg == top).sum(dim=1) > 1).sum())
        acts.append(lg.argmax(dim=1).cpu().numpy())
    return np.concatenate(acts).astype(np.int64), ties


def states():
    """D states with both seeds; bins; per-seat arrays from seed A's record
    (identity of the state across seeds is checked)."""
    paths = glob.glob(os.path.join(PARTA, 'u*.tbk'))
    assert len(paths) == 48, len(paths)
    pairs = load_pairs(paths)
    same = 0
    D = []
    for fi, a, b in pairs:
        if int(a['gate_lo']) != 0:
            continue
        same += int(a['obs'].tobytes() == b['obs'].tobytes()
                    and a['mask'].tobytes() == b['mask'].tobytes()
                    and a['act_champ'] == b['act_champ']
                    and a['act_arma'] == b['act_arma'])
        D.append((fi, a, b))
    f = [features(a) for _, a, _ in D]
    S = {
        'n_pairs': len(pairs),
        'seed_identical': same,
        'cluster': [(fi, int(a['match'])) for fi, a, _ in D],
        'obs': np.stack([a['obs'] for _, a, _ in D]).astype(np.float32),
        'mask': np.stack([a['mask'] for _, a, _ in D]).astype(bool),
        'champ': np.array([int(a['act_champ']) for _, a, _ in D], dtype=np.int64),
        'arma': np.array([int(a['act_arma']) for _, a, _ in D], dtype=np.int64),
        'qa': np.stack([a['mean'] for _, a, _ in D]).astype(np.float64),
        'qb': np.stack([b['mean'] for _, _, b in D]).astype(np.float64),
        'LEAD': np.array([x['position in trick'] == 'lead' for x in f]),
        'QS-HAND': np.array([x['Q-spades status'] == 'in own hand' for x in f]),
    }
    return S


def holdout_bank():
    parts = []
    files = sorted(glob.glob(BANK_GLOB))
    for path in files:
        raw = open(path, 'rb').read()
        assert raw[:4] == b'HMR3', path
        r = np.frombuffer(raw[32:], dtype=V3_REC)
        base = os.path.basename(path)
        hold = [int(m) for m in np.unique(r['match_id'])
                if int(hashlib.md5(f'{base}:{m}'.encode()).hexdigest(), 16) % HOLDOUT_MOD == 0]
        if hold:
            parts.append(r[np.isin(r['match_id'], hold)].copy())
    return np.concatenate(parts), len(files)


def nulls(out_json, device):
    t_all = time.time()
    res = {'device': device, 'script_md5': md5(__file__)}
    ok = {}

    t = time.time()
    S = states()
    n = len(S['champ'])
    res['load_s'] = round(time.time() - t, 1)
    log(f'D states {n} (pairs {S["n_pairs"]}); seed-identical {S["seed_identical"]}')

    # 3. bins reproduce T0
    got = {'D': n, 'LEAD': int(S['LEAD'].sum()), 'QS-HAND': int(S['QS-HAND'].sum())}
    res['null3'] = {'got': got, 'expected': EXPECT_BINS,
                    'overlap_LEAD_QS': int((S['LEAD'] & S['QS-HAND']).sum()),
                    'seed_identical': S['seed_identical']}
    ok['3'] = got == EXPECT_BINS and S['seed_identical'] == n
    log(f'NULL 3 {"PASS" if ok["3"] else "FAIL"}: {got}')

    # 1. arm a: Python a9653255 argmax == recorded act_arma on 200 D states
    t = time.time()
    pick = np.sort(np.random.default_rng(NULL1_SEED).choice(n, NULL1_N, replace=False))
    net_a = load_arm('a', device)
    act, ties = argmax(net_a, S['obs'][pick], S['mask'][pick], device)
    mism = int((act != S['arma'][pick]).sum())
    del net_a
    res['null1'] = {'n': NULL1_N, 'seed': NULL1_SEED, 'mismatches': mism, 'exact_ties': ties,
                    'seconds': round(time.time() - t, 1)}
    ok['1'] = mism == 0
    log(f'NULL 1 {"PASS" if ok["1"] else "FAIL"}: mismatches {mism}, ties {ties}')

    # forward passes of b and c on D (float obs; the robustness u8 version too)
    acts = {}
    res['forward'] = {}
    q8 = np.round(S['obs'] * 255.0) / 255.0
    for x, dim in (('b', 882), ('c', 556)):
        t = time.time()
        net = load_arm(x, device)
        a_f, ties_f = argmax(net, S['obs'][:, :dim], S['mask'], device)
        a_q, _ = argmax(net, q8[:, :dim], S['mask'], device)
        acts[x] = a_f
        res['forward'][x] = {'exact_ties': ties_f, 'legal': bool(S['mask'][np.arange(n), a_f].all()),
                             'seconds': round(time.time() - t, 1)}
        # 2. recorded holdout teacher-match reproduced
        if x == 'b':
            t2 = time.time()
            hold, nfiles = holdout_bank()
            res['holdout'] = {'records': int(len(hold)), 'files': nfiles,
                              'seconds_load': round(time.time() - t2, 1)}
            log(f'holdout records {len(hold)} from {nfiles} files')
        t2 = time.time()
        m = eval_holdout(net, x, hold, device, 512)
        jf, ep = RECORDED_TM[x]
        rec = json.load(open(jf))['epochs'][ep]['teacher_match']
        res.setdefault('null2', {})[x] = {'reproduced': m['teacher_match'], 'recorded': rec,
                                         'diff': m['teacher_match'] - rec,
                                         'seconds': round(time.time() - t2, 1)}
        ok['2' + x] = abs(m['teacher_match'] - rec) <= TM_TOL
        log(f'NULL 2 arm {x} {"PASS" if ok["2" + x] else "FAIL"}: '
            f'{m["teacher_match"]:.5f} vs recorded {rec:.5f}')
        del net
    acts['a'] = S['arma']
    acts['champ'] = S['champ']

    # 4. judge coverage for every chosen card, both seeds (finiteness only)
    idx = np.arange(n)
    bad = {k: int((~np.isfinite(S['qa'][idx, v]) | ~np.isfinite(S['qb'][idx, v])).sum())
           for k, v in acts.items()}
    res['null4'] = {'nonfinite': bad}
    ok['4'] = all(v == 0 for v in bad.values()) and all(r['legal'] for r in res['forward'].values())
    log(f'NULL 4 {"PASS" if ok["4"] else "FAIL"}: {bad}')

    res['ok'] = ok
    res['all_pass'] = all(ok.values())
    res['actions_md5'] = hashlib.md5(np.stack([acts[k] for k in ('champ', 'a', 'b', 'c')])
                                     .tobytes()).hexdigest()
    res['seconds_total'] = round(time.time() - t_all, 1)
    txt = json.dumps(res, indent=1)
    print(txt)
    if out_json:
        open(out_json, 'w').write(txt + '\n')
    return res['all_pass']


def holm(ps, alpha=ALPHA):
    order = sorted(range(len(ps)), key=lambda i: ps[i])
    rej = [False] * len(ps)
    for k, i in enumerate(order):
        if ps[i] <= alpha / (len(ps) - k):
            rej[i] = True
        else:
            break
    return rej


def p_one_sided(mu, se):
    if se is None or se == 0:
        return None
    return 0.5 * math.erfc((mu / se) / math.sqrt(2))


def run(nulls_json, out_json, device):
    t_all = time.time()
    nj = json.load(open(nulls_json))
    assert nj['all_pass'], 'null contracts did not all pass - halt'
    S = states()
    n = len(S['champ'])
    assert n == EXPECT_BINS['D']
    acts = {'a': S['arma'], 'champ': S['champ']}
    agree_q8 = {}
    q8 = np.round(S['obs'] * 255.0) / 255.0
    for x, dim in (('b', 882), ('c', 556)):
        net = load_arm(x, device)
        acts[x], _ = argmax(net, S['obs'][:, :dim], S['mask'], device)
        a_q, _ = argmax(net, q8[:, :dim], S['mask'], device)
        agree_q8[x] = float((a_q == acts[x]).mean())
        del net
    amd5 = hashlib.md5(np.stack([acts[k] for k in ('champ', 'a', 'b', 'c')]).tobytes()).hexdigest()
    assert amd5 == nj['actions_md5'], 'actions differ from the null-contract run - halt'

    idx = np.arange(n)
    Q = 0.5 * (S['qa'] + S['qb'])
    qv = {k: Q[idx, v] for k, v in acts.items()}
    assert all(np.isfinite(v).all() for v in qv.values())
    dlt = {x: qv[x] - qv['champ'] for x in ('a', 'b', 'c')}
    I = qv['b'] - qv['c']
    cl = S['cluster']
    bins = {'D': np.ones(n, bool), 'LEAD': S['LEAD'], 'QS-HAND': S['QS-HAND']}

    res = {'script_md5': md5(__file__), 'nulls_json': nulls_json, 'actions_md5': amd5,
           'n': n, 'u8_requantised_agreement_with_float': agree_q8,
           'overlap_LEAD_QS': int((S['LEAD'] & S['QS-HAND']).sum()), 'bins': {}}
    for name, b in list(bins.items()) + [('REST(LEAD)', ~S['LEAD']), ('REST(QS-HAND)', ~S['QS-HAND'])]:
        clb = [c for c, k in zip(cl, b) if k]
        r = {'n': int(b.sum()), 'clusters': len(set(clb))}
        for key, v in (('delta_a', dlt['a']), ('delta_b', dlt['b']), ('delta_c', dlt['c']), ('I', I)):
            mu, se = cmean(v[b], clb)
            r[key] = {'mean': mu, 'se': se, 'z': None if not se else mu / se,
                      'p_one_sided': p_one_sided(mu, se)}
        r['agree_with_champ'] = {x: float((acts[x][b] == acts['champ'][b]).mean()) for x in 'abc'}
        r['agree_b_c'] = float((acts['b'][b] == acts['c'][b]).mean())
        res['bins'][name] = r

    # primary tests: Holm, one-sided, per family
    car = [('delta_a', 'LEAD'), ('delta_b', 'LEAD'), ('delta_a', 'QS-HAND'), ('delta_b', 'QS-HAND')]
    inf = [('I', 'LEAD'), ('I', 'QS-HAND')]
    fam = {}
    for fname, tests in (('carrier', car), ('information', inf)):
        ps = [res['bins'][b][k]['p_one_sided'] for k, b in tests]
        ps1 = [1.0 if p is None else p for p in ps]
        rej = holm(ps1)
        fam[fname] = [{'test': f'{k} > 0 on {b}', 'p': p, 'reject': r}
                      for (k, b), p, r in zip(tests, ps, rej)]
    res['tests'] = fam

    outcome = {}
    for b in ('LEAD', 'QS-HAND'):
        carrier = any(t['reject'] for t in fam['carrier'] if t['test'].endswith(b))
        info = any(t['reject'] for t in fam['information'] if t['test'].endswith(b))
        outcome[b] = ('R1' if carrier and info else 'R2' if carrier
                      else 'R3' if info else 'R4')
    res['outcome'] = outcome
    res['R4_both_bins'] = all(v == 'R4' for v in outcome.values())

    # specificity (informs): bin - REST, match-cluster bootstrap
    t = time.time()
    keys = sorted(set(cl))
    kidx = {c: i for i, c in enumerate(keys)}
    cid = np.array([kidx[c] for c in cl])
    G = len(keys)
    rng = np.random.default_rng(BOOT_SEED)
    W = rng.multinomial(G, np.full(G, 1.0 / G), size=BOOT_N).astype(np.float64)   # [B, G]
    spec = {}
    for b in ('LEAD', 'QS-HAND'):
        mb = bins[b]
        cnt_in = np.bincount(cid[mb], minlength=G).astype(np.float64)
        cnt_out = np.bincount(cid[~mb], minlength=G).astype(np.float64)
        spec[b] = {}
        for key, v in (('I', I), ('delta_a', dlt['a']), ('delta_b', dlt['b']), ('delta_c', dlt['c'])):
            s_in = np.bincount(cid[mb], weights=v[mb], minlength=G)
            s_out = np.bincount(cid[~mb], weights=v[~mb], minlength=G)
            obs_d = s_in.sum() / cnt_in.sum() - s_out.sum() / cnt_out.sum()
            bd = (W @ s_in) / (W @ cnt_in) - (W @ s_out) / (W @ cnt_out)
            spec[b][key] = {'bin_minus_rest': float(obs_d), 'boot_se': float(bd.std(ddof=1)),
                            'boot_ci95': [float(np.quantile(bd, 0.025)), float(np.quantile(bd, 0.975))]}
    res['specificity'] = {'resamples': BOOT_N, 'seed': BOOT_SEED, 'clusters': G,
                          'seconds': round(time.time() - t, 1), 'bins': spec}
    res['seconds_total'] = round(time.time() - t_all, 1)
    txt = json.dumps(res, indent=1)
    print(txt)
    if out_json:
        open(out_json, 'w').write(txt + '\n')
    return 0


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('cmd', choices=['nulls', 'run'])
    ap.add_argument('--json')
    ap.add_argument('--nulls')
    ap.add_argument('--cpu', action='store_true')
    a = ap.parse_args()
    lowpri()
    torch.set_num_threads(max(1, (os.cpu_count() or 2) // 2))
    dev = 'cpu' if a.cpu or not torch.cuda.is_available() else 'cuda'
    if a.cmd == 'nulls':
        sys.exit(0 if nulls(a.json, dev) else 1)
    sys.exit(run(a.nulls, a.json, dev))
