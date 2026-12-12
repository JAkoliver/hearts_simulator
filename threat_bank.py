"""Round 12' threat-bank reader + stage-0 analysis (docs/threat_bank_r12b_prereg.md §3).

    python threat_bank.py stage0 <dir-with-*.tbk>      # §3.3 quantities, go/no-go
    python threat_bank.py check  <file.tbk>            # null contract (ii): gate bits and
                                                        #   the three actions recomputed in Python

Record layout: see search_eval.cpp `--threat-bank` (4048 bytes, header 32).
"""
import glob
import json
import sys

import numpy as np

REC = np.dtype([
    ('state_id', '<u4'), ('search_seed', '<u4'), ('K', '<u2'), ('n_legal', '<u2'),
    ('match', '<u2'), ('deal', 'u1'), ('seat', 'u1'), ('src', 'u1'), ('attacker', 'u1'),
    ('gate_lo', 'u1'), ('gate_hi', 'u1'),
    ('act_champ', '<i2'), ('act_arma', '<i2'), ('act_b1', '<i2'), ('act_ens', '<i2'),
    ('act_search', '<i2'), ('pad', '<u2'), ('pmax', '<f4'), ('totals', '<f4', (4,)),
    ('obs', '<f4', (882,)), ('mask', 'u1', (52,)), ('mean', '<f4', (52,)), ('se', '<f4', (52,)),
])
assert REC.itemsize == 4048, REC.itemsize


def load(paths):
    parts = []
    for i, p in enumerate(sorted(paths)):
        raw = open(p, 'rb').read()
        assert raw[:4] == b'TBK1', p
        rsz = int(np.frombuffer(raw[6:8], dtype='<u2')[0])
        assert rsz == REC.itemsize
        n = (len(raw) - 32) // rsz
        r = np.frombuffer(raw[32:32 + n * rsz], dtype=REC).copy()
        r['state_id'] = r['state_id'] + (i << 20)     # unique across files
        parts.append(r)
    return np.concatenate(parts) if parts else np.zeros(0, dtype=REC)


def stage0(d):
    r = load(glob.glob(f'{d}/*.tbk'))
    out = {'records': int(len(r)), 'states': int(len(np.unique(r['state_id'])))}
    spec_act = np.where(r['gate_hi'] == 1, r['act_b1'], r['act_arma'])   # the tier that plays
    for K in sorted(set(r['K'].tolist())):
        rk = r[r['K'] == K]
        by = {}
        for row, sa in zip(rk, spec_act[r['K'] == K]):
            by.setdefault(int(row['state_id']), []).append((row, int(sa)))
        argmax_agree = pref_agree = pref_n = 0
        n_pairs = 0
        gaps_se = []
        all_agree = 0
        for sid, rows in by.items():
            if len(rows) < 2:
                continue
            (r1, s1), (r2, s2) = rows[0], rows[1]
            n_pairs += 1
            argmax_agree += int(r1['act_search'] == r2['act_search'])
            c = int(r1['act_champ'])
            if c == s1 and c == int(r1['act_arma']) and c == int(r1['act_b1']):
                all_agree += 1
            if s1 != c and r1['mask'][s1] and r1['mask'][c]:
                g1 = r1['mean'][s1] - r1['mean'][c]; g2 = r2['mean'][s1] - r2['mean'][c]
                e1 = np.hypot(r1['se'][s1], r1['se'][c]); e2 = np.hypot(r2['se'][s1], r2['se'][c])
                gaps_se.append(float(np.mean([e1, e2])))
                if abs(g1) > e1 or abs(g2) > e2:
                    pref_n += 1
                    pref_agree += int(np.sign(g1) == np.sign(g2))
        out[f'K{K}'] = {'state_pairs': n_pairs,
                        'argmax_self_agreement': argmax_agree / max(1, n_pairs),
                        'preference_pairs_(spec!=champ, |gap|>1SE in a seed)': pref_n,
                        'preference_self_agreement': pref_agree / max(1, pref_n),
                        'mean_gap_se': float(np.mean(gaps_se)) if gaps_se else None,
                        'all_three_agree_share': all_agree / max(1, n_pairs)}
    ks = [K for K in sorted(set(r['K'].tolist()))
          if out[f'K{K}']['preference_self_agreement'] >= 0.85 and out[f'K{K}']['preference_pairs_(spec!=champ, |gap|>1SE in a seed)'] >= 30]
    out['K_star'] = ks[0] if ks else None
    out['go'] = bool(ks)
    print(json.dumps(out, indent=1))
    return out


def check(path):
    """Null contract (ii): recompute gate bits and the champion / arm-a / B1
    argmax on the recorded obs with the Python eager checkpoint."""
    import torch
    from hearts_net import net_from_checkpoint
    r = load([path])
    hy = net_from_checkpoint('equity_data/exploiter_r11/r11_E25_ensemble.pth').eval()
    obs = torch.from_numpy(r['obs']).float()
    mask = torch.from_numpy(r['mask']).bool()
    mism = {'gate_lo': 0, 'gate_hi': 0, 'champ': 0, 'arma': 0, 'b1': 0, 'ens': 0}
    with torch.no_grad():
        for i in range(0, len(r), 256):
            o, m = obs[i:i + 256], mask[i:i + 256]
            g = hy.gate_mask(o, None)
            lc, _ = hy.champion(o[:, :556], m)
            lr, _, _, ml, _ = hy.router.forward_aux(o, m)
            ls, _ = hy.specialist(o, m)
            le, _ = hy(o, m)
            alive = (o[:, 872:876] > 0.5)[:, 1:].any(dim=1)
            ghi = (torch.sigmoid(ml[:, 1:]).max(dim=1).values > 0.26) & alive
            rr = r[i:i + 256]
            mism['gate_lo'] += int((g.numpy() != (rr['gate_lo'] == 1)).sum())
            mism['gate_hi'] += int((ghi.numpy() != (rr['gate_hi'] == 1)).sum())
            mism['champ'] += int((lc.argmax(1).numpy() != rr['act_champ']).sum())
            mism['arma'] += int((lr.argmax(1).numpy() != rr['act_arma']).sum())
            mism['b1'] += int((ls.argmax(1).numpy() != rr['act_b1']).sum())
            mism['ens'] += int((le.argmax(1).numpy() != rr['act_ens']).sum())
    print(f'records {len(r)}; mismatches {mism}; all gate_lo set: {bool((r["gate_lo"] == 1).all())}')
    ok = all(v == 0 for v in mism.values()) and bool((r['gate_lo'] == 1).all())
    print('NULL (ii) ' + ('PASS' if ok else 'FAIL'))
    return ok


def header(path):
    """(select, seed_key, sample) from a TBK1 header; (0, 0, 0) = round-12' layout."""
    h = open(path, 'rb').read(32)
    return h[12], h[13], int(np.frombuffer(h[16:20], dtype='<u4')[0])


def audit_c2(gated_path, all_path):
    """T0 audit null contract 2 (docs/information_audit_t0_prereg.md §3.2):
    every record of a `gated` run (decision-keyed seeds) appears in the
    `all` run of the same match block with every field bitwise equal
    except state_id (a per-file judged-state counter). Records are keyed
    by search_seed, which is decision-keyed in both files."""
    g, a = load([gated_path]), load([all_path])
    assert header(gated_path)[:2] == (0, 1) and header(all_path)[:2] == (1, 1), 'wrong modes'
    idx = {int(s): i for i, s in enumerate(a['search_seed'])}
    assert len(idx) == len(a), 'duplicate search seeds in the all-mode file'
    fields = [f for f in REC.names if f != 'state_id']
    missing = differ = 0
    for row in g:
        j = idx.get(int(row['search_seed']))
        if j is None:
            missing += 1
            continue
        b = a[j]
        if any(row[f].tobytes() != b[f].tobytes() for f in fields):
            differ += 1
    n_all_g = int((a['gate_lo'] == 1).sum())
    print(f'gated records {len(g)}; all-mode records {len(a)} '
          f'(gate_lo set on {n_all_g}); missing {missing}; differing {differ}')
    ok = len(g) > 0 and missing == 0 and differ == 0 and n_all_g == len(g)
    print('NULL 2 ' + ('PASS' if ok else 'FAIL'))
    return ok


def audit_c3(path, n=200, seed=0):
    """T0 audit null contract 3: act_champ equals the Python 8a89da90 argmax
    on the recorded 556 prefix for n sampled states; gate bits equal the
    v6.1 Python ensemble's (diag trace = v6.1, tier-2 threshold 0.26)."""
    import torch
    from hearts_net import net_from_checkpoint
    r = load([path])
    sids = np.unique(r['state_id'])
    pick = np.random.default_rng(seed).choice(sids, size=min(n, len(sids)), replace=False)
    first = {int(s): i for i, s in reversed(list(enumerate(r['state_id'])))}
    rr = r[[first[int(s)] for s in pick]]
    champ = net_from_checkpoint('Hall_of_Fame/hearts_model_milestone_1785322724.pth').eval()
    hy = net_from_checkpoint('equity_data/exploiter_r11/r11_E25_ensemble.pth').eval()
    obs = torch.from_numpy(rr['obs']).float()
    mask = torch.from_numpy(rr['mask']).bool()
    with torch.no_grad():
        lc, _ = champ(obs[:, :556], mask)
        g = hy.gate_mask(obs, None)
        _, _, _, ml, _ = hy.router.forward_aux(obs, mask)
        alive = (obs[:, 872:876] > 0.5)[:, 1:].any(dim=1)
        ghi = (torch.sigmoid(ml[:, 1:]).max(dim=1).values > 0.26) & alive
    m_c = int((lc.argmax(1).numpy() != rr['act_champ']).sum())
    m_lo = int((g.numpy() != (rr['gate_lo'] == 1)).sum())
    m_hi = int((ghi.numpy() != (rr['gate_hi'] == 1)).sum())
    print(f'states checked {len(rr)} (gate_lo set on {int((rr["gate_lo"] == 1).sum())}); '
          f'act_champ mismatches {m_c}; gate_lo {m_lo}; gate_hi {m_hi}')
    ok = len(rr) >= min(n, len(sids)) and m_c == 0 and m_lo == 0 and m_hi == 0
    print('NULL 3 ' + ('PASS' if ok else 'FAIL'))
    return ok


if __name__ == '__main__':
    if sys.argv[1] == 'stage0':
        sys.exit(0 if stage0(sys.argv[2])['go'] else 1)
    if sys.argv[1] == 'audit_c2':
        sys.exit(0 if audit_c2(sys.argv[2], sys.argv[3]) else 1)
    if sys.argv[1] == 'audit_c3':
        sys.exit(0 if audit_c3(sys.argv[2]) else 1)
    sys.exit(0 if check(sys.argv[2]) else 1)
