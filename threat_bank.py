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


if __name__ == '__main__':
    if sys.argv[1] == 'stage0':
        sys.exit(0 if stage0(sys.argv[2])['go'] else 1)
    sys.exit(0 if check(sys.argv[2]) else 1)
