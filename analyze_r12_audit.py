"""Round-12 passing audit readout (docs/passing_audit_r12_prereg.md §3/§6).

    python analyze_r12_audit.py            # blocks B (primary), C, D

Primary: Delta = mean over PASSING deals of (arm-S audited-seat score -
arm-R audited-seat score), points per deal, negative = search pass
better; SE from the per-deal paired differences (agreeing deals count as
0 and stay in the denominator). One-sided 95% bounds. Decision (§6):
BUILD iff Delta <= -0.05 and UB95 <= -0.03; CLOSE iff LB95 > -0.05;
otherwise INCONCLUSIVE (one registered extension).
"""
import glob
import json
import sys

import numpy as np
import pandas as pd
import scipy.stats as stats

R = 'equity_data/passing_r12'
SA = ['sa0', 'sa1', 'sa2', 'sa3']
SB = ['sb0', 'sb1', 'sb2', 'sb3']


def load(block):
    files = sorted(glob.glob(f'{R}/{block}/c*.csv'))
    df = pd.concat([pd.read_csv(f).assign(chunk=i) for i, f in enumerate(files)], ignore_index=True)
    return df


def seat_scores(df, cols):
    return df[cols].values[np.arange(len(df)), df['seat'].values]


def summarize(df):
    p = df[df['dir'] != 3].copy()
    d = seat_scores(p, SB) - seat_scores(p, SA)
    n = len(d)
    mean = float(d.mean()); se = float(d.std(ddof=1) / np.sqrt(n))
    dis = (p['overlap'] != 3).values
    out = {'n_deals': int(len(df)), 'n_passing': n, 'delta': mean, 'se': se,
           'ub95': mean + 1.645 * se, 'lb95': mean - 1.645 * se,
           't': mean / se if se > 0 else 0.0,
           'p_two_sided': float(2 * stats.t.sf(abs(mean / se), n - 1)) if se > 0 else 1.0,
           'disagree_rate': float(dis.mean()),
           'delta_given_disagree': float(d[dis].mean()) if dis.any() else 0.0,
           'se_given_disagree': float(d[dis].std(ddof=1) / np.sqrt(dis.sum())) if dis.sum() > 1 else 0.0,
           'overlap_hist': {int(k): int(v) for k, v in p['overlap'].value_counts().sort_index().items()},
           'delta_by_dir': {int(k): float((seat_scores(g, SB) - seat_scores(g, SA)).mean())
                            for k, g in p.groupby('dir')},
           'table_effect_others': float(((p[SB].values.sum(1) - seat_scores(p, SB)) -
                                         (p[SA].values.sum(1) - seat_scores(p, SA))).mean()),
           'moons_armR': int((p['moon_a'] >= 0).sum()), 'moons_armS': int((p['moon_b'] >= 0).sum()),
           'audited_moons_armR': int((p['moon_a'] == p['seat']).sum()),
           'audited_moons_armS': int((p['moon_b'] == p['seat']).sum()),
           'top_decile_share': float(np.sort(d)[:max(1, n // 10)].sum() / d.sum()) if d.sum() != 0 else None,
           'sd_per_deal': float(d.std(ddof=1))}
    return out, d


def main():
    B = load('B'); C = load('C'); D = load('D')
    b, dB = summarize(B)
    if b['delta'] <= -0.05 and b['ub95'] <= -0.03:
        verdict = 'BUILD'
    elif b['lb95'] > -0.05:
        verdict = 'CLOSE'
    else:
        verdict = 'INCONCLUSIVE'
    # block C: same deals (chunks 0-3), second search seed; agreement + paired value S1-S2
    Bc = B[B['chunk'] < 4].reset_index(drop=True)
    assert len(Bc) == len(C) and (Bc['seed'].values == C['seed'].values).all() and \
        (Bc['deal'].values == C['deal'].values).all(), 'block C rows do not align with block B chunks 0-3'
    pc = (Bc['dir'] != 3).values
    agree = (Bc['search_pass'].values[pc] == C['search_pass'].values[pc])
    ov = np.array([len(set(map(int, a.split())) & set(map(int, b_.split())))
                   for a, b_ in zip(Bc['search_pass'].values[pc], C['search_pass'].values[pc])])
    dS = seat_scores(Bc[pc], SB) - seat_scores(C[pc], SB)
    c = {'n_passing': int(pc.sum()), 'oracle_agreement_rate': float(agree.mean()),
         'oracle_overlap_hist': {int(k): int(v) for k, v in zip(*np.unique(ov, return_counts=True))},
         'delta_S1_minus_S2': float(dS.mean()), 'se': float(dS.std(ddof=1) / np.sqrt(len(dS))),
         't': float(dS.mean() / (dS.std(ddof=1) / np.sqrt(len(dS)))),
         'raw_vs_S2_overlap3_rate': float(np.mean([len(set(map(int, a.split())) & set(map(int, b_.split()))) == 3
                                                  for a, b_ in zip(Bc['raw_pass'].values[pc], C['search_pass'].values[pc])]))}
    c['null5_pass'] = abs(c['t']) < 2.6
    d, _ = summarize(D)
    out = {'prereg': 'docs/passing_audit_r12_prereg.md', 'primary_block_B': b,
           'verdict': verdict, 'bars': {'build': 'delta<=-0.05 and ub95<=-0.03', 'close': 'lb95>-0.05'},
           'block_C_oracle': c, 'block_D_anchor_field': d}
    with open('equity_data/verdicts/r12_passing_audit.json', 'w') as f:
        json.dump(out, f, indent=1)
    print(json.dumps(out, indent=1))
    print('VERDICT', verdict)


if __name__ == '__main__':
    main()
