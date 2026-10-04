"""League r13 readouts (docs/exploiter_league_r13_prereg.md §3).

    python analyze_r13.py fires   # gate-fires check (after `ref` and E50's s0m00)
    python analyze_r13.py ni      # NI co-primaries from the gate JSON; exit 0 iff pass
    python analyze_r13.py gate    # the ONE registered defense test (needs all rows)

gate: paired E50 - v6.1 moons conceded per match, pooled over
  part 1: r11 gate shards 4..11 (256 matches) - E50's new rows vs E25's r11 rows
  part 2: 8 fresh shards (256 matches) - E50 and v6.1 both run fresh
n = 512, one-sided t, alpha 0.05, fewer moons. Reported: each part, the
pooled n=320 over shards 0,1,4..11, defender placement.
"""
import glob
import json
import math
import sys

import numpy as np
import pandas as pd
import scipy.stats as stats

R = 'equity_data/exploiter_r13'
R11 = 'equity_data/exploiter_r11/gate'          # E25 = v6.1 rows, r11 battery
R7 = 'equity_data/exploiter_r4/r7_gate'
COLS = ['seed', 'seat', 'deal', 'moon_success', 'defender_moon', 's0', 's1', 's2', 's3',
        't0', 't1', 't2', 't3']


def units(pattern):
    files = [p for p in sorted(glob.glob(pattern)) if not p.endswith('.tricks.csv')]
    return pd.concat([pd.read_csv(p) for p in files], ignore_index=True)


def per_match(df):
    out = {}
    for seed, g in df.groupby('seed'):
        last = g.iloc[-1]
        totals = np.array([last[f't{i}'] for i in range(4)], dtype=float)
        shooter = int(last['seat'])
        order = np.argsort(np.argsort(totals)) + 1
        defs = [s for s in range(4) if s != shooter]
        out[int(seed)] = (int(g['moon_success'].sum()), float(np.mean(order[defs])))
    return out


def paired(c, b):
    keys = sorted(set(c) & set(b))
    d = np.array([c[k][0] - b[k][0] for k in keys], dtype=float)
    n = len(d); mean = float(d.mean()); se = float(d.std(ddof=1) / np.sqrt(n))
    t = mean / se if se > 0 else 0.0
    return {'n': n, 'delta': mean, 'se': se, 't': t, 'p_one_sided': float(stats.t.cdf(t, n - 1)),
            'cand_mean': float(np.mean([c[k][0] for k in keys])),
            'base_mean': float(np.mean([b[k][0] for k in keys])),
            'cand_def_place': float(np.mean([c[k][1] for k in keys])),
            'base_def_place': float(np.mean([b[k][1] for k in keys]))}, d


def rows(df, seed):
    return df[df['seed'] == seed][COLS].reset_index(drop=True)


def fires():
    seed = 720260806
    ref = rows(pd.read_csv(f'{R}/gate_ref/s0m00.csv'), seed)
    v61 = rows(pd.read_csv(f'{R11}/s0m00.csv'), seed)
    e50 = rows(pd.read_csv(f'{R}/gate_e50/s0m00.csv'), seed)
    champ = rows(pd.read_csv(f'{R7}/base_0.csv'), seed)
    same = ref.equals(v61)
    d1, d2 = not e50.equals(v61), not e50.equals(champ)
    print(f'ref (v6.1 one-match run now) == E25 r11 row: {same}')
    print(f'E50 s0m00 differs from v6.1 rows: {d1}; from champion rows: {d2}')
    ok = same and d1 and d2
    print('GATE-FIRES ' + ('PASS' if ok else 'FAIL'))
    return ok


def ni():
    v = json.load(open('equity_data/verdicts/r13_E50_ni_n6400.json'))
    n = v['n']; a, b = v['discordant']; dw = (a - b) / n
    se = math.sqrt((a + b) / n ** 2 - dw * dw / n)
    ub = v['dplace_mean'] + 1.645 * v['dplace_se']
    out = {'n': n, 'placement': {'dplace': v['dplace_mean'], 'se': v['dplace_se'], 'ub95': ub,
                                 'bar': 0.030, 'pass': ub <= 0.030},
           'win_rate': {'win_cand': v['win_a'], 'win_v61': v['win_b'], 'discordant': [a, b],
                        'dwin': dw, 'se': se, 'lb95': dw - 1.645 * se, 'bar': -0.025,
                        'pass': dw - 1.645 * se >= -0.025},
           'dscore': {'mean': v['dscore_mean'], 'se': v['dscore_se']}, 'seconds': v['seconds']}
    out['ni_pass'] = out['placement']['pass'] and out['win_rate']['pass']
    json.dump(out, open('equity_data/verdicts/r13_E50_ni_verdict.json', 'w'), indent=1)
    print(json.dumps(out, indent=1))
    return out['ni_pass']


def gate():
    e50_1 = per_match(units(f'{R}/gate_e50/s*m*.csv'))
    v61_1 = per_match(units(f'{R11}/s*m*.csv'))
    prim = lambda d: {k: v for k, v in d.items() if (k - 720260806) // 1000000 in range(4, 12)}
    e50_2 = per_match(units(f'{R}/ext_e50/x*m*.csv'))
    v61_2 = per_match(units(f'{R}/ext_v61/x*m*.csv'))
    p1, d1 = paired(prim(e50_1), prim(v61_1))
    p2, d2 = paired(e50_2, v61_2)
    assert p1['n'] == 256 and p2['n'] == 256, (p1['n'], p2['n'])
    d = np.concatenate([d1, d2]); n = len(d)
    mean = float(d.mean()); se = float(d.std(ddof=1) / np.sqrt(n)); t = mean / se
    primary = {'n': n, 'delta': mean, 'se': se, 't': t, 'p_one_sided': float(stats.t.cdf(t, n - 1))}
    primary['pass'] = bool(primary['p_one_sided'] < 0.05 and mean < 0)
    out = {'primary_pooled_n512': primary, 'part1_r11_shards_4_11': p1, 'part2_fresh_shards': p2,
           'r11_shards_n320': paired(e50_1, v61_1)[0]}
    json.dump(out, open('equity_data/verdicts/r13_E50_defense_gate.json', 'w'), indent=1)
    print(json.dumps(out, indent=1))
    print('DEFENSE GATE ' + ('PASS' if primary['pass'] else 'FAIL'))
    return primary['pass']


if __name__ == '__main__':
    sys.exit(0 if {'fires': fires, 'ni': ni, 'gate': gate}[sys.argv[1]]() else 1)
