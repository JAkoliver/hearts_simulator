"""League r14 stage 1 driver (docs/lead_routing_r14_prereg.md §4).

clone defense probes -> strength screen -> mechanical selection.
Resumable on the r11 pattern: every unit is skipped when its outputs
exist; outputs are written under tmp names and renamed at the unit's end;
the r9 preflight runs before EVERY unit (an `r9_STOP` file stops the chain
after the current unit). HALT-DEFAULT: any failing unit stops it.

    python scripts/r14_stage1.py --mode "low priority"   # or "full speed" / "headroom 0.25"
"""
import argparse
import json
import math
import os
import subprocess
import sys
import time

import numpy as np

D = 'equity_data/r14'
V62 = 'equity_data/exploiter_r11/r11_E50_ensemble.pth'           # d6990fa1
CANDS = {'LA': f'{D}/r14_LA_ensemble.pth', 'LB': f'{D}/r14_LB_ensemble.pth'}
ATTACKERS = ('shooter_sel_v2.pth', 'shooter_sel_v1.pth')
PROBE_SEED = 760_000_000
UNIT_SEEDS = (1_300_000_000, 1_400_000_000)
DEALS, SHARDS = 5000, 10
Z_S = -1.645          # S: one-sided p < 0.05, improvement
BAR_D = 0.10          # D: moons/match vs v6.2, both attackers
VERDICT = 'equity_data/verdicts/r14_stage1_screen.json'


def log(msg):
    line = f'{time.strftime("%Y-%m-%d %H:%M:%S")} {msg}'
    print(line, flush=True)
    with open(os.path.join(D, 'stage1.log'), 'a') as f:
        f.write(line + '\n')


def unit(name, stage, mode, cmd, outputs):
    if all(os.path.exists(o) for o in outputs):
        log(f'SKIP {name} (done)')
        return
    rc = subprocess.run([sys.executable, 'scripts/r9_preflight.py', '--stage', stage,
                         '--mode', mode]).returncode
    if rc != 0:
        log(f'HALT before {name}: preflight refused'); sys.exit(2)
    tmp = ['{}.tmp{}'.format(*os.path.splitext(o)) for o in outputs]
    full = [c if c not in outputs else tmp[outputs.index(c)] for c in cmd]
    log(f'START {name}')
    t0 = time.time()
    with open(os.path.join(D, f'{name}.log'), 'w') as lf:
        rc = subprocess.run(full, stdout=lf, stderr=subprocess.STDOUT).returncode
    if rc != 0:
        log(f'HALT {name} rc={rc}'); sys.exit(rc)
    for t, o in zip(tmp, outputs):
        os.replace(t, o)
    log(f'DONE {name} {time.time() - t0:.0f}s')


def mean_se(d):
    return float(d.mean()), float(d.std(ddof=1) / math.sqrt(len(d)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--mode', required=True)
    ap.add_argument('--workers', type=int, default=8)
    a = ap.parse_args()
    os.makedirs(D, exist_ok=True)
    if a.mode == 'full speed':
        os.environ['HEARTS_NO_LOWPRI'] = '1'; os.environ.pop('HEARTS_HEADROOM', None)
    elif a.mode.startswith('headroom'):
        os.environ['HEARTS_HEADROOM'] = a.mode.split()[1]
    elif a.mode == 'low priority':
        os.environ.pop('HEARTS_NO_LOWPRI', None); os.environ.pop('HEARTS_HEADROOM', None)
    else:
        sys.exit('mode must be "low priority", "full speed" or "headroom <x>"')
    if os.path.exists(VERDICT):
        sys.exit(f'{VERDICT} exists - stage 1 already read out')
    py = [sys.executable, '-u']

    # 1. clone defense probes (GPU; both candidates in one call per attacker, CRN 760M)
    for att in ATTACKERS:
        an = att.replace('.pth', '')
        js, cs = f'{D}/vecprobe_{an}.json', f'{D}/vecprobe_{an}.csv'
        unit(f'vecprobe_{an}', 'vecprobe', a.mode,
             py + ['defense_probe_vec.py', '--nets'] + list(CANDS.values()) +
             ['--base', V62, '--attacker', att, '--matches', '1000',
              '--seed', str(PROBE_SEED), '--out', cs, '--json', js], [cs, js])

    # 2. strength screen (CPU; identical deals for both candidates)
    for tag, path in CANDS.items():
        for u, seed in enumerate(UNIT_SEEDS):
            js, nf = f'{D}/strength_{tag}_u{u}.json', f'{D}/strength_{tag}_u{u}.npy'
            unit(f'strength_{tag}_u{u}', 'cpu', a.mode,
                 py + ['neutral_raw_eval.py', '--cand', path, '--base', V62,
                       '--deals', str(DEALS), '--seed', str(seed), '--shards', str(SHARDS),
                       '--workers', str(a.workers), '--diffs-out', nf, '--json', js],
                 [nf, js])

    # 3. eligibility + mechanical selection (prereg §4)
    probes = {att: json.load(open(f'{D}/vecprobe_{att.replace(".pth", "")}.json'))['results']
              for att in ATTACKERS}
    diffs = {tag: np.concatenate([np.load(f'{D}/strength_{tag}_u{u}.npy') for u in range(2)])
             for tag in CANDS}
    assert len({len(v) for v in diffs.values()}) == 1
    rows = {}
    for tag, path in CANDS.items():
        mu, se = mean_se(diffs[tag])
        row = {'n': len(diffs[tag]), 'delta_per_deal': mu, 'se': se, 'z': mu / se}
        for att in ATTACKERS:
            r = probes[att][os.path.basename(path)]
            row[att] = {'delta_moons': r['delta'], 'se': r['se']}
        row['S'] = bool(row['z'] <= Z_S)
        row['D'] = bool(all(row[att]['delta_moons'] <= BAR_D for att in ATTACKERS))
        row['eligible'] = row['S'] and row['D']
        rows[tag] = row
    bma = diffs['LB'] - diffs['LA']
    mu, se = mean_se(bma)
    paired = {'LB_minus_LA': mu, 'se': se, 'z': mu / se, 'LB_beats_LA': bool(mu / se <= Z_S)}
    elig = [t for t in CANDS if rows[t]['eligible']]
    if len(elig) == 2:
        sel = 'LB' if paired['LB_beats_LA'] else 'LA'
    elif len(elig) == 1:
        sel = elig[0]
    else:
        sel = None
    out = {'rows': rows, 'paired_LB_minus_LA': paired, 'eligible': elig, 'selected': sel,
           'bars': {'S_z': Z_S, 'D_moons': BAR_D}, 'comparator': V62,
           'probe_seed': PROBE_SEED, 'unit_seeds': UNIT_SEEDS}
    with open(VERDICT, 'w') as f:
        json.dump(out, f, indent=1)
    log(f'SCREEN {json.dumps(out)}')
    log(f'STAGE1_DONE selected={sel}')


if __name__ == '__main__':
    main()
