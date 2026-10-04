"""Round 12' stage 2 driver (docs/threat_bank_r12b_prereg.md §5, freeze §14).

P1 router -> P2 specialists (2 taus x 2 seeds) -> P2 selection -> exposure
census -> cells A/B/C -> clone probes -> cost screen (D-eligible modules
only) -> mechanical selection. Resumable: a unit is skipped when its
outputs exist; outputs are written tmp-then-rename; the r9 preflight runs
before every unit (so `r9_STOP` halts the chain after the current unit).
HALT-DEFAULT.

    python scripts/r12b_stage2.py --mode "full speed"     # or "headroom 0.25"
"""
import argparse
import glob
import json
import os
import subprocess
import sys
import time

import numpy as np

D = 'equity_data/threat_bank'
CELLS = f'{D}/cells'
BANK = f'{D}/bank_K256/u*.tbk'
V61 = 'equity_data/exploiter_r11/r11_E25_ensemble.pth'        # 710c2102 (comparator)
R7 = 'hybrid_champ_arma_moonhead_0p1.pth'                     # base of the r11 strength rows
E25_DIFFS = 'equity_data/exploiter_r11/strength_E25_u{u}.npy'  # v6.1's per-deal diffs vs R7
ATTACKERS = ('shooter_sel_v2.pth', 'shooter_sel_v1.pth')
UNIT_SEEDS = (1_100_000_000, 1_200_000_000)
TAUS = {'a': 0.0057, 'b': 0.0019}
BAR_DEF, BAR_COST, TIE, ENT_CAP = -0.15, 0.030, 0.05, 1.0


def log(msg):
    line = f'{time.strftime("%Y-%m-%d %H:%M:%S")} {msg}'
    print(line, flush=True)
    with open(f'{D}/stage2.log', 'a') as f:
        f.write(line + '\n')


def unit(name, stage, mode, cmd, outputs):
    if outputs and all(os.path.exists(o) for o in outputs):   # units with no file outputs are guarded by their .done marker
        log(f'SKIP {name} (done)'); return
    rc = subprocess.run([sys.executable, 'scripts/r9_preflight.py', '--stage', stage, '--mode', mode]).returncode
    if rc != 0:
        log(f'HALT before {name}: preflight refused'); sys.exit(2)
    tmp = ['{}.tmp{}'.format(*os.path.splitext(o)) for o in outputs]
    full = [c if c not in outputs else tmp[outputs.index(c)] for c in cmd]
    log(f'START {name}'); t0 = time.time()
    with open(f'{D}/stage2_{name}.log', 'w') as lf:
        rc = subprocess.run(full, stdout=lf, stderr=subprocess.STDOUT).returncode
    if rc != 0:
        log(f'HALT {name} rc={rc}'); sys.exit(rc)
    for t, o in zip(tmp, outputs):
        os.replace(t, o)
    log(f'DONE {name} {time.time() - t0:.0f}s')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--mode', required=True)
    ap.add_argument('--workers', type=int, default=8)
    a = ap.parse_args()
    os.makedirs(CELLS, exist_ok=True)
    if a.mode == 'full speed':
        os.environ['HEARTS_NO_LOWPRI'] = '1'; os.environ.pop('HEARTS_HEADROOM', None)
    elif a.mode.startswith('headroom'):
        os.environ['HEARTS_HEADROOM'] = a.mode.split()[1]
    else:
        sys.exit('mode must be "full speed" or "headroom <x>"')
    py = [sys.executable, '-u']

    # 1. P1 router (the trainer writes <out>.pth / <out>.json itself; done-marker = the json's best_epoch)
    if not (os.path.exists(f'{D}/p1.pth') and os.path.exists(f'{D}/p1.done')):
        unit('p1', 'vecprobe', a.mode, py + ['r12b_router.py', '--data', BANK, '--out', f'{D}/p1', '--seed', '1'], [])
        open(f'{D}/p1.done', 'w').write('ok')
    else:
        log('SKIP p1 (done)')
    # 2. P2 specialists
    runs = [(t, s) for t in TAUS for s in (1, 2)]
    for t, s in runs:
        tag = f'p2_t{t}_s{s}'
        if os.path.exists(f'{D}/{tag}.done'):
            log(f'SKIP {tag} (done)'); continue
        unit(tag, 'trainer', a.mode, py + ['r12b_distill.py', '--data', BANK, '--out', f'{D}/{tag}',
                                           '--tau', str(TAUS[t]), '--seed', str(s)], [])
        open(f'{D}/{tag}.done', 'w').write('ok')
    # 3. P2 selection: highest holdout equity captured by the net's argmax, entropy <= cap
    cands = []
    for t, s in runs:
        j = json.load(open(f'{D}/p2_t{t}_s{s}.json'))
        for ep, m in j['epochs'].items():
            cands.append({'tag': f'p2_t{t}_s{s}', 'epoch': int(ep), 'tau': TAUS[t], 'seed': s,
                          'captured': m['equity_captured']['net'], 'entropy': m['entropy'],
                          'agree': m['search_argmax_agreement'], 'kl': m['kl']})
        ref = j['epoch0']
    ok = [c for c in cands if c['entropy'] <= ENT_CAP]
    best = max(ok, key=lambda c: c['captured']) if ok else None
    p2sel = {'candidates': cands, 'selected': best, 'reference_epoch0_B1': ref, 'entropy_cap': ENT_CAP}
    json.dump(p2sel, open('equity_data/verdicts/r12b_p2_selection.json', 'w'), indent=1)
    log(f'P2 SELECTED {best}')
    p2 = f"{D}/{best['tag']}.ep{best['epoch']}.pth" if best else None

    # 4. census (outcome-blind) -> thetas
    cj = f'{D}/census.json'
    unit('census', 'vecprobe', a.mode, py + ['r12b_census.py', '--p1', f'{D}/p1.pth', '--json', cj], [cj])
    arms = {}
    for vol, th in json.load(open(cj))['arms'].items():
        if th not in arms.values():
            arms[vol] = th
    log(f'THETAS {arms}')

    # 5. cells
    mods = {}
    for vol, th in arms.items():
        mods[f'A{vol}'] = ['--cell', 'A', '--p1', f'{D}/p1.pth', '--theta', str(th)]
    if p2:
        mods['B'] = ['--cell', 'B', '--p2', p2]
        for vol, th in arms.items():
            mods[f'C{vol}'] = ['--cell', 'C', '--p1', f'{D}/p1.pth', '--theta', str(th), '--p2', p2]
    for tag, args in mods.items():
        if not os.path.exists(f'{CELLS}/r12b_{tag}_ensemble.pth'):
            subprocess.run(py + ['assemble_r12b_candidate.py', '--tag', tag] + args, check=True)
    ckpt = {tag: f'{CELLS}/r12b_{tag}_ensemble.pth' for tag in mods}
    log(f'CELLS {list(ckpt)}')

    # 6. clone probes vs v6.1 (CRN seeds 760M, all modules in one call per attacker)
    for att in ATTACKERS:
        an = att.replace('.pth', '')
        js, cs = f'{D}/vecprobe_{an}.json', f'{D}/vecprobe_{an}.csv'
        unit(f'vecprobe_{an}', 'vecprobe', a.mode,
             py + ['defense_probe_vec.py', '--nets'] + list(ckpt.values()) +
             ['--base', V61, '--attacker', att, '--matches', '1000', '--seed', '760000000',
              '--out', cs, '--json', js], [cs, js])
    probes = {att: json.load(open(f'{D}/vecprobe_{att.replace(".pth", "")}.json'))['results'] for att in ATTACKERS}
    rows = {}
    for tag, path in ckpt.items():
        row = {att: {'delta': probes[att][os.path.basename(path)]['delta'],
                     'se': probes[att][os.path.basename(path)]['se']} for att in ATTACKERS}
        row['D'] = bool(all(row[att]['delta'] <= BAR_DEF for att in ATTACKERS))
        rows[tag] = row
    log('DEFENSE ' + json.dumps({t: [round(r[a_]['delta'], 3) for a_ in ATTACKERS] + [r['D']] for t, r in rows.items()}))

    # 7. cost screen on D-eligible modules only (a module failing D cannot be selected)
    ref = np.concatenate([np.load(E25_DIFFS.format(u=u)) for u in range(2)])
    for tag in [t for t in ckpt if rows[t]['D']]:
        for u, seed in enumerate(UNIT_SEEDS):
            js, nf = f'{D}/strength_{tag}_u{u}.json', f'{D}/strength_{tag}_u{u}.npy'
            unit(f'strength_{tag}_u{u}', 'cpu', a.mode,
                 py + ['neutral_raw_eval.py', '--cand', ckpt[tag], '--base', R7, '--deals', '5000',
                       '--seed', str(seed), '--shards', '10', '--workers', str(a.workers),
                       '--diffs-out', nf, '--json', js], [nf, js])
        d = np.concatenate([np.load(f'{D}/strength_{tag}_u{u}.npy') for u in range(2)])
        rows[tag]['cost_vs_v61'] = float((d - ref).mean())
        rows[tag]['cost_se'] = float((d - ref).std(ddof=1) / np.sqrt(len(d)))
        rows[tag]['C'] = bool(rows[tag]['cost_vs_v61'] <= BAR_COST)
    elig = [t for t in ckpt if rows[t]['D'] and rows[t].get('C')]
    sel = None
    if elig:
        gain = {t: float(np.mean([rows[t][att]['delta'] for att in ATTACKERS])) for t in elig}
        top = min(gain.values())
        close = [t for t in elig if gain[t] - top <= TIE]
        sel = min(close, key=lambda t: rows[t]['cost_vs_v61'])
    out = {'thetas': arms, 'p2': p2, 'modules': rows, 'eligible': elig, 'selected': sel,
           'bars': {'defense': BAR_DEF, 'cost': BAR_COST, 'tie': TIE}}
    json.dump(out, open('equity_data/verdicts/r12b_stage2_frontier.json', 'w'), indent=1)
    log(f'FRONTIER {json.dumps(out)}')
    log(f'STAGE2_DONE selected={sel}')


if __name__ == '__main__':
    main()
