"""League r15 stage 1 driver (docs/router_band_r15_prereg.md §4).

clone defense probes -> moon-defense position set (report only) -> points
screen on the moon replay's field -> mechanical selection.
Resumable on the r14 pattern: a unit is skipped when its DONE marker or
outputs exist; the r9 preflight runs before EVERY unit (an `r9_STOP` file
stops the chain after the current unit). HALT-DEFAULT: any failing unit or
integrity check stops it.

    python scripts/r15_stage1.py --mode "full speed"   # or "low priority" / "headroom 0.5"
"""
import argparse
import glob
import json
import math
import os
import subprocess
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
os.chdir(ROOT)
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, 'scripts'))

D = 'equity_data/r15'
V62 = 'equity_data/exploiter_r11/r11_E50_ensemble.pth'           # d6990fa1
CANDS = {'R0': f'{D}/r15_R0_ensemble.pth', 'R50': f'{D}/r15_R50_ensemble.pth'}
ATTACKERS = ('shooter_sel_v2.pth', 'shooter_sel_v1.pth')
PROBE_SEED = 760_000_000
UNIT_BLOCKS = (1_732_000_000, 1_733_000_000)
DEALS = 9000
CHUNKS = DEALS // 9
Z_S = -1.645          # S: one-sided p < 0.05, improvement
BAR_D = 0.10          # D: moons/match vs v6.2, both attackers
VERDICT = 'equity_data/verdicts/r15_stage1_screen.json'


def log(msg):
    line = f'{time.strftime("%Y-%m-%d %H:%M:%S")} {msg}'
    print(line, flush=True)
    with open(os.path.join(D, 'stage1.log'), 'a') as f:
        f.write(line + '\n')


def preflight(name, stage, mode):
    rc = subprocess.run([sys.executable, 'scripts/r9_preflight.py', '--stage', stage,
                         '--mode', mode]).returncode
    if rc != 0:
        log(f'HALT before {name}: preflight refused'); sys.exit(2)


def unit(name, stage, mode, cmd, outputs=None, done=None, check=None):
    """outputs: files written under tmp names (renamed at the end);
    done: a marker written after the command succeeds and check() passes."""
    if (outputs and all(os.path.exists(o) for o in outputs)) or (done and os.path.exists(done)):
        log(f'SKIP {name} (done)')
        return
    preflight(name, stage, mode)
    full = cmd
    if outputs:
        tmp = ['{}.tmp{}'.format(*os.path.splitext(o)) for o in outputs]
        full = [c if c not in outputs else tmp[outputs.index(c)] for c in cmd]
    log(f'START {name}')
    t0 = time.time()
    with open(os.path.join(D, f'{name}.log'), 'a') as lf:
        rc = subprocess.run(full, stdout=lf, stderr=subprocess.STDOUT).returncode
    if rc != 0:
        log(f'HALT {name} rc={rc}'); sys.exit(rc)
    if outputs:
        for t, o in zip(tmp, outputs):
            os.replace(t, o)
    if check and not check():
        log(f'HALT {name}: output check failed'); sys.exit(3)
    if done:
        with open(done, 'w') as f:
            f.write(f'{time.strftime("%Y-%m-%d %H:%M:%S")} {time.time() - t0:.0f}s\n')
    log(f'DONE {name} {time.time() - t0:.0f}s')


def stats(xs):
    n = len(xs)
    m = sum(xs) / n
    sd = math.sqrt(sum((x - m) ** 2 for x in xs) / (n - 1))
    se = sd / math.sqrt(n)
    return {'n': n, 'mean': round(m, 5), 'se': round(se, 5),
            'z': round(m / se, 3) if se > 0 else None}


def screen_dir(tag, u):
    return f'{D}/screen_{tag}_u{u}'


def load_rows(path):
    rows = {}
    for p in sorted(glob.glob(os.path.join(path, 'play', '*.jsonl'))):
        with open(p, encoding='utf-8') as f:
            for line in f:
                r = json.loads(line)
                rows[r['i']] = r
    return rows


def readout():
    import moon_replay as mr
    import moon_defense_set as mds
    opp = lambda r, seat: r['moon'] >= 0 and r['moon'] != seat          # noqa: E731
    S = lambda r, arm: r[arm]['pts'][r['seat']]                         # noqa: E731
    deltas = {t: [] for t in CANDS}
    extra = {t: {'nomoon': [], 'kinds': {}, 'cand_moons': 0, 'v62_moons': 0} for t in CANDS}
    for u, block in enumerate(UNIT_BLOCKS):
        sched = mr.schedule(block)
        rows = {t: load_rows(screen_dir(t, u)) for t in CANDS}
        idx = sorted(rows['R0'])
        if any(sorted(rows[t]) != list(range(DEALS)) for t in CANDS):
            log(f'HALT readout: unit {u} does not hold deals 0..{DEALS - 1} for every candidate')
            sys.exit(4)
        for i in idx:
            r0, r50 = rows['R0'][i], rows['R50'][i]
            if (r0['seat'], r0['specs'], r0['b']['act'], r0['b']['pts']) != \
                    (r50['seat'], r50['specs'], r50['b']['act'], r50['b']['pts']):
                log(f'HALT readout: unit {u} deal {i}: v6.2 arm differs between candidates (CRN broken)')
                sys.exit(5)
        for t in CANDS:
            for i in idx:
                r = rows[t][i]
                d = S(r, 'a') - S(r, 'b')
                deltas[t].append(d)
                e = extra[t]
                e['cand_moons'] += opp(r['a'], r['seat'])
                e['v62_moons'] += opp(r['b'], r['seat'])
                if r['a']['moon'] < 0 and r['b']['moon'] < 0:
                    e['nomoon'].append(d)
                e['kinds'].setdefault(mr._kind(r, sched), []).append(d)
    probes = {att: json.load(open(f'{D}/vecprobe_{att.replace(".pth", "")}.json'))['results']
              for att in ATTACKERS}
    pos = mds.load_set()
    ref = {r['k']: r for r in mds.load_eval('v6.2')}
    out_rows = {}
    for t, path in CANDS.items():
        st = stats(deltas[t])
        row = {'points_cand_minus_v62': st}
        for att in ATTACKERS:
            r = probes[att][os.path.basename(path)]
            row[att] = {'delta_moons': r['delta'], 'se': r['se']}
        row['S'] = bool(st['z'] is not None and st['z'] <= Z_S)
        row['D'] = bool(all(row[att]['delta_moons'] <= BAR_D for att in ATTACKERS))
        row['eligible'] = row['S'] and row['D']
        e = extra[t]
        n = len(deltas[t])
        ce = {r['k']: r for r in mds.load_eval(f'r15_{t}')}
        cset = {}
        for setname in ('stop', 'false_alarm'):
            ps = [p for p in pos if p['set'] == setname]
            om = lambda R, p: 1.0 if 0 <= R[p['k']]['moon'] != p['seat'] else 0.0   # noqa: E731
            cset[setname] = {
                'points_cand_minus_v62': stats([ce[p['k']]['pts'][p['seat']] - ref[p['k']]['pts'][p['seat']]
                                                for p in ps]),
                'opp_moons_cand_minus_v62': stats([om(ce, p) - om(ref, p) for p in ps])}
        row['report_only'] = {
            'opp_moon_rate': {'cand': round(e['cand_moons'] / n, 5), 'v6.2': round(e['v62_moons'] / n, 5)},
            'points_no_moon_either_arm': stats(e['nomoon']),
            'points_by_table': {k: stats(v) for k, v in sorted(e['kinds'].items())},
            'moon_defense_set': cset}
        out_rows[t] = row
    pair = stats([b - a for a, b in zip(deltas['R0'], deltas['R50'])])
    paired = {'R50_minus_R0': pair, 'R50_beats_R0': bool(pair['z'] is not None and pair['z'] <= Z_S)}
    elig = [t for t in CANDS if out_rows[t]['eligible']]
    sel = ('R50' if paired['R50_beats_R0'] else 'R0') if len(elig) == 2 else (elig[0] if elig else None)
    out = {'rows': out_rows, 'paired': paired, 'eligible': elig, 'selected': sel,
           'bars': {'S_z': Z_S, 'D_moons': BAR_D}, 'comparator': V62, 'probe_seed': PROBE_SEED,
           'unit_blocks': UNIT_BLOCKS, 'deals_per_candidate': len(deltas['R0'])}
    os.makedirs(os.path.dirname(VERDICT), exist_ok=True)
    with open(VERDICT, 'w') as f:
        json.dump(out, f, indent=1)
    log(f'SCREEN {json.dumps({t: {k: out_rows[t][k] for k in ("points_cand_minus_v62", "S", "D", "eligible")} for t in CANDS})}')
    log(f'PAIRED {json.dumps(paired)}')
    log(f'STAGE1_DONE selected={sel}')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--mode', required=True)
    ap.add_argument('--readout-only', action='store_true')
    a = ap.parse_args()
    os.makedirs(D, exist_ok=True)
    if a.mode == 'full speed':
        os.environ['HEARTS_NO_LOWPRI'] = '1'; os.environ.pop('HEARTS_HEADROOM', None); procs = 16
    elif a.mode.startswith('headroom'):
        x = float(a.mode.split()[1])
        os.environ['HEARTS_HEADROOM'] = str(x); procs = max(2, round(16 * x))
    elif a.mode == 'low priority':
        os.environ.pop('HEARTS_NO_LOWPRI', None); os.environ.pop('HEARTS_HEADROOM', None); procs = 16
    else:
        sys.exit('mode must be "low priority", "full speed" or "headroom <x>"')
    if os.path.exists(VERDICT):
        sys.exit(f'{VERDICT} exists - stage 1 already read out')
    py = [sys.executable, '-u']
    if not a.readout_only:
        # 1. clone defense probes (GPU; both candidates per call, CRN 760M, base = v6.2)
        for att in ATTACKERS:
            an = att.replace('.pth', '')
            js, cs = f'{D}/vecprobe_{an}.json', f'{D}/vecprobe_{an}.csv'
            unit(f'vecprobe_{an}', 'vecprobe', a.mode,
                 py + ['defense_probe_vec.py', '--nets'] + list(CANDS.values()) +
                 ['--base', V62, '--attacker', att, '--matches', '1000',
                  '--seed', str(PROBE_SEED), '--out', cs, '--json', js], outputs=[cs, js])
        # 2. moon-defense position set (report only)
        for t, path in CANDS.items():
            ev = f'equity_data/moon_defense_set/eval/r15_{t}.jsonl'
            unit(f'posset_{t}', 'cpu', a.mode,
                 py + ['scripts/moon_defense_set.py', 'eval', '--net', path, '--tag', f'r15_{t}',
                       '--mode', a.mode, '--procs', str(procs)],
                 done=f'{D}/posset_{t}.DONE', check=lambda ev=ev: os.path.exists(ev))
        # 3. points screen on the moon replay's field (same deals for both candidates)
        for u, block in enumerate(UNIT_BLOCKS):
            for t, path in CANDS.items():
                out = screen_dir(t, u)
                unit(f'screen_{t}_u{u}', 'cpu', a.mode,
                     py + ['scripts/moon_replay.py', 'play', '--arm-a', path, '--block', str(block),
                           '--units', str(DEALS), '--procs', str(procs), '--mode', a.mode, '--out', out],
                     done=f'{out}/DONE',
                     check=lambda out=out: len(glob.glob(os.path.join(out, 'play', '*.jsonl'))) == CHUNKS)
    # 4. eligibility + mechanical selection (prereg §4)
    readout()


if __name__ == '__main__':
    main()
