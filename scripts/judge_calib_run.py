"""Judge calibration check driver (docs/judge_calibration_prereg.md §8, §11).

    python scripts/judge_calib_run.py --mode "low priority" n1      # null contract N1 (judge unchanged)
    python scripts/judge_calib_run.py --mode "low priority" n4cpp   # C++ side of N4 (200 screen deals)
    python scripts/judge_calib_run.py --mode "low priority" probe   # pace probe = calib unit u000
    python scripts/judge_calib_run.py --mode "low priority" run     # all 48 calib units, <= 2 wide

Units replay T0 Part A exactly (seeds 900,000,000 + u*8,000, 8 matches,
--bank-select all, decision-keyed, sample 16; Part A's driver.log). Each
unit writes equity_data/judge_calib/units/uNNN.cal under a tmp name and
renames it at rc 0, so the chain is resumable; the r9 preflight runs before
every launch, and an `r9_STOP` file stops new launches. HALT-DEFAULT: a
failing unit stops the chain. Mode "low priority" = BelowNormal, no pacing.
"""
import argparse
import os
import subprocess
import sys
import time

EXE = os.path.abspath(os.path.join('build', 'Release', 'SearchEval_669a2483.exe'))
DIAG = 'equity_data/threat_bank/v61_diag_882.pt'           # 6971d311
SEARCH = 'hearts_ai_search_match.pt'                         # 3a2abd36
EQ = 'hearts_equity.pt'                                      # efdfee07
SCREEN = 'equity_data/exploiter_r11/r11_E50_ensemble_882.pt'  # v6.2 trace 228c8f35
ANCHOR = 'legacy_v3_pass238/hearts_ai_grandmaster_v3_milestone7.pt'
OUT = 'equity_data/judge_calib'
UNITS = 48
COMMON = ['--matches', '8', '--bank-select', 'all', '--bank-seed-key', 'decision',
          '--bank-sample', '16', '--bank-k', '256', '--bank-seeds', '2']
N4_SEED, N4_DEALS = 5_570_000, 200       # throwaway seed, audited unused (freeze record)
BELOW_NORMAL = 0x00004000


def log(msg):
    line = f'{time.strftime("%Y-%m-%d %H:%M:%S")} {msg}'
    print(line, flush=True)
    with open(os.path.join(OUT, 'run.log'), 'a') as f:
        f.write(line + '\n')


def preflight(mode, allow_running=False):
    cmd = [sys.executable, 'scripts/r9_preflight.py', '--stage', 'searchsel', '--mode', mode]
    if allow_running:
        cmd.append('--allow-running')
    return subprocess.run(cmd).returncode == 0


def flags():
    return 0 if os.environ.get('HEARTS_NO_LOWPRI') == '1' else BELOW_NORMAL


def calib_cmd(u, out):
    return [EXE, '--search-model', SEARCH, '--equity-model', EQ, '--opponent-model', DIAG,
            '--judge-calib', '--k', '64', '--seed', str(900_000_000 + u * 8000), '--cuda',
            *COMMON, '--bank-max-states', '0', '--calib-screen-model', SCREEN,
            '--anchor-model', ANCHOR, '--calib-out', out, '--calib-n6', '50']


def run_one(name, cmd, final, mode):
    if not preflight(mode):
        log(f'HALT before {name}: preflight refused'); sys.exit(2)
    log(f'START {name}')
    t0 = time.time()
    with open(os.path.join(OUT, f'{name}.log'), 'w') as lf:
        rc = subprocess.run(cmd, stdout=lf, stderr=subprocess.STDOUT,
                            creationflags=flags()).returncode
    if rc != 0:
        log(f'HALT {name} rc={rc}'); sys.exit(rc)
    if final:
        os.replace(final + '.tmp', final)
    log(f'DONE {name} {time.time() - t0:.0f}s')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--mode', required=True)
    ap.add_argument('what', choices=['n1', 'n4cpp', 'probe', 'run'])
    a = ap.parse_args()
    if a.mode == 'full speed':
        os.environ['HEARTS_NO_LOWPRI'] = '1'
    elif a.mode == 'low priority':
        os.environ.pop('HEARTS_NO_LOWPRI', None)
    else:
        sys.exit('mode must be "low priority" or "full speed"')
    os.makedirs(f'{OUT}/units', exist_ok=True)

    if a.what == 'n1':
        out = f'{OUT}/n1_u000.tbk'
        run_one('n1', [EXE, '--search-model', SEARCH, '--equity-model', EQ, '--opponent-model',
                       DIAG, '--threat-bank', '--k', '64', '--seed', '900000000', '--cuda',
                       *COMMON, '--bank-max-states', '30', '--bank-out', out + '.tmp'],
                out, a.mode)
    elif a.what == 'n4cpp':
        out = f'{OUT}/n4_cpp.csv'
        run_one('n4cpp', [EXE, '--search-model', SEARCH, '--calib-n4', str(N4_DEALS),
                          '--seed', str(N4_SEED), '--cuda', '--calib-screen-model', SCREEN,
                          '--anchor-model', ANCHOR, '--out', out + '.tmp'], out, a.mode)
    elif a.what == 'probe':
        out = f'{OUT}/units/u000.cal'
        if os.path.exists(out):
            sys.exit('u000 exists')
        run_one('probe_u000', calib_cmd(0, out + '.tmp'), out, a.mode)
    else:
        todo = [u for u in range(UNITS) if not os.path.exists(f'{OUT}/units/u{u:03d}.cal')]
        log(f'RUN_START mode={a.mode} todo={len(todo)}')
        live = {}
        fail = False
        while (todo or live) and not fail:
            for u, (p, t0) in list(live.items()):
                rc = p.poll()
                if rc is None:
                    continue
                del live[u]
                fin = f'{OUT}/units/u{u:03d}.cal'
                if rc != 0:
                    log(f'HALT u{u:03d} rc={rc}'); fail = True
                else:
                    os.replace(fin + '.tmp', fin)
                    log(f'DONE u{u:03d} {time.time() - t0:.0f}s')
            stop = os.path.exists('r9_STOP')
            if todo and len(live) < 2 and not fail and not stop:
                if not preflight(a.mode, allow_running=bool(live)):
                    log('HALT: preflight refused'); fail = True; continue
                u = todo.pop(0)
                fin = f'{OUT}/units/u{u:03d}.cal'
                lf = open(f'{OUT}/units/u{u:03d}.log', 'w')
                p = subprocess.Popen(calib_cmd(u, fin + '.tmp'), stdout=lf,
                                     stderr=subprocess.STDOUT, creationflags=flags())
                live[u] = (p, time.time())
                log(f'START u{u:03d}')
                time.sleep(2)
                continue
            if stop and not live:
                log('STOP file seen; no units running'); break
            time.sleep(10)
        for p, _ in live.values():
            p.wait()
        left = sum(not os.path.exists(f'{OUT}/units/u{u:03d}.cal') for u in range(UNITS))
        log(f'RUN_END missing={left}')
        if left == 0 and not fail:
            log('CALIB_DONE')
        sys.exit(1 if fail else 0)


if __name__ == '__main__':
    main()
