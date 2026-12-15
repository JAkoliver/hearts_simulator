"""Field split diagnostic driver (docs/field_split_prereg.md §8, §10, §11).

    python scripts/field_split_run.py --mode "low priority" probe        # u000 at M0 = 32 (pace probe + M rule input)
    python scripts/field_split_run.py --mode "low priority" n5           # u000 repeat, first 20 states (N5)
    python scripts/field_split_run.py --mode "low priority" n5b --m M    # u000 at the chosen M, first 20 states (N5b)
    python scripts/field_split_run.py --mode "low priority" run --m M    # units u001-u047 at M, <= 2 wide

Units replay T0 Part A exactly (seeds 900,000,000 + u*8,000, 8 matches,
--bank-select all, decision-keyed, sample 16), as the judge calibration
units do. World-sampling seeds = unit seed + decision index + FS_OFFSET
(audited unused at freeze). Each unit writes equity_data/field_split/units/
uNNN.fsp under a tmp name and renames it at rc 0 (resumable); the r9
preflight runs before every launch and an `r9_STOP` file stops new launches.
HALT-DEFAULT: a failing unit stops the chain.
"""
import argparse
import os
import subprocess
import sys
import time

EXE = os.path.abspath(os.path.join('build', 'Release', 'SearchEval_564e536a.exe'))
DIAG = 'equity_data/threat_bank/v61_diag_882.pt'           # 6971d311
SEARCH = 'hearts_ai_search_match.pt'                         # 3a2abd36
EQ = 'hearts_equity.pt'                                      # efdfee07
SCREEN = 'equity_data/exploiter_r11/r11_E50_ensemble_882.pt'  # v6.2 trace 228c8f35
ANCHOR = 'legacy_v3_pass238/hearts_ai_grandmaster_v3_milestone7.pt'
OUT = 'equity_data/field_split'
UNITS = 48
M0 = 32
FS_OFFSET = 800_000_000          # world seeds 1,700,000,000 .. 1,700,384,000 + decision
COMMON = ['--matches', '8', '--bank-select', 'all', '--bank-seed-key', 'decision',
          '--bank-sample', '16', '--bank-k', '256', '--bank-seeds', '2']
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


def fs_cmd(u, m, out, max_states=0):
    return [EXE, '--search-model', SEARCH, '--equity-model', EQ, '--opponent-model', DIAG,
            '--field-split', str(m), '--fs-seed-offset', str(FS_OFFSET),
            '--k', '64', '--seed', str(900_000_000 + u * 8000), '--cuda',
            *COMMON, '--bank-max-states', str(max_states), '--calib-screen-model', SCREEN,
            '--anchor-model', ANCHOR, '--calib-out', out, '--calib-n6', '50']


def run_one(name, cmd, final, mode, logpath):
    if not preflight(mode):
        log(f'HALT before {name}: preflight refused'); sys.exit(2)
    log(f'START {name}')
    t0 = time.time()
    with open(logpath, 'w') as lf:
        rc = subprocess.run(cmd, stdout=lf, stderr=subprocess.STDOUT,
                            creationflags=flags()).returncode
    if rc != 0:
        log(f'HALT {name} rc={rc}'); sys.exit(rc)
    os.replace(final + '.tmp', final)
    log(f'DONE {name} {time.time() - t0:.0f}s')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--mode', required=True)
    ap.add_argument('--m', type=int, default=None)
    ap.add_argument('what', choices=['probe', 'n5', 'n5b', 'run'])
    a = ap.parse_args()
    if a.mode == 'full speed':
        os.environ['HEARTS_NO_LOWPRI'] = '1'
    elif a.mode == 'low priority':
        os.environ.pop('HEARTS_NO_LOWPRI', None)
    else:
        sys.exit('mode must be "low priority" or "full speed"')
    os.makedirs(f'{OUT}/units', exist_ok=True)

    if a.what == 'probe':
        out = f'{OUT}/units/u000.fsp'
        if os.path.exists(out):
            sys.exit('u000 exists')
        run_one('probe_u000', fs_cmd(0, M0, out + '.tmp'), out, a.mode, f'{OUT}/probe_u000.log')
    elif a.what == 'n5':
        out = f'{OUT}/n5_u000_repeat.fsp'
        run_one('n5', fs_cmd(0, M0, out + '.tmp', 20), out, a.mode, f'{OUT}/n5.log')
    elif a.what == 'n5b':
        if not a.m:
            sys.exit('--m required')
        out = f'{OUT}/n5b_u000_m{a.m}.fsp'
        run_one('n5b', fs_cmd(0, a.m, out + '.tmp', 20), out, a.mode, f'{OUT}/n5b.log')
    else:
        if not a.m:
            sys.exit('--m required')
        todo = [u for u in range(1, UNITS) if not os.path.exists(f'{OUT}/units/u{u:03d}.fsp')]
        log(f'RUN_START mode={a.mode} M={a.m} todo={len(todo)}')
        live = {}
        fail = False
        while (todo or live) and not fail:
            for u, (p, t0) in list(live.items()):
                rc = p.poll()
                if rc is None:
                    continue
                del live[u]
                fin = f'{OUT}/units/u{u:03d}.fsp'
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
                fin = f'{OUT}/units/u{u:03d}.fsp'
                lf = open(f'{OUT}/units/u{u:03d}.log', 'w')
                p = subprocess.Popen(fs_cmd(u, a.m, fin + '.tmp'), stdout=lf,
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
        left = sum(not os.path.exists(f'{OUT}/units/u{u:03d}.fsp') for u in range(UNITS))
        log(f'RUN_END missing={left}')
        if left == 0 and not fail:
            log('FS_DONE')
        sys.exit(1 if fail else 0)


if __name__ == '__main__':
    main()
