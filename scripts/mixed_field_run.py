"""Launcher for the mixed evaluation field (docs/mixed_eval_field_prereg.md).

    python scripts/mixed_field_run.py --mode "<user's mode>" --run P \
        --cand <ckpt|member> [--ref Hall_of_Fame/...1797095013.pth] \
        --seed <block> --units N --chunk C [--procs 12] --out <dir>

Runs units 0..N-1 of one run type (P deals; L or Z matches) in chunks of C
units on a CPU process pool, each chunk to <out>/<run>_<chunk>.jsonl under a
tmp name, renamed when complete. Re-running the same command resumes:
finished chunks are skipped. The first launch writes <out>/manifest.json
(arguments + md5s of the nets and of the driver and ports); a later launch
whose manifest differs is refused, so a resume can never mix configurations.

The r9 preflight runs before every launch with the user's mode; an
`r9_STOP` file stops the run after the chunks in flight (resumable).
Mode "headroom F" shrinks the pool to round(procs * (1 - F)); the pool
always runs below normal priority. The pool size never changes any row:
rows depend only on (run, cand, ref, families, schedule seed, block seed,
chunk, chunk size).
"""
import argparse
import glob
import hashlib
import json
import multiprocessing
import os
import subprocess
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)


def md5(path):
    h = hashlib.md5()
    with open(path, 'rb') as f:
        for block in iter(lambda: f.read(1 << 20), b''):
            h.update(block)
    return h.hexdigest()[:8]


def code_md5s():
    files = (['mixed_field.py'] + sorted(glob.glob('third_party/hearts_bench_ports/*.py'))
             + sorted(glob.glob('third_party/hearts_bench_ports/cpp/*.cpp'))
             + sorted(glob.glob('third_party/hearts_bench_ports/_bruno_rollout*.pyd')))
    out = {f.replace('\\', '/'): md5(f) for f in files}
    # search-bot's rollouts in C++ (checked equal to the Python loop) or Python
    from third_party.hearts_bench_ports import fast_rollout
    out['search_rollout'] = 'cpp' if fast_rollout.ENABLED else 'python'
    return out


def net_md5(spec):
    import mixed_field as mf
    name = spec.rstrip('~')
    files = {'v3m7': mf.NEUTRAL_OPPONENT, 'v4m10': mf.V4_ANCHOR, 'v5m_early': mf.EARLY_V5M}
    if name in mf.MEMBERS and mf.MEMBERS[name][2] == 'script':
        return 'script'        # the ports' md5s are in manifest['code']
    return md5(files.get(name, spec))


def log(out, msg):
    line = f'{time.strftime("%Y-%m-%d %H:%M:%S")} {msg}'
    print(line, flush=True)
    with open(os.path.join(out, 'run.log'), 'a') as f:
        f.write(line + '\n')


def pool_size(procs, mode):
    m = mode.strip().lower()
    if m.startswith('headroom'):
        frac = float(m.split()[1])
        return max(1, int(round(procs * (1.0 - frac))))
    return procs


def main():
    import headroom
    import mixed_field as mf

    ap = argparse.ArgumentParser()
    ap.add_argument('--mode', required=True, help="the user's mode for this launch")
    ap.add_argument('--run', required=True, choices=mf.RUN_TYPES)
    ap.add_argument('--cand', required=True)
    ap.add_argument('--ref', default=mf.REFERENCE)
    ap.add_argument('--seed', type=int, required=True, help='seed block (prereg section 9)')
    ap.add_argument('--sched-seed', type=int, default=None,
                    help='schedule seed (default: the seed block)')
    ap.add_argument('--families', default=None,
                    help='JSON {family: [members]} (default: prereg section 3 grouping)')
    ap.add_argument('--units', type=int, required=True)
    ap.add_argument('--chunk', type=int, required=True)
    ap.add_argument('--procs', type=int, default=12)
    ap.add_argument('--out', required=True)
    a = ap.parse_args()

    os.chdir(ROOT)
    os.makedirs(a.out, exist_ok=True)
    families = json.loads(a.families) if a.families else mf.DEFAULT_FAMILIES
    sched_seed = a.seed if a.sched_seed is None else a.sched_seed
    if a.units % a.chunk:
        raise SystemExit('--units must be a multiple of --chunk')
    B = mf.Schedule(families, sched_seed).B
    if a.chunk % B:
        raise SystemExit(f'--chunk must be whole schedule blocks ({B} tables) so every '
                         f'chunk gives each family its equal share (§5, null F4)')

    manifest = {
        'run': a.run, 'cand': a.cand, 'ref': a.ref,
        'cand_md5': net_md5(a.cand), 'ref_md5': net_md5(a.ref),
        'seed': a.seed, 'sched_seed': sched_seed, 'families': families,
        'units': a.units, 'chunk': a.chunk, 'code': code_md5s(),
        'tau': mf.TAU, 'epsilon': mf.EPSILON,
        'full_forward': mf.FULL_FORWARD,
    }
    mpath = os.path.join(a.out, f'manifest_{a.run}.json')
    if os.path.exists(mpath):
        with open(mpath) as f:
            old = json.load(f)
        if old != manifest:
            diff = sorted(k for k in manifest if old.get(k) != manifest[k])
            raise SystemExit(f'REFUSE: {mpath} differs from this launch in {diff}')
    else:
        with open(mpath, 'w') as f:
            json.dump(manifest, f, indent=1)

    pre = subprocess.run([sys.executable, 'scripts/r9_preflight.py', '--stage', 'cpu',
                          '--mode', a.mode])
    if pre.returncode != 0:
        log(a.out, f'{a.run}: preflight REFUSED; nothing launched')
        sys.exit(1)

    n_chunks = a.units // a.chunk
    todo = [c for c in range(n_chunks)
            if not os.path.exists(mf.chunk_path(a.out, a.run, c))]
    procs = min(pool_size(a.procs, a.mode), max(1, len(todo)))
    log(a.out, f'{a.run}: cand {a.cand} ({manifest["cand_md5"]}) ref {a.ref} '
               f'({manifest["ref_md5"]}) seed {a.seed} units {a.units} chunk {a.chunk}: '
               f'{n_chunks - len(todo)}/{n_chunks} chunks done, running {len(todo)} '
               f'on {procs} procs, mode "{a.mode}"')
    if not todo:
        return
    jobs = [(a.run, a.cand, a.ref, families, sched_seed, a.seed, c, a.chunk, a.chunk, a.out)
            for c in todo]
    t0 = time.time()
    done = 0
    with multiprocessing.Pool(procs, initializer=headroom.apply_process_priority,
                              initargs=(True,)) as pool:
        for chunk, n, secs in pool.imap_unordered(mf.run_chunk, jobs, chunksize=1):
            done += 1
            log(a.out, f'{a.run}: chunk {chunk} done ({n} units, {secs:.0f} s); '
                       f'{done}/{len(todo)} this launch, {time.time() - t0:.0f} s elapsed')
            if os.path.exists('r9_STOP'):
                log(a.out, f'{a.run}: r9_STOP present; stopping (in-flight chunks are lost, resumable)')
                pool.terminate()
                sys.exit(2)
    log(a.out, f'{a.run}: DONE {n_chunks} chunks in {time.time() - t0:.0f} s')


if __name__ == '__main__':
    main()
