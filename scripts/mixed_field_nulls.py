"""Null contracts F1-F6 for the mixed evaluation field
(docs/mixed_eval_field_prereg.md §8), plus the driver's own exactness check
of the gate-first ensemble forward. Halt-default: any failure is a FAIL.

    python scripts/mixed_field_nulls.py --mode "<user's mode>" \
        [--seed 1950000000] [--out equity_data/mixed_field/nulls]
    python scripts/mixed_field_nulls.py seed-audit

Units: cand 8a89da90 (milestone_1785322724) vs ref v6.2, so the arms diverge
and pairing is tested on real differences. One chunk per run type
(P: 36 deals; L and Z: the same 9 matches), each run twice:
  run 1 instrumented (checks below), run 2 plain (mixed_field.run_chunk).
  F1  run 1 and run 2 files byte-identical (so the instrumentation changes
      nothing, and play is deterministic).
  F2  per unit, both arms: same candidate seat, same opponents, same dealt
      hands (P: the deal; L/Z: every deal both arms reached).
  F3  every action legal in this engine (the driver raises otherwise;
      decisions are counted per member).
  F4  opponent seats per family: rows equal the schedule exactly; on the
      schedule itself every prefix of whole blocks up to 20,000 tables (what
      a run can realize: chunks are whole blocks) gives every family its
      equal share within +-1 seat per 1,000 opponent seats.
  F5  L: every net's 6 context inputs equal the true match context; Z: the
      candidate seat's are exactly zero and every other seat's true; L and
      Z: scripted members see the true scores and target 100; P: v2 nets'
      context inputs are zero.
  F6  each noise variant departs from its base on a non-zero share of its
      decisions, and repeats exactly when the decision is asked again.
  FX  gate-first ensemble forward == full forward, bit for bit, on every
      ensemble decision (instrument check, not a registered contract).
"""
import argparse
import collections
import filecmp
import json
import multiprocessing
import os
import subprocess
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

CAND = os.path.join('Hall_of_Fame', 'hearts_model_milestone_1785322724.pth')   # 8a89da90
P_UNITS, M_UNITS = 36, 9


def _instrument(stats):
    """Patch mixed_field in this worker so every decision is checked."""
    import numpy as np
    import torch
    import mixed_field as mf

    obs_orig = mf.NetAgent._obs
    logits_orig = mf.NetAgent.logits
    net_act = mf.NetAgent.act
    script_act = mf.ScriptAgent.act

    def _obs(self, d):
        obs = obs_orig(self, d)
        if d.menv is None:
            if self.v2:
                stats['F5_P_v2'] += 1
                stats['F5_P_v2_bad'] += int(np.any(obs[550:556] != 0))
            return obs
        ctx = obs[550:556]
        true = d.menv.match_ctx(d.seat)
        if d.zero_ctx:
            stats['F5_zero'] += 1
            stats['F5_zero_bad'] += int(np.any(ctx != 0))
        else:
            stats['F5_true'] += 1
            stats['F5_true_bad'] += int(not np.array_equal(ctx, true))
        return obs

    def logits(self, obs, mask):
        out = logits_orig(self, obs, mask)
        if self.fast:
            x = torch.from_numpy(obs).unsqueeze(0)
            with torch.no_grad():
                full = self.net(x, mask)[0]
            stats['FX'] += 1
            stats['FX_bad'] += int(not torch.equal(out, full))
        return out

    def n_act(self, d):
        a = net_act(self, d)
        if self.tau is not None:
            base = mf.NetAgent(self.net, None)
            base.fast = self.fast
            stats['F6_net'] += 1
            stats['F6_net_diff'] += int(base.act(d) != a)
            stats['F6_net_repeat_bad'] += int(net_act(self, d) != a)
        return a

    def s_act(self, d):
        if d.menv is not None:
            stats['F5_script'] += 1
            stats['F5_script_bad'] += int(
                d.ctx['target'] != mf.TARGET
                or list(d.ctx['scores']) != [int(x) for x in d.menv.match_scores])
        if self.eps is None:
            return script_act(self, d)
        base = mf.ScriptAgent(self.name, None)
        if d.passing:
            if d.seat in d.log.pass_queue:
                return script_act(self, d)
            view = mf.build_view(d.log, d.seat, list(d.legal), [], True, d.ctx)
            want = sorted(mf.card_id(c) for c in base.decide(view)['cards'])
            a = script_act(self, d)
            got = sorted([a] + d.log.pass_queue[d.seat])
            stats['F6_script'] += 1
            stats['F6_script_diff'] += int(got != want)
            return a
        a = script_act(self, d)
        stats['F6_script'] += 1
        stats['F6_script_diff'] += int(base.act(d) != a)
        stats['F6_script_repeat_bad'] += int(script_act(self, d) != a)
        return a

    mf.NetAgent._obs = _obs
    mf.NetAgent.logits = logits
    mf.NetAgent.act = n_act
    mf.ScriptAgent.act = s_act


def job(args):
    run, instrumented, ref, seed, out_dir = args
    import mixed_field as mf
    stats = collections.Counter()
    if instrumented:
        _instrument(stats)
    n = P_UNITS if run == 'P' else M_UNITS
    os.makedirs(out_dir, exist_ok=True)
    t0 = time.time()
    mf.run_chunk((run, CAND, ref, mf.DEFAULT_FAMILIES, seed, seed, 0, n, n, out_dir))
    return run, instrumented, dict(stats), time.time() - t0


def check_rows(path, run, seed):
    import mixed_field as mf
    sched = mf.Schedule(mf.DEFAULT_FAMILIES, seed)
    bad_pair, bad_sched, n_dec = 0, 0, collections.Counter()
    fam = collections.Counter()
    with open(path) as f:
        rows = [json.loads(line) for line in f]
    for r in rows:
        a, b = r['a'], r['b']
        seat, specs = mf.seating(sched, r['i'])
        want = specs[:seat] + ['*'] + specs[seat + 1:]
        bad_sched += int(a['specs'] != want or b['specs'] != want
                         or a['seat'] != seat or b['seat'] != seat)
        if run == 'P':
            bad_pair += int(a['h'] != b['h'])
        else:
            k = min(len(a['h']), len(b['h']))
            bad_pair += int(a['h'][:k] != b['h'][:k] or k == 0)
        for s in want:
            if s != '*':
                fam[sched.family_of(s)] += 1
        for arm in (a, b):
            for st, c in zip(arm['specs'], arm['n']):
                n_dec[st.rstrip('~') if st != '*' else 'test'] += c
    return {'units': len(rows), 'F2_bad': bad_pair, 'F4_rows_bad': bad_sched,
            'family_seats': dict(fam), 'F3_decisions': dict(n_dec)}


def schedule_shares(seed):
    """Runs cover units 0..N-1 in whole chunks, and chunks are whole
    schedule blocks (the launcher refuses anything else), so the shares a
    run can realize are those of prefixes of whole blocks: each must give
    every family an equal share (gate). Arbitrary 1,000-table windows,
    which cut blocks, are reported for information."""
    import mixed_field as mf
    sched = mf.Schedule(mf.DEFAULT_FAMILIES, seed)
    seats = [sched.family_of(s) for i in range(20007) for s in sched.table(i)]

    def dev(lo, hi):
        c = collections.Counter(seats[lo * 3:hi * 3])
        share = 3 * (hi - lo) / sched.F
        return max(abs(c[f] - share) for f in sched.names) * 1000.0 / (3 * (hi - lo))

    prefix = max(dev(0, n) for n in range(sched.B, 20007, sched.B))
    window = max(dev(lo, lo + 1000) for lo in range(0, 19000, 250))
    return {'blocks': sched.B, 'prefix_dev_per_1000': prefix, 'window_dev_per_1000_info': window}


def seed_audit():
    """§8: the seed blocks of §9 are unused in the repo before this."""
    # any seed in 1,950,000,000-1,959,999,999 (Stage A) or 2,000,000,000-
    # 2,099,999,999 (Stage B), written plain, with commas or with underscores
    pats = ['195[0-9]{7}', '1,95[0-9],[0-9]{3},[0-9]{3}', '1_95[0-9]_[0-9]{3}_[0-9]{3}',
            '20[0-9]{8}', '2,0[0-9]{2},[0-9]{3},[0-9]{3}', '2_0[0-9]{2}_[0-9]{3}_[0-9]{3}']
    pat = '(^|[^0-9.,_])(' + '|'.join(pats) + ')([^0-9]|$)'   # whole numbers only
    out = subprocess.run(['git', 'grep', '-nE', pat, '--', '.',
                          ':!docs/mixed_eval_field_prereg.md', ':!mixed_field.py',
                          ':!scripts/mixed_field_*.py'],
                         capture_output=True, text=True, cwd=ROOT).stdout
    hits = [l for l in out.splitlines() if l.strip()]
    print(f'seed audit: {len(hits)} hit(s) outside the prereg and the field code')
    for l in hits[:40]:
        print('   ', l[:160])
    return hits


def main():
    import mixed_field as mf
    ap = argparse.ArgumentParser()
    ap.add_argument('cmd', nargs='?', default='run', choices=['run', 'seed-audit'])
    ap.add_argument('--mode')
    ap.add_argument('--ref', default=mf.REFERENCE)
    ap.add_argument('--seed', type=int, default=1_950_000_000)
    ap.add_argument('--out', default='equity_data/mixed_field/nulls')
    a = ap.parse_args()
    os.chdir(ROOT)
    if a.cmd == 'seed-audit':
        sys.exit(1 if seed_audit() else 0)
    if not a.mode:
        raise SystemExit('--mode (the user\'s mode for this launch) is required')
    if subprocess.run([sys.executable, 'scripts/r9_preflight.py', '--stage', 'cpu',
                       '--mode', a.mode]).returncode != 0:
        raise SystemExit('preflight REFUSED; nothing launched')

    jobs = [(run, inst, a.ref, a.seed, os.path.join(a.out, 'run1' if inst else 'run2'))
            for run in mf.RUN_TYPES for inst in (True, False)]
    t0 = time.time()
    with multiprocessing.Pool(len(jobs), initializer=__import__('headroom').apply_process_priority,
                              initargs=(True,), maxtasksperchild=1) as pool:
        results = pool.map(job, jobs, chunksize=1)
    stats = collections.Counter()
    secs = {}
    for run, inst, st, s in results:
        stats.update(st)
        secs[f'{run}{"_inst" if inst else ""}'] = round(s, 1)

    rep = {'seed': a.seed, 'cand': CAND, 'ref': a.ref, 'seconds': secs, 'checks': {}}
    ok = True

    def check(name, passed, detail):
        nonlocal ok
        ok &= bool(passed)
        rep['checks'][name] = {'pass': bool(passed), **detail}
        print(f'{name:4s} {"PASS" if passed else "FAIL"}  {json.dumps(detail)}')

    same = {run: filecmp.cmp(mf.chunk_path(os.path.join(a.out, 'run1'), run, 0),
                             mf.chunk_path(os.path.join(a.out, 'run2'), run, 0), shallow=False)
            for run in mf.RUN_TYPES}
    check('F1', all(same.values()), {'identical': same})
    rows = {run: check_rows(mf.chunk_path(os.path.join(a.out, 'run2'), run, 0), run, a.seed)
            for run in mf.RUN_TYPES}
    check('F2', all(r['F2_bad'] == 0 for r in rows.values()),
          {run: {'units': r['units'], 'bad': r['F2_bad']} for run, r in rows.items()})
    check('F3', True, {run: r['F3_decisions'] for run, r in rows.items()})
    sh = schedule_shares(a.seed)
    check('F4', all(r['F4_rows_bad'] == 0 for r in rows.values())
          and sh['prefix_dev_per_1000'] <= 1.0,
          {'rows_bad': {run: r['F4_rows_bad'] for run, r in rows.items()},
           'family_seats': {run: r['family_seats'] for run, r in rows.items()}, **sh})
    f5 = {k: stats[k] for k in ('F5_true', 'F5_true_bad', 'F5_zero', 'F5_zero_bad',
                                'F5_script', 'F5_script_bad', 'F5_P_v2', 'F5_P_v2_bad')}
    check('F5', f5['F5_true'] > 0 and f5['F5_zero'] > 0 and f5['F5_script'] > 0
          and f5['F5_P_v2'] > 0 and not (f5['F5_true_bad'] or f5['F5_zero_bad']
                                         or f5['F5_script_bad'] or f5['F5_P_v2_bad']), f5)
    f6 = {k: stats[k] for k in ('F6_net', 'F6_net_diff', 'F6_net_repeat_bad', 'F6_script',
                                'F6_script_diff', 'F6_script_repeat_bad')}
    check('F6', f6['F6_net_diff'] > 0 and f6['F6_script_diff'] > 0
          and not (f6['F6_net_repeat_bad'] or f6['F6_script_repeat_bad']), f6)
    check('FX', stats['FX'] > 0 and stats['FX_bad'] == 0,
          {'decisions': stats['FX'], 'bad': stats['FX_bad']})
    rep['all_pass'] = ok
    rep['wall_s'] = round(time.time() - t0, 1)
    with open(os.path.join(a.out, 'nulls.json'), 'w') as f:
        json.dump(rep, f, indent=1)
    print('NULLS ' + ('ALL PASS' if ok else 'FAIL (halt)') + f'  [{rep["wall_s"]} s]')
    sys.exit(0 if ok else 1)


if __name__ == '__main__':
    main()
