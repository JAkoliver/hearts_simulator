"""Moon replay tool: EXPLORATORY diagnostics of v6.2's moon defense on
TRAINING-ELIGIBLE opponents (follow-up to the mixed-field D2 finding,
docs/mixed_eval_field_stage_a_results.md). No held-out field member is
used here (prereg §7: held-out members are never used for tuning).

Field: the three shooter clones (shooter_agg_v1b, shooter_sel_v1,
shooter_sel_v2) as one family, 8a89da90, and v6.1; each with a base and a
noise variant (tau 1.0), seated by mixed_field.Schedule (blocks of 9:
3 homogeneous and 6 mixed tables). Arms on common random numbers: 'a' =
8a89da90 and 'b' = v6.2 take the same seat of the same deal. Deal idx is
HeartsEnv(seed = block + idx) after (idx mod 4) + 1 resets, so the pass
direction rotates and every deal replays exactly from its index. Noise is
keyed by (block + idx, 0, seat, step), as in mixed_field.

  play    the paired base run, single deals, zero match context (as the
          field's P run). Per deal and arm: every action (all seats,
          passes included), the scores, and at each test-seat play
          decision v6.2's router state on that state: tier (0 champion
          8a89da90, 1 router net arm a, 2 specialist), the router's max
          opponent moon probability, and the champion's card.
  cf      counterfactual rollouts from the stored traces:
          A  preventability: in every deal where an opponent shot the moon
             against an arm, each of the test seat's play decisions is
             replayed with every other legal card, everything after played
             by the same policies and noise; does the moon still happen?
          B  intervention value: at each v6.2 decision where a specialist
             tier fired and its card differs from the champion's, the
             champion's card is played instead and the deal played out by
             the same policies; value = counterfactual points - actual
             points at the test seat (positive = the intervention saved
             points).
          A sample of deals is first replayed unforced and checked
          identical to the stored trace.
  report  aggregates both.

Usage:
  python scripts/moon_replay.py play   --mode "<user's mode>" --units N [--procs 16] [--out DIR]
  python scripts/moon_replay.py cf     --mode "<user's mode>" [--procs 16] [--out DIR]
  python scripts/moon_replay.py report [--out DIR]
"""
import argparse
import glob
import json
import multiprocessing
import os
import subprocess
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

BLOCK = 1_730_000_000
CHUNK = 9
OUT = os.path.join(ROOT, 'equity_data', 'moon_replay')
NETS = {'8a89da90': 'Hall_of_Fame/hearts_model_milestone_1785322724.pth',
        'v6.1': 'Hall_of_Fame/hearts_model_milestone_1789949580.pth',
        'v6.2': 'Hall_of_Fame/hearts_model_milestone_1797095013.pth'}
SHOOTERS = {'shooter_agg_v1b': 'shooter_agg_v1b.pth',
            'shooter_sel_v1': 'shooter_sel_v1.pth',
            'shooter_sel_v2': 'shooter_sel_v2.pth'}
FAMILIES = {'shooters': sorted(SHOOTERS), 'champ': ['8a89da90'], 'v61': ['v6.1']}
ARMS = {'a': '8a89da90', 'b': 'v6.2'}
TAU = 1.0
VERIFY_EVERY = 10

_AG = {}
_V62 = None


def agent(spec):
    if spec not in _AG:
        import torch
        import mixed_field as mf
        torch.set_num_threads(1)
        noisy = spec.endswith('~')
        name = spec[:-1] if noisy else spec
        if name in SHOOTERS:
            from verify_shooter import load_clone
            net = load_clone(os.path.join(ROOT, SHOOTERS[name]))[0]
        else:
            net = mf._load_net(NETS.get(name, name))   # a member name or a checkpoint path
        _AG[spec] = mf.NetAgent(net, TAU if noisy else None)
    return _AG[spec]


def v62():
    global _V62
    if _V62 is None:
        a = agent('v6.2')
        kind, _, arg = a.net.gate.partition(':')
        assert kind == 'moonhead2', a.net.gate
        t_lo, t_hi = (float(v) for v in arg.split(':')[:2])
        _V62 = (a, t_lo, t_hi)
    return _V62


def router_state(d):
    """v6.2's routing on this decision's state: (tier, pmax or None,
    champion card, the card v6.2's base policy plays)."""
    import torch
    a, t_lo, t_hi = v62()
    x = torch.from_numpy(a._obs(d)).unsqueeze(0)
    mask = torch.zeros((1, 52), dtype=torch.bool)
    mask[0, d.legal] = True
    net = a.net
    with torch.no_grad():
        champ = int(net.champion(x[:, :556], mask)[0].argmax(1))
        if not bool((x[0, 873:876] > 0.5).any()):
            return 0, None, champ, champ
        lr, _, _, ml, _ = net.router.forward_aux(x, mask)
        pmax = float(torch.sigmoid(ml[:, 1:]).max(dim=1).values[0])
        if pmax > t_hi:
            sdim = 882 if getattr(net.specialist, 'obs_dim', 556) == 882 else 556
            return 2, pmax, champ, int(net.specialist(x[:, :sdim], mask)[0].argmax(1))
        if pmax > t_lo:
            return 1, pmax, champ, int(lr.argmax(1))
        return 0, pmax, champ, champ


def new_env(idx, block):
    import hearts_env
    env = hearts_env.HeartsEnv(seed=block + idx)
    for _ in range(idx % 4 + 1):
        env.reset()
    return env


def hands_of(env):
    import numpy as np
    p = env.get_current_player()
    own = np.asarray(env.observe(), dtype=np.float32)[:52] > 0.5
    opp = np.asarray(env.observe_opponent_hands(), dtype=np.float32) > 0.5
    hands = [None] * 4
    hands[p] = [int(c) for c in np.flatnonzero(own)]
    for k in range(3):
        hands[(p + 1 + k) % 4] = [int(c) for c in np.flatnonzero(opp[k * 52:(k + 1) * 52])]
    return hands


def play(idx, block, specs, seat, force=(), instrument=False):
    """Play deal idx with these seat specs. The first len(force) actions are
    forced; every later one comes from the seat's policy. Returns
    (actions, scores, test-seat records, hands, pass direction)."""
    import numpy as np
    import mixed_field as mf
    env = new_env(idx, block)
    pdir = env.get_pass_direction()
    hands = hands_of(env)
    agents = [agent(s) for s in specs]
    actions, recs, step, plays = [], [], 0, 0
    check = specs[seat] == 'v6.2'
    while True:
        cp = env.get_current_player()
        passing = env.is_passing()
        legal = [int(a) for a in env.get_legal_actions() if a != -1]
        d = mf.Decision()
        d.env, d.menv, d.seat, d.passing, d.legal = env, None, cp, passing, legal
        d.key = (block + idx, 0, cp, step)
        d.zero_ctx, d.log, d.ctx = False, None, None
        forced = step < len(force)
        a = force[step] if forced else agents[cp].act(d)
        if a not in legal:
            raise RuntimeError(f'deal {idx} step {step}: illegal {a} (legal {legal})')
        if instrument and cp == seat and not passing and not forced:
            tier, pmax, champ, exp = router_state(d)
            if check and a != exp:
                raise RuntimeError(f'deal {idx} step {step}: v6.2 played {a}, router replica says {exp}')
            recs.append({'s': step, 'trick': plays // 4, 'pos': plays % 4, 'legal': legal,
                         'tier': tier, 'pmax': None if pmax is None else round(pmax, 4),
                         'champ': champ, 'a': a})
        actions.append(a)
        step += 1
        if not passing:
            plays += 1
        if env.step(a).done:
            scores = [int(x) for x in np.asarray(env.get_round_scores())]
            return actions, scores, recs, hands, int(pdir)


def moon_seat(scores):
    s = sorted(scores)
    return scores.index(0) if (s[0] == 0 and s[1:] == [26, 26, 26]) else -1


def schedule(block=BLOCK):
    import mixed_field as mf
    return mf.Schedule(FAMILIES, block)


def play_job(job):
    chunk, block, out = job[:3]
    arms = dict(ARMS, a=job[3]) if len(job) > 3 and job[3] else ARMS
    import headroom
    headroom.apply_process_priority(True)
    import mixed_field as mf
    sched = schedule(block)
    rows = []
    for i in range(CHUNK):
        idx = chunk * CHUNK + i
        seat, specs = mf.seating(sched, idx)
        row = {'i': idx, 'seat': seat}
        for arm, test in arms.items():
            sp = list(specs)
            sp[seat] = test
            acts, scores, recs, hands, pdir = play(idx, block, sp, seat, instrument=True)
            row['specs'] = sp[:seat] + ['*'] + sp[seat + 1:]
            row['hands'], row['pass_dir'] = hands, pdir
            row[arm] = {'act': acts, 'pts': scores, 'moon': moon_seat(scores), 'dec': recs}
        rows.append(row)
    path = os.path.join(out, 'play', f'{chunk:05d}.jsonl')
    with open(path + '.tmp', 'w', newline='\n') as f:
        for r in rows:
            f.write(json.dumps(r, separators=(',', ':')) + '\n')
    os.replace(path + '.tmp', path)
    return chunk


def specs_of(row, arm):
    sp = list(row['specs'])
    sp[row['seat']] = ARMS[arm]
    return sp


def cf_job(job):
    path, block, out = job
    import headroom
    headroom.apply_process_priority(True)
    res = []
    with open(path, encoding='utf-8') as f:
        rows = [json.loads(line) for line in f]
    for row in rows:
        idx, seat = row['i'], row['seat']
        for arm in ARMS:
            r = row[arm]
            sp = specs_of(row, arm)
            if idx % VERIFY_EVERY == 0:
                acts, scores, _, _, _ = play(idx, block, sp, seat)
                if acts != r['act'] or scores != r['pts']:
                    raise RuntimeError(f'deal {idx} arm {arm}: replay differs from the stored trace')
            out_r = {'i': idx, 'arm': arm}
            # A: preventability of an opponent moon
            if r['moon'] >= 0 and r['moon'] != seat:
                dec = []
                for rec in r['dec']:
                    if len(rec['legal']) < 2:
                        continue
                    alts = {}
                    for c in rec['legal']:
                        if c == rec['a']:
                            continue
                        _, sc, _, _, _ = play(idx, block, sp, seat, force=r['act'][:rec['s']] + [c])
                        alts[str(c)] = [moon_seat(sc), sc[seat]]
                    dec.append({'s': rec['s'], 'trick': rec['trick'], 'tier': rec['tier'],
                                'pmax': rec['pmax'], 'a': rec['a'], 'champ': rec['champ'],
                                'alts': alts})
                out_r['A'] = dec
            # B: value of each v6.2 intervention
            if arm == 'b':
                iv = []
                for rec in r['dec']:
                    if rec['tier'] > 0 and rec['a'] != rec['champ']:
                        _, sc, _, _, _ = play(idx, block, sp, seat,
                                              force=r['act'][:rec['s']] + [rec['champ']])
                        iv.append({'s': rec['s'], 'seat': seat, 'trick': rec['trick'], 'pos': rec['pos'],
                                   'tier': rec['tier'], 'pmax': rec['pmax'],
                                   'cf_moon': moon_seat(sc), 'cf_pts': sc[seat],
                                   'act_moon': r['moon'], 'act_pts': r['pts'][seat]})
                out_r['B'] = iv
            if 'A' in out_r or out_r.get('B'):
                res.append(out_r)
    dst = os.path.join(out, 'cf', os.path.basename(path))
    with open(dst + '.tmp', 'w', newline='\n') as f:
        for r in res:
            f.write(json.dumps(r, separators=(',', ':')) + '\n')
    os.replace(dst + '.tmp', dst)
    return path


def preflight(mode):
    if subprocess.run([sys.executable, os.path.join(ROOT, 'scripts', 'r9_preflight.py'),
                       '--stage', 'cpu', '--mode', mode]).returncode != 0:
        raise SystemExit('preflight REFUSED; nothing launched')


def run_pool(fn, jobs, procs, label, out):
    t0 = time.time()
    done = 0
    with multiprocessing.Pool(procs, maxtasksperchild=50) as pool:
        for _ in pool.imap_unordered(fn, jobs, chunksize=1):
            done += 1
            if done % 50 == 0 or done == len(jobs):
                msg = f'{time.strftime("%H:%M:%S")} {label}: {done}/{len(jobs)} ({time.time() - t0:.0f} s)'
                print(msg, flush=True)
                with open(os.path.join(out, 'run.log'), 'a') as f:
                    f.write(msg + '\n')
    return time.time() - t0


def cmd_play(a):
    os.makedirs(os.path.join(a.out, 'play'), exist_ok=True)
    if a.units % CHUNK:
        raise SystemExit(f'--units must be a multiple of {CHUNK} (whole schedule blocks)')
    preflight(a.mode)
    todo = [c for c in range(a.units // CHUNK)
            if not os.path.exists(os.path.join(a.out, 'play', f'{c:05d}.jsonl'))]
    block = BLOCK if a.block is None else a.block
    if a.arm_a and not os.path.isfile(a.arm_a):
        raise SystemExit(f'--arm-a: no such checkpoint {a.arm_a}')
    with open(os.path.join(a.out, 'run.log'), 'a') as f:
        f.write(f'PLAY START block {block}, arm a {a.arm_a or ARMS["a"]}, arm b {ARMS["b"]}\n')
    secs = run_pool(play_job, [(c, block, a.out, a.arm_a) for c in todo], a.procs, 'play', a.out)
    with open(os.path.join(a.out, 'run.log'), 'a') as f:
        f.write(f'PLAY DONE {len(todo)} chunks ({len(todo) * CHUNK} deals) in {secs:.0f} s '
                f'on {a.procs} procs, mode "{a.mode}"\n')


def cmd_cf(a):
    os.makedirs(os.path.join(a.out, 'cf'), exist_ok=True)
    preflight(a.mode)
    paths = sorted(glob.glob(os.path.join(a.out, 'play', '*.jsonl')))
    todo = [p for p in paths if not os.path.exists(os.path.join(a.out, 'cf', os.path.basename(p)))]
    secs = run_pool(cf_job, [(p, BLOCK, a.out) for p in todo], a.procs, 'cf', a.out)
    with open(os.path.join(a.out, 'run.log'), 'a') as f:
        f.write(f'CF DONE {len(todo)} chunks in {secs:.0f} s on {a.procs} procs, mode "{a.mode}"\n')


# ---------------------------------------------------------------------------
# report
# ---------------------------------------------------------------------------
def _stats(xs):
    import math
    n = len(xs)
    if n < 2:
        return {'n': n, 'mean': (round(xs[0], 4) if xs else None)}
    m = sum(xs) / n
    sd = math.sqrt(sum((x - m) ** 2 for x in xs) / (n - 1))
    se = sd / math.sqrt(n)
    return {'n': n, 'mean': round(m, 4), 'se': round(se, 4),
            'z': round(m / se, 2) if se > 0 else None}


def _kind(row, sched):
    fams = {sched.family_of(s) for s in row['specs'] if s != '*'}
    return ('homog:' + fams.pop()) if len(fams) == 1 else 'mixed'


def cmd_report(a):
    sched = schedule()
    rows = []
    for p in sorted(glob.glob(os.path.join(a.out, 'play', '*.jsonl'))):
        with open(p, encoding='utf-8') as f:
            rows += [json.loads(line) for line in f]
    cf = {}
    for p in sorted(glob.glob(os.path.join(a.out, 'cf', '*.jsonl'))):
        with open(p, encoding='utf-8') as f:
            for line in f:
                r = json.loads(line)
                cf[(r['i'], r['arm'])] = r
    rep = {'EXPLORATORY': 'training-eligible opponents only; descriptive z, no multiplicity correction',
           'deals': len(rows), 'block': BLOCK, 'arms': ARMS}

    def opp(r, seat):
        return r['moon'] >= 0 and r['moon'] != seat
    S = lambda r, arm: r[arm]['pts'][r['seat']]          # noqa: E731
    base = {'points_gap_a_minus_b': _stats([S(r, 'a') - S(r, 'b') for r in rows])}
    for arm, name in ARMS.items():
        base[f'{name}_opp_moon_rate'] = round(sum(opp(r[arm], r['seat']) for r in rows) / len(rows), 4)
    both = [r for r in rows if opp(r['a'], r['seat']) and opp(r['b'], r['seat'])]
    only_a = [r for r in rows if opp(r['a'], r['seat']) and not opp(r['b'], r['seat'])]
    only_b = [r for r in rows if opp(r['b'], r['seat']) and not opp(r['a'], r['seat'])]
    nomoon = [r for r in rows if r['a']['moon'] < 0 and r['b']['moon'] < 0]
    base['opp_moon_2x2'] = {'both': len(both), 'only_vs_8a89da90': len(only_a),
                            'only_vs_v6.2': len(only_b)}
    base['points_gap_no_moon_either_arm'] = _stats([S(r, 'a') - S(r, 'b') for r in nomoon])
    some = [r for r in rows if not (r['a']['moon'] < 0 and r['b']['moon'] < 0)]
    base['points_gap_moon_in_either_arm'] = _stats([S(r, 'a') - S(r, 'b') for r in some])
    kinds = {}
    for r in rows:
        kinds.setdefault(_kind(r, sched), []).append(r)
    base['by_table'] = {k: {'deals': len(v),
                            'points_gap': _stats([S(r, 'a') - S(r, 'b') for r in v]),
                            '8a89da90_opp_moon_rate': round(sum(opp(r['a'], r['seat']) for r in v) / len(v), 4),
                            'v6.2_opp_moon_rate': round(sum(opp(r['b'], r['seat']) for r in v) / len(v), 4)}
                        for k, v in sorted(kinds.items())}
    shooters = {}
    for r in rows:
        for arm in ARMS:
            m = r[arm]['moon']
            if m >= 0 and m != r['seat']:
                sh = r['specs'][m].rstrip('~')
                shooters.setdefault(sh, {'8a89da90': 0, 'v6.2': 0})[ARMS[arm]] += 1
    base['opp_moons_by_shooter'] = shooters
    rep['base'] = base

    # routing on v6.2's arm
    decs = [d for r in rows for d in r['b']['dec']]
    tiers = [d['tier'] for d in decs]
    iv = [d for d in decs if d['tier'] > 0 and d['a'] != d['champ']]
    rep['routing_v6.2'] = {
        'play_decisions': len(decs),
        'alive_rate': round(sum(d['pmax'] is not None for d in decs) / len(decs), 4),
        'tier1_rate': round(tiers.count(1) / len(decs), 4),
        'tier2_rate': round(tiers.count(2) / len(decs), 4),
        'interventions': len(iv),
        'deals_with_intervention': sum(any(d['tier'] > 0 and d['a'] != d['champ'] for d in r['b']['dec'])
                                       for r in rows),
        'deals_identical_arms': sum(r['a']['act'] == r['b']['act'] for r in rows)}

    # B: intervention value (cf points - actual points; + = intervention saved points)
    B = [x for (i, arm), r in cf.items() if arm == 'b' for x in r.get('B', [])]
    if B:
        def val(x):
            return x['cf_pts'] - x['act_pts']

        def cls(x):
            def kind(m):
                return 'none' if m < 0 else ('own' if m == x['seat'] else 'opp')
            cm, am = kind(x['cf_moon']), kind(x['act_moon'])
            if cm == am:
                return {'none': 'no moon either way', 'opp': 'opponent moon either way',
                        'own': 'own moon either way'}[cm]
            return f'champion card: {cm} / intervention: {am}'
        rep['B_intervention_value'] = {'all': _stats([val(x) for x in B])}
        groups = {}
        for x in B:
            groups.setdefault(cls(x), []).append(val(x))
        rep['B_intervention_value']['by_outcome'] = {k: _stats(v) for k, v in sorted(groups.items())}
        bins = [(0.10, 0.17), (0.17, 0.26), (0.26, 0.40), (0.40, 0.60), (0.60, 1.01)]
        rep['B_intervention_value']['by_pmax'] = {
            f'{lo:.2f}-{hi:.2f}': _stats([val(x) for x in B if lo < x['pmax'] <= hi]) for lo, hi in bins}
        rep['B_intervention_value']['by_pmax_no_moon_either_way'] = {
            f'{lo:.2f}-{hi:.2f}': _stats([val(x) for x in B if lo < x['pmax'] <= hi
                                          and cls(x) == 'no moon either way']) for lo, hi in bins}
        rep['B_intervention_value']['by_tier'] = {t: _stats([val(x) for x in B if x['tier'] == t])
                                                  for t in (1, 2)}
        rep['B_intervention_value']['by_trick'] = {
            f'{lo}-{hi}': _stats([val(x) for x in B if lo <= x['trick'] <= hi])
            for lo, hi in ((0, 2), (3, 5), (6, 8), (9, 12))}

    # A: preventability of conceded moons, per arm
    A = {}
    for arm, name in ARMS.items():
        counts = {}
        last = []
        for (i, ar), r in cf.items():
            if ar != arm or 'A' not in r:
                continue
            stops = [d for d in r['A'] if any(v[0] < 0 for v in d['alts'].values())]
            if not stops:
                c = 'unpreventable by the test seat'
            else:
                last.append(stops[-1]['trick'])
                if any(d['tier'] > 0 for d in stops):
                    c = 'detected, wrong card'
                elif any(d['tier'] > 0 for d in r['A']):
                    c = 'detected only after the last stopping card'
                else:
                    c = 'never detected'
            counts[c] = counts.get(c, 0) + 1
        A[name] = {'conceded_moons': sum(counts.values()), 'classes': counts,
                   'last_stopping_trick': {t: last.count(t) for t in sorted(set(last))}}
    rep['A_preventability'] = A
    text = json.dumps(rep, indent=1)
    print(text)
    with open(os.path.join(a.out, 'report.json'), 'w', encoding='utf-8') as f:
        f.write(text)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('cmd', choices=('play', 'cf', 'report'))
    ap.add_argument('--mode')
    ap.add_argument('--units', type=int)
    ap.add_argument('--procs', type=int, default=16)
    ap.add_argument('--out', default=OUT)
    ap.add_argument('--arm-a', help='play: candidate checkpoint for arm a (default 8a89da90)')
    ap.add_argument('--block', type=int, help='play: seed block (default the replay block)')
    a = ap.parse_args()
    if a.cmd in ('play', 'cf') and not a.mode:
        raise SystemExit("--mode (the user's mode for this launch) is required")
    {'play': cmd_play, 'cf': cmd_cf, 'report': cmd_report}[a.cmd](a)


if __name__ == '__main__':
    main()
