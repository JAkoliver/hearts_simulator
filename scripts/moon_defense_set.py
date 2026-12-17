"""Moon-defense position set (C): a fast screen built from the moon replay.

Positions come from equity_data/moon_replay (seed block 1,730,000,000,
training-eligible opponents only; see docs/moon_replay_results.md):

- STOP set: one position per conceded opponent moon that was stoppable
  after the router fired: the FIRST decision of the test seat where the
  router (v6.2's, replicated) had fired (tier > 0) and some legal card
  would have stopped the moon. Both arms' conceded moons are used; the
  origin arm is recorded.
- FALSE-ALARM set: deals where no opponent shot in EITHER arm; one
  position per (deal, arm) at the test seat's first decision with
  tier > 0; a seeded draw of FA_PER_ARM per arm.

Evaluating a net: from each position, the net takes over the test seat
(the deal's opponents, noise and seeds unchanged) and plays to the end of
the deal. Reported per set: opponent-moon rate, mean test-seat points,
and the paired difference against the origin trajectory. Positions are
seen data (the replay that motivated them); the set screens, it never
gates.

    python scripts/moon_defense_set.py build
    python scripts/moon_defense_set.py eval --net v6.2 --mode "<mode>" [--procs 16]
    python scripts/moon_defense_set.py eval --net <checkpoint> --tag R0 --mode "<mode>"
    python scripts/moon_defense_set.py check            # null contract on stored evals
    python scripts/moon_defense_set.py compare --a R0 --b v6.2

Null contract: evaluating the origin net on its own positions reproduces
the replay's recorded outcome (moon seat and every seat's points) on
every position.
"""
import argparse
import glob
import hashlib
import json
import math
import os
import random
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, 'scripts'))
import moon_replay as mr  # noqa: E402

SRC = os.path.join(ROOT, 'equity_data', 'moon_replay')
OUT = os.path.join(ROOT, 'equity_data', 'moon_defense_set')
FA_PER_ARM = 1000
FA_SEED = 0xC0FFEE
CHUNK = 50


def _md5(path):
    h = hashlib.md5()
    with open(path, 'rb') as f:
        for b in iter(lambda: f.read(1 << 20), b''):
            h.update(b)
    return h.hexdigest()


def _rows(sub):
    out = {}
    for p in sorted(glob.glob(os.path.join(SRC, sub, '*.jsonl'))):
        with open(p, encoding='utf-8') as f:
            for line in f:
                r = json.loads(line)
                out[(r['i'], r.get('arm'))] = r
    return out


def cmd_build(a):
    play = {i: r for (i, _), r in _rows('play').items()}
    cf = _rows('cf')
    stop, fa_pool = [], {'a': [], 'b': []}
    for i, row in sorted(play.items()):
        seat = row['seat']
        for arm in mr.ARMS:
            r = row[arm]
            base = {'i': i, 'origin': arm, 'seat': seat, 'specs': row['specs'],
                    'act': r['act'], 'pts': r['pts'], 'moon': r['moon']}
            c = cf.get((i, arm))
            if r['moon'] >= 0 and r['moon'] != seat and c and 'A' in c:
                for d in c['A']:
                    stops = {int(k): v[1] for k, v in d['alts'].items() if v[0] < 0}
                    if d['tier'] > 0 and stops:
                        stop.append(dict(base, set='stop', s=d['s'], trick=d['trick'],
                                         tier=d['tier'], pmax=d['pmax'], played=d['a'],
                                         stop_cards=stops))
                        break
            other = row['b' if arm == 'a' else 'a']
            no_opp = lambda x: x['moon'] < 0 or x['moon'] == seat
            if no_opp(r) and no_opp(other):
                first = next((d for d in r['dec'] if d['tier'] > 0), None)
                if first:
                    fa_pool[arm].append(dict(base, set='false_alarm', s=first['s'],
                                             trick=first['trick'], tier=first['tier'],
                                             pmax=first['pmax'], played=first['a']))
    rng = random.Random(FA_SEED)
    fa = []
    for arm in mr.ARMS:
        pool = fa_pool[arm]
        fa += sorted(rng.sample(pool, min(FA_PER_ARM, len(pool))), key=lambda x: x['i'])
    os.makedirs(OUT, exist_ok=True)
    pos = stop + fa
    for k, p in enumerate(pos):
        p['k'] = k
    path = os.path.join(OUT, 'set.jsonl')
    with open(path, 'w', newline='\n') as f:
        for p in pos:
            f.write(json.dumps(p, separators=(',', ':')) + '\n')
    man = {'built': time.strftime('%Y-%m-%d %H:%M:%S'), 'source': 'equity_data/moon_replay',
           'block': mr.BLOCK, 'replay_report_md5': _md5(os.path.join(SRC, 'report.json')),
           'moon_replay_md5': _md5(os.path.join(ROOT, 'scripts', 'moon_replay.py')),
           'builder_md5': _md5(os.path.abspath(__file__)),
           'stop': {arm: sum(1 for p in stop if p['origin'] == arm) for arm in mr.ARMS},
           'false_alarm_pool': {arm: len(v) for arm, v in fa_pool.items()},
           'false_alarm': {arm: sum(1 for p in fa if p['origin'] == arm) for arm in mr.ARMS},
           'fa_seed': FA_SEED, 'set_md5': _md5(path)}
    with open(os.path.join(OUT, 'manifest.json'), 'w', newline='\n') as f:
        json.dump(man, f, indent=1)
    print(json.dumps(man, indent=1))


def load_set():
    with open(os.path.join(OUT, 'set.jsonl'), encoding='utf-8') as f:
        return [json.loads(line) for line in f]


def eval_job(job):
    net, chunk = job
    import headroom
    headroom.apply_process_priority(True)
    res = []
    for p in chunk:
        sp = list(p['specs'])
        sp[p['seat']] = net
        acts, scores, _, _, _ = mr.play(p['i'], mr.BLOCK, sp, p['seat'], force=p['act'][:p['s']])
        res.append({'k': p['k'], 'moon': mr.moon_seat(scores), 'pts': scores,
                    'took_over': acts[p['s']]})
    return res


def cmd_eval(a):
    import multiprocessing
    pos = load_set()
    tag = a.tag or a.net
    if a.net not in mr.NETS and not os.path.isfile(a.net):
        raise SystemExit(f'--net: not a replay net name or a checkpoint: {a.net}')
    mr.preflight(a.mode)
    os.makedirs(os.path.join(OUT, 'eval'), exist_ok=True)
    jobs = [(a.net, pos[i:i + CHUNK]) for i in range(0, len(pos), CHUNK)]
    t0 = time.time()
    out = []
    with multiprocessing.Pool(a.procs, maxtasksperchild=20) as pool:
        for r in pool.imap_unordered(eval_job, jobs, chunksize=1):
            out += r
    secs = time.time() - t0
    out.sort(key=lambda x: x['k'])
    path = os.path.join(OUT, 'eval', f'{tag}.jsonl')
    with open(path, 'w', newline='\n') as f:
        for r in out:
            f.write(json.dumps(r, separators=(',', ':')) + '\n')
    with open(os.path.join(OUT, 'run.log'), 'a') as f:
        f.write(f'EVAL {tag} net {a.net}: {len(out)} positions in {secs:.0f} s on {a.procs} procs, '
                f'mode "{a.mode}", set {_md5(os.path.join(OUT, "set.jsonl"))[:8]}\n')
    print(json.dumps(summary(pos, out), indent=1))


def _stats(xs):
    n = len(xs)
    if n == 0:
        return {'n': 0}
    m = sum(xs) / n
    sd = math.sqrt(sum((x - m) ** 2 for x in xs) / (n - 1)) if n > 1 else 0.0
    se = sd / math.sqrt(n) if n > 1 else 0.0
    return {'n': n, 'mean': round(m, 4), 'se': round(se, 4),
            'z': round(m / se, 2) if se > 0 else None}


def summary(pos, res):
    by = {r['k']: r for r in res}
    rep = {}
    for st in ('stop', 'false_alarm'):
        for org in (None,) + tuple(mr.ARMS):
            ps = [p for p in pos if p['set'] == st and (org is None or p['origin'] == org)]
            if not ps:
                continue
            opp = [1.0 if 0 <= by[p['k']]['moon'] != p['seat'] else 0.0 for p in ps]
            pts = [by[p['k']]['pts'][p['seat']] for p in ps]
            d = [by[p['k']]['pts'][p['seat']] - p['pts'][p['seat']] for p in ps]
            rep[f'{st}' + ('' if org is None else f' (origin {mr.ARMS[org]})')] = {
                'positions': len(ps), 'opponent_moon_rate': round(sum(opp) / len(ps), 4),
                'test_points': _stats(pts), 'points_minus_origin': _stats(d)}
    return rep


def load_eval(tag):
    with open(os.path.join(OUT, 'eval', f'{tag}.jsonl'), encoding='utf-8') as f:
        return [json.loads(line) for line in f]


def cmd_check(a):
    pos = load_set()
    ok = True
    for arm, name in mr.ARMS.items():
        path = os.path.join(OUT, 'eval', f'{name}.jsonl')
        if not os.path.exists(path):
            print(f'{name}: no eval yet')
            ok = False
            continue
        by = {r['k']: r for r in load_eval(name)}
        mine = [p for p in pos if p['origin'] == arm]
        bad = [p['k'] for p in mine
               if by[p['k']]['pts'] != p['pts'] or by[p['k']]['moon'] != p['moon']
               or by[p['k']]['took_over'] != p['act'][p['s']]]
        print(f'{name} on its own {len(mine)} positions: {len(mine) - len(bad)} reproduce the '
              f'replay exactly, {len(bad)} differ {bad[:5]}')
        ok &= not bad
    print('NULL CONTRACT ' + ('PASS' if ok else 'FAIL'))
    return ok


def cmd_compare(a):
    pos = load_set()
    ra = {r['k']: r for r in load_eval(a.a)}
    rb = {r['k']: r for r in load_eval(a.b)}
    rep = {}
    for st in ('stop', 'false_alarm'):
        ps = [p for p in pos if p['set'] == st]
        d = [ra[p['k']]['pts'][p['seat']] - rb[p['k']]['pts'][p['seat']] for p in ps]
        om = lambda r, p: 1.0 if 0 <= r[p['k']]['moon'] != p['seat'] else 0.0
        dm = [om(ra, p) - om(rb, p) for p in ps]
        diff_card = sum(ra[p['k']]['took_over'] != rb[p['k']]['took_over'] for p in ps)
        rep[st] = {'positions': len(ps), f'points {a.a} - {a.b}': _stats(d),
                   f'opponent moons {a.a} - {a.b}': _stats(dm),
                   'first card differs': diff_card}
    print(json.dumps(rep, indent=1))


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('cmd', choices=('build', 'eval', 'check', 'compare'))
    ap.add_argument('--net')
    ap.add_argument('--tag')
    ap.add_argument('--mode')
    ap.add_argument('--procs', type=int, default=16)
    ap.add_argument('--a')
    ap.add_argument('--b')
    a = ap.parse_args()
    if a.cmd == 'eval' and not (a.net and a.mode):
        raise SystemExit('eval needs --net and --mode')
    {'build': cmd_build, 'eval': cmd_eval, 'check': lambda x: sys.exit(0 if cmd_check(x) else 1),
     'compare': cmd_compare}[a.cmd](a)
