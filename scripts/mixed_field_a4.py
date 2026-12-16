"""Mixed-field Stage A check A4, diversity (docs/mixed_eval_field_prereg.md
§6 A4, §13).

States. A3's units (v6.2 vs v6.2, seed block 1,952,000,000, one chunk each
of P, L and Z) are replayed exactly; a probe at every seat asks every
member for its card at each PLAY decision with at least two legal cards
(forced cards would agree trivially; passing is a different action), then
lets the seat's real agent act. Asking changes nothing (base policies are
pure), and the replay is checked byte-identical to A3's chunk files.
Each decision is one state, as the seat that faced it saw it (P: zero
context; L: true context; Z: the test seat's context zeroed). A3's two
arms play identical decisions; each is kept once, keyed by run and
decision key. The fixed set is 5,000 states drawn uniformly without
replacement from the sorted pool, by a generator seeded
SeedSequence([1952000000, 0xA4]). A pool under 5,000 halts.

Members, base policies (argmax, no noise):
  T  8a89da90, v6.1, v6.2, arm a, arm b, shooter_agg_v1b, shooter_sel_v1,
     shooter_sel_v2 (shooters loaded as verify_shooter.load_clone does);
  H1 v3-m7, v4-m10;  H2 rules-bot, search-bot, moon-attacker;  H? early v5-M.

Readout (registered rules):
  - a held-out member agreeing >= 90% with any T member leaves the field
    (this decides H?);
  - held-out members agreeing >= 90% pairwise are one family (transitive);
    H2's three are one family by registration;
  - at least 3 distinct held-out families, at least one non-neural, or HALT.

Usage: python scripts/mixed_field_a4.py --mode "<user's mode>" --a3 <A3 dir>
       [--out equity_data/mixed_field/a4]
"""
import argparse
import filecmp
import hashlib
import itertools
import json
import multiprocessing
import os
import subprocess
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

A3_SEED = 1_952_000_000
N_STATES = 5000
DRAW_SEED = [A3_SEED, 0xA4]
AGREE = 0.90
T_MEMBERS = {
    '8a89da90': 'Hall_of_Fame/hearts_model_milestone_1785322724.pth',
    'v6.1': 'Hall_of_Fame/hearts_model_milestone_1789949580.pth',
    'v6.2': 'Hall_of_Fame/hearts_model_milestone_1797095013.pth',
    'arm_a': 'v6_stage3/freeze_arm_a.pth',
    'arm_b': 'v6_stage3/armb_lr3e-4.ep4.pth',
    'shooter_agg_v1b': 'shooter_agg_v1b.pth',
    'shooter_sel_v1': 'shooter_sel_v1.pth',
    'shooter_sel_v2': 'shooter_sel_v2.pth',
}
HELD = {'v3m7': 'H1', 'v4m10': 'H1', 'rules': 'H2', 'search': 'H2', 'moon': 'H2',
        'v5m_early': 'H?'}
REGISTERED_ONE_FAMILY = [('rules', 'search', 'moon')]
NON_NEURAL = {'rules', 'search', 'moon'}


def md5(path):
    h = hashlib.md5()
    with open(path, 'rb') as f:
        for b in iter(lambda: f.read(1 << 20), b''):
            h.update(b)
    return h.hexdigest()[:8]


def member_agents():
    import mixed_field as mf
    from verify_shooter import load_clone
    agents = {}
    for name, path in T_MEMBERS.items():
        if name.startswith('shooter'):
            net, _ = load_clone(path)
            agents[name] = mf.NetAgent(net)
        else:
            agents[name] = mf.make_agent(path)
    for name in HELD:
        agents[name] = mf.make_agent(name)     # base policy: no '~'
    return agents


def replay(job):
    """Worker: replay one A3 run type with probes; returns (run, records,
    identical, seconds)."""
    run, a3_dir, out_dir = job
    import headroom
    headroom.apply_process_priority(True)
    import mixed_field as mf
    with open(os.path.join(a3_dir, f'manifest_{run}.json')) as f:
        man = json.load(f)
    members = member_agents()
    records, seen = [], set()
    real_make = mf.make_agent

    class Probe:
        def __init__(self, inner):
            self.inner = inner

        def act(self, d):
            if not d.passing and len(d.legal) >= 2:
                key = (run,) + tuple(int(k) for k in d.key)
                if key not in seen:
                    seen.add(key)
                    records.append({'id': list(key), 'seat': d.seat, 'legal': list(d.legal),
                                    'zero_ctx': bool(d.zero_ctx),
                                    'ans': {m: int(a.act(d)) for m, a in members.items()}})
            return self.inner.act(d)

    mf.make_agent = lambda spec: Probe(real_make(spec))
    t0 = time.time()
    os.makedirs(out_dir, exist_ok=True)
    n_chunks = man['units'] // man['chunk']
    identical = True
    for c in range(n_chunks):
        mf.run_chunk((run, man['cand'], man['ref'], man['families'], man['sched_seed'],
                      man['seed'], c, man['chunk'], man['chunk'], out_dir))
        identical &= filecmp.cmp(mf.chunk_path(a3_dir, run, c), mf.chunk_path(out_dir, run, c),
                                 shallow=False)
    return run, records, identical, time.time() - t0


def readout(recs):
    import numpy as np
    names = list(recs[0]['ans'])
    agree = {}
    for x, y in itertools.combinations(names, 2):
        agree[f'{x}|{y}'] = sum(r['ans'][x] == r['ans'][y] for r in recs) / len(recs)

    def ag(x, y):
        return agree.get(f'{x}|{y}', agree.get(f'{y}|{x}'))

    leaves = {h: [t for t in T_MEMBERS if ag(h, t) >= AGREE] for h in HELD}
    staying = [h for h in HELD if not leaves[h]]
    parent = {h: h for h in staying}

    def find(h):
        while parent[h] != h:
            parent[h] = parent[parent[h]]
            h = parent[h]
        return h

    def union(x, y):
        parent[find(x)] = find(y)

    merged_by_agreement = []
    for x, y in itertools.combinations(staying, 2):
        if ag(x, y) >= AGREE:
            union(x, y)
            merged_by_agreement.append([x, y, round(ag(x, y), 4)])
    for group in REGISTERED_ONE_FAMILY:
        g = [h for h in group if h in parent]
        for x, y in zip(g, g[1:]):
            union(x, y)
    fams = {}
    for h in staying:
        fams.setdefault(find(h), []).append(h)
    families = sorted(sorted(v) for v in fams.values())
    n_fam = len(families)
    non_neural = any(set(f) & NON_NEURAL for f in families)
    return {
        'members': names,
        'agreement': {k: round(v, 4) for k, v in agree.items()},
        'held_out_vs_T_max': {h: max((round(ag(h, t), 4), t) for t in T_MEMBERS) for h in HELD},
        'leaves_field': {h: v for h, v in leaves.items() if v},
        'merged_by_agreement': merged_by_agreement,
        'families': families,
        'h_unknown_qualifies': 'v5m_early' in staying,
        'minimum_met': n_fam >= 3 and non_neural,
        'n_families': n_fam,
        'has_non_neural': non_neural,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--mode', required=True, help="the user's mode for this launch")
    ap.add_argument('--a3', required=True, help='A3 output directory')
    ap.add_argument('--out', default='equity_data/mixed_field/a4')
    a = ap.parse_args()
    os.chdir(ROOT)
    import numpy as np
    import mixed_field as mf

    for run in mf.RUN_TYPES:
        with open(os.path.join(a.a3, f'manifest_{run}.json')) as f:
            man = json.load(f)
        if man['seed'] != A3_SEED or man['ref_md5'] != 'd6990fa1' or man['cand_md5'] != 'd6990fa1':
            raise SystemExit(f'{run}: {a.a3} is not A3 (seed {man["seed"]}, nets '
                             f'{man["cand_md5"]}/{man["ref_md5"]})')
    if subprocess.run([sys.executable, 'scripts/r9_preflight.py', '--stage', 'cpu',
                       '--mode', a.mode]).returncode != 0:
        raise SystemExit('preflight REFUSED; nothing launched')

    jobs = [(run, a.a3, os.path.join(a.out, 'replay')) for run in mf.RUN_TYPES]
    with multiprocessing.Pool(len(jobs), maxtasksperchild=1) as pool:
        results = pool.map(replay, jobs, chunksize=1)
    identical = {run: ok for run, _, ok, _ in results}
    secs = {run: round(s, 1) for run, _, _, s in results}
    pool_recs = [r for _, recs, _, _ in results for r in recs]
    pool_recs.sort(key=lambda r: r['id'])
    rep = {'a3': a.a3, 'replay_identical': identical, 'seconds': secs,
           'pool': len(pool_recs),
           'pool_by_run': {run: sum(r['id'][0] == run for r in pool_recs) for run in mf.RUN_TYPES},
           'draw_seed': DRAW_SEED, 'n_states': N_STATES,
           'script_md5': md5(os.path.abspath(__file__))}
    ok = all(identical.values())
    if not ok:
        rep['halt'] = 'replay differs from A3: states are not A3\'s'
    elif len(pool_recs) < N_STATES:
        rep['halt'] = f'pool {len(pool_recs)} < {N_STATES} states'
        ok = False
    if ok:
        rng = np.random.default_rng(np.random.SeedSequence(DRAW_SEED))
        pick = sorted(int(i) for i in rng.choice(len(pool_recs), N_STATES, replace=False))
        drawn = [pool_recs[i] for i in pick]
        os.makedirs(a.out, exist_ok=True)
        with open(os.path.join(a.out, 'states.jsonl'), 'w', newline='\n') as f:
            for r in drawn:
                f.write(json.dumps(r, separators=(',', ':')) + '\n')
        rep['drawn_by_run'] = {run: sum(r['id'][0] == run for r in drawn) for run in mf.RUN_TYPES}
        rep.update(readout(drawn))
        if not rep['minimum_met']:
            rep['halt'] = 'fewer than 3 held-out families, or none non-neural'
    os.makedirs(a.out, exist_ok=True)
    with open(os.path.join(a.out, 'a4.json'), 'w', encoding='utf-8') as f:
        json.dump(rep, f, indent=1)
    print(json.dumps(rep, indent=1))
    print('A4 ' + ('HALT: ' + rep['halt'] if 'halt' in rep else 'PASS'))
    sys.exit(0 if 'halt' not in rep else 1)


if __name__ == '__main__':
    main()
