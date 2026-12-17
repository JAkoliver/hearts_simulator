"""Variance-only reader for the mixed-field pilot (docs/mixed_eval_field_prereg.md
§6 "The n rule", §13 freeze record).

Reads the pilot's P, L and Z chunks (8a89da90 vs v6.2, seed block
1,951,000,000) and prints, per guard, the per-unit SD of the paired
difference and the n it implies. It NEVER computes for output, prints or
writes a mean, a sign or a z: means are formed only inside the SD.

Per unit (one seed = one cluster):
  G1  P  d = cand points - ref points at the test seat, all tables
  G2  P  the same d, homogeneous tables of each family only (§13)
  G3  L  d = cand placement - ref placement at the test seat
  G4  L+Z shrink = (Z_ref - L_ref) - (Z_cand - L_cand), placements, paired
       by match: SD only. Its margin m_C = ½ĝ comes from A6, so the pilot
       cannot size G4; L and Z run at G3's n and G4's power is reported
       after A6.
  A6  L+Z g_ref = Z_ref - L_ref: SD only, for information.

Field: the four families A4 settled (equity_data/mixed_field/a4/a4.json):
{rules-bot, search-bot, moon-attacker}, {v3-m7}, {v4-m10}, {early v5-M}.
A pilot whose manifest seats any other grouping is refused.

n rule: the smallest multiple of the chunk size (12 units, one schedule
block of 4 families) with SE = SD/sqrt(n_eff) <= m / 2.487, where n_eff = n
for G1 and G3, and n/12 (one homogeneous table per family per block) for
G2. P runs at max(G1, G2); L and Z at G3.

Cost rows (A7): each run's wall time from its run.log DONE line, per 1,000
units at the pool width it ran on, and the quote for one guard use
(candidate + reference arms) at the n above, against the 24 h cap.

Usage: python scripts/mixed_field_pilot_sd.py <pilot_dir> [--json out.json]
"""
import argparse
import glob
import json
import math
import os
import re
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

SEED = 1_951_000_000
UNITS = {'P': 2004, 'L': 408, 'Z': 408}
CHUNK = 12
# the field A4 settled (a4.json 9d5e3193): H2 as one family, plus early v5-M
FIELD = {'bruno': ['rules', 'search', 'moon'], 'v3m7': ['v3m7'], 'v4m10': ['v4m10'],
         'v5m_early': ['v5m_early']}
CAND_MD5, REF_MD5 = '8a89da90', 'd6990fa1'
Z_SUM = 1.645 + 0.842          # 2.487: 80% power at true Δ = 0
M_P, M_W, M_L = 0.05, 0.15, 0.030
CAP_HOURS = 24.0
# §13 code md5s (first 8 hex) that a Stage A run must carry
FROZEN_CODE = {
    'mixed_field.py': '4cffb23d',
    'third_party/hearts_bench_ports/__init__.py': '8518032f',
    'third_party/hearts_bench_ports/cards.py': '2ca14095',
    'third_party/hearts_bench_ports/fast_rollout.py': 'c92173ba',
    'third_party/hearts_bench_ports/moon_attacker.py': '5a19859d',
    'third_party/hearts_bench_ports/rules_bot.py': '8bccc190',
    'third_party/hearts_bench_ports/sampler.py': '9e4677d6',
    'third_party/hearts_bench_ports/search_bot.py': '2d2bef9a',
    'third_party/hearts_bench_ports/sim.py': 'd0389e3a',
    'third_party/hearts_bench_ports/v8math.py': '08f98138',
    'third_party/hearts_bench_ports/cpp/bruno_rollout.cpp': '2df25520',
    'third_party/hearts_bench_ports/_bruno_rollout.cp313-win_amd64.pyd': '6f75b0eb',
    'search_rollout': 'cpp',
}


def sd(xs):
    """Sample SD (ddof 1). The mean exists only inside this function."""
    n = len(xs)
    if n < 2:
        raise SystemExit('SD needs at least 2 units')
    m = sum(xs) / n
    return math.sqrt(sum((x - m) ** 2 for x in xs) / (n - 1))


def n_for(s, margin, per_block=1):
    """Smallest multiple of CHUNK with s / sqrt(n_eff) <= margin / Z_SUM,
    n_eff = n * per_block / CHUNK (per_block homogeneous tables of one
    family per block) or n when per_block is None."""
    need = (Z_SUM * s / margin) ** 2
    if per_block is None:
        return CHUNK * max(1, math.ceil(need / CHUNK))
    return CHUNK * max(1, math.ceil(need / per_block))


def load(d, run):
    with open(os.path.join(d, f'manifest_{run}.json')) as f:
        man = json.load(f)
    problems = []
    if man['seed'] != SEED or man['sched_seed'] != SEED:
        problems.append(f'seed {man["seed"]}/{man["sched_seed"]} is not the pilot block {SEED}')
    if man['units'] != UNITS[run] or man['chunk'] != CHUNK:
        problems.append(f'units/chunk {man["units"]}/{man["chunk"]}, frozen {UNITS[run]}/{CHUNK}')
    if man['cand_md5'] != CAND_MD5 or man['ref_md5'] != REF_MD5:
        problems.append(f'nets {man["cand_md5"]}/{man["ref_md5"]}, frozen {CAND_MD5}/{REF_MD5}')
    if man['families'] != FIELD:
        problems.append(f'families {man["families"]}, A4 field {FIELD}')
    if man.get('full_forward'):
        problems.append('full_forward set')
    for k, v in FROZEN_CODE.items():
        if man['code'].get(k) != v:
            problems.append(f'code {k}: {man["code"].get(k)} != frozen {v}')
    rows = {}
    for p in sorted(glob.glob(os.path.join(d, f'{run}_*.jsonl'))):
        with open(p, encoding='utf-8') as f:
            for line in f:
                r = json.loads(line)
                rows[r['i']] = r
    missing = [i for i in range(man['units']) if i not in rows]
    if missing:
        problems.append(f'{len(missing)} units missing (first {missing[:5]})')
    if problems:
        raise SystemExit(f'{run}: REFUSE, not the frozen pilot:\n  ' + '\n  '.join(problems))
    return man, rows


def wall(d, run):
    """(seconds, procs) of the run's single complete launch, from run.log."""
    path = os.path.join(d, 'run.log')
    procs, secs, launches = None, None, 0
    with open(path, encoding='utf-8') as f:
        for line in f:
            m = re.search(rf' {run}: cand .* running (\d+) on (\d+) procs', line)
            if m and int(m.group(1)) > 0:
                launches += 1
                procs = int(m.group(2))
            m = re.search(rf' {run}: DONE \d+ chunks in (\d+) s', line)
            if m:
                secs = int(m.group(1))
    if launches != 1 or secs is None:
        return None, procs, launches
    return secs, procs, launches


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('pilot_dir')
    ap.add_argument('--json')
    a = ap.parse_args()
    import mixed_field as mf

    data = {run: load(a.pilot_dir, run) for run in ('P', 'L', 'Z')}
    man_p, rows_p = data['P']
    sched = mf.Schedule(man_p['families'], man_p['sched_seed'])

    def at_seat(arm, key):
        return arm[key][arm['seat']]

    # G1 / G2 (P)
    d_all, d_fam = [], {f: [] for f in sched.names}
    for i in sorted(rows_p):
        r = rows_p[i]
        d = at_seat(r['a'], 'pts') - at_seat(r['b'], 'pts')
        d_all.append(d)
        fams = {sched.family_of(s) for s in r['a']['specs'] if s != '*'}
        if len(fams) == 1:
            d_fam[fams.pop()].append(d)
    # G3, G4, A6 (L, Z)
    rows_l, rows_z = data['L'][1], data['Z'][1]
    d_l, shrink, g_ref = [], [], []
    for i in sorted(rows_l):
        rl, rz = rows_l[i], rows_z[i]
        la, lb = at_seat(rl['a'], 'place'), at_seat(rl['b'], 'place')
        za, zb = at_seat(rz['a'], 'place'), at_seat(rz['b'], 'place')
        d_l.append(la - lb)
        shrink.append((zb - lb) - (za - la))
        g_ref.append(zb - lb)

    s_g1 = sd(d_all)
    s_g2 = {f: sd(v) for f, v in d_fam.items()}
    s_g3 = sd(d_l)
    n_g1 = n_for(s_g1, M_P, None)
    n_g2 = {f: n_for(s, M_W, 1) for f, s in s_g2.items()}
    n_g3 = n_for(s_g3, M_L, None)
    n_p = max([n_g1] + list(n_g2.values()))
    n_lz = n_g3

    rep = {
        'pilot_dir': a.pilot_dir, 'seed': SEED, 'units': UNITS,
        'sd': {
            'G1_points_P': round(s_g1, 4),
            'G2_points_P_homogeneous': {f: {'sd': round(s, 4), 'tables': len(d_fam[f])}
                                        for f, s in s_g2.items()},
            'G3_placement_L': round(s_g3, 4),
            'G4_shrink_LZ': round(sd(shrink), 4),
            'A6_g_ref_LZ_info': round(sd(g_ref), 4),
        },
        'n': {'G1': n_g1, 'G2': n_g2, 'G3': n_g3,
              'G4': 'not sized by the pilot (m_C from A6); runs at the L/Z n',
              'P': n_p, 'L': n_lz, 'Z': n_lz},
    }

    cost, quote, ok = {}, 0.0, True
    for run, n in (('P', n_p), ('L', n_lz), ('Z', n_lz)):
        secs, procs, launches = wall(a.pilot_dir, run)
        if secs is None:
            cost[run] = {'note': f'no single complete launch in run.log ({launches} launches)'}
            ok = False
            continue
        per_1000 = secs * 1000.0 / UNITS[run]
        cost[run] = {'wall_s': secs, 'units': UNITS[run], 'procs': procs,
                     'wall_s_per_1000_units': round(per_1000, 1)}
        quote += per_1000 * n / 1000.0
    rep['cost'] = cost
    if ok:
        rep['quote_one_guard_use_hours'] = round(quote / 3600.0, 2)
        rep['over_24h_cap'] = quote / 3600.0 > CAP_HOURS
    print(json.dumps(rep, indent=1))
    if a.json:
        with open(a.json, 'w', encoding='utf-8') as f:
            json.dump(rep, f, indent=1)


if __name__ == '__main__':
    main()
