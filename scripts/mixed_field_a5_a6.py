"""Readout for mixed-field Stage A checks A5 (discrimination) and A6 (context
value), docs/mixed_eval_field_prereg.md §6 and §13.

Arms: 'a' is the candidate, 'b' the reference v6.2, on common seeds. Each
unit (deal or match) is one seed and one cluster; SE = SD / sqrt(n) (ddof 1).
Lower is better for points and for placement (1 = first).

A5 D1, sanity (v3-m7 vs v6.2, seed block 1,953,000,000):
    P: d = cand points - ref points at the test seat
    L: d = cand placement - ref placement at the test seat
    PASS only if z = mean(d) / SE >= 3 on BOTH (v3-m7 worse). Else HALT.
A5 D2, agreement with the match gate (8a89da90 vs v6.2, 1,954,000,000):
    L: d as above. agrees: z >= 1.645 (v6.2 better); inconclusive:
       |z| < 1.645; contradicts: z <= -1.645 (not a halt; the field is then
       not used as a guard until the user reviews).
    P: d as above, reported, no band.
A6, context value (v6.2's arm 'b' of D2's L and Z, paired by match):
    g = place(Z) - place(L), positive = context helps.
    z(g) >= 2: m_C = g_hat / 2 (G4 margin). Otherwise G4 is report-only.
    The candidate arm's gap is reported for information.

Every run's manifest must match the §13 record (seed block, sizes, chunk
12, nets, A4's four families, code md5s); otherwise the readout refuses.
--scratch skips those checks, for testing the arithmetic on scratch data.

Usage: python scripts/mixed_field_a5_a6.py [--d1 DIR] [--d2 DIR]
           [--json OUT] [--scratch]
"""
import argparse
import json
import math
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, 'scripts'))
from mixed_field_pilot_sd import FROZEN_CODE, FIELD, CHUNK   # noqa: E402

N_P, N_LZ = 79_716, 2_196
REF_MD5 = 'd6990fa1'
RUNS = {
    'd1': {'seed': 1_953_000_000, 'cand_md5': '2e1f46e2', 'types': ('P', 'L')},
    'd2': {'seed': 1_954_000_000, 'cand_md5': '8a89da90', 'types': ('P', 'L', 'Z')},
}
Z_D1, Z_D2, Z_A6 = 3.0, 1.645, 2.0


def load(d, name, run, scratch):
    with open(os.path.join(d, f'manifest_{run}.json')) as f:
        man = json.load(f)
    spec = RUNS[name]
    problems = []
    if not scratch:
        if man['seed'] != spec['seed'] or man['sched_seed'] != spec['seed']:
            problems.append(f'seed {man["seed"]}/{man["sched_seed"]}, registered {spec["seed"]}')
        want = N_P if run == 'P' else N_LZ
        if man['units'] != want or man['chunk'] != CHUNK:
            problems.append(f'units/chunk {man["units"]}/{man["chunk"]}, registered {want}/{CHUNK}')
        if man['cand_md5'] != spec['cand_md5'] or man['ref_md5'] != REF_MD5:
            problems.append(f'nets {man["cand_md5"]}/{man["ref_md5"]}')
        if man['families'] != FIELD:
            problems.append(f'families {man["families"]}')
        if man.get('full_forward'):
            problems.append('full_forward set')
        for k, v in FROZEN_CODE.items():
            if man['code'].get(k) != v:
                problems.append(f'code {k}: {man["code"].get(k)} != {v}')
    rows = {}
    for fn in sorted(os.listdir(d)):
        if fn.startswith(f'{run}_') and fn.endswith('.jsonl'):
            with open(os.path.join(d, fn), encoding='utf-8') as f:
                for line in f:
                    r = json.loads(line)
                    if r['i'] in rows:
                        problems.append(f'unit {r["i"]} twice')
                    rows[r['i']] = r
    if sorted(rows) != list(range(man['units'])):
        problems.append(f'{len(rows)} units read, manifest says {man["units"]}')
    if problems:
        raise SystemExit(f'{name} {run}: REFUSE, not the registered run:\n  ' + '\n  '.join(problems))
    return [rows[i] for i in range(man['units'])]


def stats(xs):
    n = len(xs)
    m = sum(xs) / n
    sd = math.sqrt(sum((x - m) ** 2 for x in xs) / (n - 1))
    se = sd / math.sqrt(n)
    z = m / se if se > 0 else (0.0 if m == 0 else math.copysign(math.inf, m))
    return {'n': n, 'mean': round(m, 5), 'sd': round(sd, 5), 'se': round(se, 5),
            'z': round(z, 3) if math.isfinite(z) else z,
            'ci95': [round(m - 1.96 * se, 5), round(m + 1.96 * se, 5)]}


def at(arm, key):
    return arm[key][arm['seat']]


def d_points(rows):
    return [at(r['a'], 'pts') - at(r['b'], 'pts') for r in rows]


def d_place(rows):
    return [at(r['a'], 'place') - at(r['b'], 'place') for r in rows]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--d1', default=os.path.join(ROOT, 'equity_data', 'mixed_field', 'd1'))
    ap.add_argument('--d2', default=os.path.join(ROOT, 'equity_data', 'mixed_field', 'd2'))
    ap.add_argument('--json')
    ap.add_argument('--scratch', action='store_true')
    a = ap.parse_args()

    d1 = {run: load(a.d1, 'd1', run, a.scratch) for run in RUNS['d1']['types']}
    d2 = {run: load(a.d2, 'd2', run, a.scratch) for run in RUNS['d2']['types']}

    rep = {'scratch': a.scratch, 'd1_dir': a.d1, 'd2_dir': a.d2}

    # A5 D1
    p1, l1 = stats(d_points(d1['P'])), stats(d_place(d1['L']))
    d1_pass = p1['z'] >= Z_D1 and l1['z'] >= Z_D1
    rep['D1'] = {'P_points_cand_minus_ref': p1, 'L_placement_cand_minus_ref': l1,
                 'rule': 'v3-m7 worse on P and L, z >= 3 each', 'pass': d1_pass}

    # A5 D2
    p2, l2 = stats(d_points(d2['P'])), stats(d_place(d2['L']))
    if l2['z'] >= Z_D2:
        reading = 'agrees'
    elif l2['z'] <= -Z_D2:
        reading = 'contradicts'
    else:
        reading = 'inconclusive'
    rep['D2'] = {'L_placement_cand_minus_ref': l2, 'L_reading': reading,
                 'P_points_cand_minus_ref_report_only': p2,
                 'rule': 'agrees z >= 1.645 (v6.2 better); contradicts z <= -1.645'}

    # A6 (v6.2 = arm b of D2's L and Z, paired by match index)
    L, Z = d2['L'], d2['Z']
    for rl, rz in zip(L, Z):
        if rl['i'] != rz['i'] or rl['b']['seat'] != rz['b']['seat'] or rl['b']['specs'] != rz['b']['specs']:
            raise SystemExit(f'A6: L and Z unit {rl["i"]} are not paired')
    g_ref = stats([at(rz['b'], 'place') - at(rl['b'], 'place') for rl, rz in zip(L, Z)])
    g_cand = stats([at(rz['a'], 'place') - at(rl['a'], 'place') for rl, rz in zip(L, Z)])
    detected = g_ref['z'] >= Z_A6
    rep['A6'] = {'g_ref_v62_Z_minus_L': g_ref, 'detected': detected,
                 'm_C': round(g_ref['mean'] / 2, 5) if detected else None,
                 'G4': 'guard with margin m_C' if detected else
                       'report only (context value not detectable on this field at this n)',
                 'g_cand_8a89da90_info': g_cand}

    rep['stage_A5'] = 'PASS' if d1_pass else 'HALT (D1 failed)'
    if d1_pass and reading == 'contradicts':
        rep['stage_A5'] += '; D2 contradicts: field not used as a guard until the user reviews'
    print(json.dumps(rep, indent=1))
    if a.json:
        with open(a.json, 'w', encoding='utf-8') as f:
            json.dump(rep, f, indent=1)
    sys.exit(0 if d1_pass else 1)


if __name__ == '__main__':
    main()
