"""Mixed-field Stage A check A3, exact A/A (docs/mixed_eval_field_prereg.md
§6 A3, §13).

v6.2 against v6.2 through P, L and Z, one 9-unit chunk each, seed block
1,952,000,000. Every paired difference must be exactly 0: the test seat's
deal points (P), and its placement and final score (L, Z). The stronger
check is also read and must hold: both arms' records are identical in every
field (seat, seating, deal hashes, all four scores, moons, decision counts).

Usage: python scripts/mixed_field_a3.py [--a3 equity_data/mixed_field/a3]
"""
import argparse
import json
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
A3_SEED = 1_952_000_000
UNITS = 9
REF = 'd6990fa1'


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--a3', default=os.path.join(ROOT, 'equity_data', 'mixed_field', 'a3'))
    a = ap.parse_args()
    rep = {'a3': a.a3, 'runs': {}}
    ok = True
    for run in ('P', 'L', 'Z'):
        with open(os.path.join(a.a3, f'manifest_{run}.json')) as f:
            man = json.load(f)
        if (man['seed'], man['cand_md5'], man['ref_md5'], man['units']) != (A3_SEED, REF, REF, UNITS):
            raise SystemExit(f'{run}: not the registered A3 run')
        rows = []
        with open(os.path.join(a.a3, f'{run}_00000.jsonl')) as f:
            for line in f:
                rows.append(json.loads(line))
        if [r['i'] for r in rows] != list(range(UNITS)):
            raise SystemExit(f'{run}: units {[r["i"] for r in rows]}, expected 0..{UNITS - 1}')
        diffs, identical = [], 0
        for r in rows:
            x, y = r['a'], r['b']
            s = x['seat']
            if run == 'P':
                diffs.append(x['pts'][s] - y['pts'][s])
            else:
                diffs.append(x['place'][s] - y['place'][s])
                diffs.append(x['final'][s] - y['final'][s])
            identical += x == y
        nonzero = sum(d != 0 for d in diffs)
        rep['runs'][run] = {'units': len(rows), 'paired_diffs': len(diffs),
                            'nonzero': nonzero, 'arms_identical': identical}
        ok &= nonzero == 0 and identical == len(rows)
    rep['pass'] = ok
    with open(os.path.join(a.a3, 'a3.json'), 'w', encoding='utf-8') as f:
        json.dump(rep, f, indent=1)
    print(json.dumps(rep, indent=1))
    print('A3 ' + ('PASS' if ok else 'HALT: a paired difference is not exactly 0'))
    sys.exit(0 if ok else 1)


if __name__ == '__main__':
    main()
