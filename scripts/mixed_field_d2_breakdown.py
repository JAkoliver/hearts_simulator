"""EXPLORATORY breakdown of mixed-field A5 D2 (8a89da90 vs v6.2), after the
registered readout (docs/mixed_eval_field_stage_a_results.md). Nothing here
is a registered test; z values are descriptive and uncorrected for the
number of cuts.

Arms: 'a' = 8a89da90 (candidate), 'b' = v6.2 (reference), common seeds.
Differences are a − b at the test seat; lower is better for points and
placement.

Cuts:
  L/Z  placement and final-score gap overall, by table family (homogeneous
       tables per family, mixed tables), first/last-place rates, match
       length, and moons per match (test seat shot / an opponent shot),
       per arm and paired.
  P    points gap by table family, and moon rates per arm (test seat shot,
       opponent shot) with the points gap split by whether either arm saw
       a moon.

Usage: python scripts/mixed_field_d2_breakdown.py [--d2 DIR] [--json OUT]
"""
import argparse
import json
import math
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)


def stats(xs):
    n = len(xs)
    if n < 2:
        return {'n': n}
    m = sum(xs) / n
    sd = math.sqrt(sum((x - m) ** 2 for x in xs) / (n - 1))
    se = sd / math.sqrt(n)
    return {'n': n, 'mean': round(m, 4), 'se': round(se, 4),
            'z': round(m / se, 2) if se > 0 else None}


def rows(d, run):
    out = {}
    for fn in os.listdir(d):
        if fn.startswith(run + '_') and fn.endswith('.jsonl'):
            with open(os.path.join(d, fn), encoding='utf-8') as f:
                for line in f:
                    r = json.loads(line)
                    out[r['i']] = r
    return [out[i] for i in sorted(out)]


def at(arm, key):
    return arm[key][arm['seat']]


def table_kind(sched, arm):
    fams = {sched.family_of(s) for s in arm['specs'] if s != '*'}
    return ('homog:' + fams.pop()) if len(fams) == 1 else 'mixed'


def match_cuts(R, sched):
    out = {}
    out['placement_gap'] = stats([at(r['a'], 'place') - at(r['b'], 'place') for r in R])
    out['final_score_gap'] = stats([at(r['a'], 'final') - at(r['b'], 'final') for r in R])
    kinds = {}
    for r in R:
        kinds.setdefault(table_kind(sched, r['a']), []).append(r)
    out['placement_gap_by_table'] = {k: stats([at(r['a'], 'place') - at(r['b'], 'place') for r in v])
                                     for k, v in sorted(kinds.items())}
    for arm, name in (('a', '8a89da90'), ('b', 'v6.2')):
        pl = [at(r[arm], 'place') for r in R]
        out[f'{name}_first_rate'] = round(sum(p == 1 for p in pl) / len(pl), 4)
        out[f'{name}_last_rate'] = round(sum(p == 4 for p in pl) / len(pl), 4)
        out[f'{name}_mean_place'] = round(sum(pl) / len(pl), 4)
    out['first_rate_gap'] = stats([(at(r['a'], 'place') == 1) - (at(r['b'], 'place') == 1) for r in R])
    out['last_rate_gap'] = stats([(at(r['a'], 'place') == 4) - (at(r['b'], 'place') == 4) for r in R])
    out['deals_per_match_gap'] = stats([r['a']['deals'] - r['b']['deals'] for r in R])

    def moons(arm):
        s = arm['seat']
        own = sum(m == s for m in arm['moons'])
        opp = sum(m >= 0 and m != s for m in arm['moons'])
        return own, opp
    own_gap, opp_gap = [], []
    for r in R:
        oa, pa = moons(r['a'])
        ob, pb = moons(r['b'])
        own_gap.append(oa - ob)
        opp_gap.append(pa - pb)
    out['own_moons_per_match_gap'] = stats(own_gap)
    out['opp_moons_per_match_gap'] = stats(opp_gap)
    for arm, name in (('a', '8a89da90'), ('b', 'v6.2')):
        tot = sum(r[arm]['deals'] for r in R)
        out[f'{name}_opp_moon_rate_per_deal'] = round(sum(moons(r[arm])[1] for r in R) / tot, 4)
        out[f'{name}_own_moon_rate_per_deal'] = round(sum(moons(r[arm])[0] for r in R) / tot, 4)
    # placement gap split by whether the two arms' opponent-moon counts differ
    same = [r for r in R if moons(r['a'])[1] == moons(r['b'])[1]]
    diff = [r for r in R if moons(r['a'])[1] != moons(r['b'])[1]]
    out['placement_gap_opp_moons_equal'] = stats([at(r['a'], 'place') - at(r['b'], 'place') for r in same])
    out['placement_gap_opp_moons_differ'] = stats([at(r['a'], 'place') - at(r['b'], 'place') for r in diff])
    return out


def deal_cuts(R, sched):
    out = {'points_gap': stats([at(r['a'], 'pts') - at(r['b'], 'pts') for r in R])}
    kinds = {}
    for r in R:
        kinds.setdefault(table_kind(sched, r['a']), []).append(r)
    out['points_gap_by_table'] = {k: stats([at(r['a'], 'pts') - at(r['b'], 'pts') for r in v])
                                  for k, v in sorted(kinds.items())}

    def moon(arm):
        m, s = arm['moon'], arm['seat']
        return 'none' if m < 0 else ('own' if m == s else 'opp')
    for arm, name in (('a', '8a89da90'), ('b', 'v6.2')):
        ms = [moon(r[arm]) for r in R]
        out[f'{name}_opp_moon_rate'] = round(ms.count('opp') / len(ms), 4)
        out[f'{name}_own_moon_rate'] = round(ms.count('own') / len(ms), 4)
    out['opp_moon_rate_gap'] = stats([(moon(r['a']) == 'opp') - (moon(r['b']) == 'opp') for r in R])
    out['own_moon_rate_gap'] = stats([(moon(r['a']) == 'own') - (moon(r['b']) == 'own') for r in R])
    nomoon = [r for r in R if moon(r['a']) == 'none' and moon(r['b']) == 'none']
    some = [r for r in R if not (moon(r['a']) == 'none' and moon(r['b']) == 'none')]
    out['points_gap_no_moon_either_arm'] = stats([at(r['a'], 'pts') - at(r['b'], 'pts') for r in nomoon])
    out['points_gap_moon_in_either_arm'] = stats([at(r['a'], 'pts') - at(r['b'], 'pts') for r in some])
    # opponent moons by table kind and by the shooter's member slot, per arm
    by_kind, by_shooter = {}, {}
    for r in R:
        k = table_kind(sched, r['a'])
        e = by_kind.setdefault(k, {'deals': 0, 'a': 0, 'b': 0, 'pts_gap_moon_deals': 0})
        e['deals'] += 1
        for arm in ('a', 'b'):
            if moon(r[arm]) == 'opp':
                e[arm] += 1
                sh = r[arm]['specs'][r[arm]['moon']].rstrip('~')
                by_shooter.setdefault(sh, {'a': 0, 'b': 0})[arm] += 1
        if moon(r['a']) != 'none' or moon(r['b']) != 'none':
            e['pts_gap_moon_deals'] += at(r['a'], 'pts') - at(r['b'], 'pts')
    out['opp_moons_by_table'] = {
        k: {'deals': e['deals'], '8a89da90_rate': round(e['a'] / e['deals'], 4),
            'v6.2_rate': round(e['b'] / e['deals'], 4),
            'gap_from_moon_deals_per_deal': round(e['pts_gap_moon_deals'] / e['deals'], 4)}
        for k, e in sorted(by_kind.items())}
    out['opp_moons_by_shooter'] = {k: {'8a89da90': v['a'], 'v6.2': v['b']}
                                   for k, v in sorted(by_shooter.items())}
    out['share_of_total_gap_from_moon_deals'] = round(
        sum(at(r['a'], 'pts') - at(r['b'], 'pts') for r in some)
        / max(1e-9, sum(at(r['a'], 'pts') - at(r['b'], 'pts') for r in R)), 3)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--d2', default=os.path.join(ROOT, 'equity_data', 'mixed_field', 'd2'))
    ap.add_argument('--json')
    a = ap.parse_args()
    import mixed_field as mf
    with open(os.path.join(a.d2, 'manifest_L.json')) as f:
        man = json.load(f)
    sched = mf.Schedule(man['families'], man['sched_seed'])
    rep = {'EXPLORATORY': 'not a registered test; descriptive z, no multiplicity correction',
           'arms': {'a': '8a89da90', 'b': 'v6.2'}}
    rep['L'] = match_cuts(rows(a.d2, 'L'), sched)
    rep['Z'] = match_cuts(rows(a.d2, 'Z'), sched)
    rep['P'] = deal_cuts(rows(a.d2, 'P'), sched)
    print(json.dumps(rep, indent=1))
    if a.json:
        with open(a.json, 'w', encoding='utf-8') as f:
            json.dump(rep, f, indent=1)


if __name__ == '__main__':
    main()
