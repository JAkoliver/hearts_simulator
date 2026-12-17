"""Cost-aware re-read of the moon replay (exploratory; reads files only).

For every opponent moon conceded in equity_data/moon_replay (A records), asks
what stopping it would have cost the test seat in deal points, using the
alternatives the cf step already replayed: each alternative card's outcome
[moon seat, test-seat points] with the rest of the deal played by the same
policies and noise. A stopping card = an alternative after which no one
shoots (moon seat -1, as in the report). "Spotted" = tier > 0 at that
decision (the router's pmax above 0.10).

    python scripts/moon_replay_cost.py [--out equity_data/moon_replay]
Writes cost.json there.
"""
import argparse
import glob
import json
import os
import statistics as st

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ARMS = {'a': '8a89da90', 'b': 'v6.2'}
QS = 36
COST_BINS = ((0, 0), (1, 3), (4, 8), (9, 12), (13, 17), (18, 25))


def suit(c):
    return c // 13


def card_kind(stop, played):
    """What the stopping card does differently from the card played."""
    if stop == QS:
        return 'queen of spades instead'
    if suit(stop) == suit(played):
        return 'higher card, same suit' if stop > played else 'lower card, same suit'
    if suit(stop) == 3:
        return 'a heart instead of another suit'
    if suit(played) == 3:
        return 'another suit instead of a heart'
    return 'another non-heart suit'


def bin_of(x):
    for lo, hi in COST_BINS:
        if lo <= x <= hi:
            return f'{lo}-{hi}' if lo != hi else str(lo)
    return 'other'


def stats(xs):
    if not xs:
        return {'n': 0}
    return {'n': len(xs), 'mean': round(st.mean(xs), 3),
            'median': st.median(xs)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', default=os.path.join(ROOT, 'equity_data', 'moon_replay'))
    a = ap.parse_args()

    actual = {}
    for p in sorted(glob.glob(os.path.join(a.out, 'play', '*.jsonl'))):
        with open(p, encoding='utf-8') as f:
            for line in f:
                r = json.loads(line)
                for arm in ARMS:
                    actual[(r['i'], arm)] = (r['seat'], r[arm]['pts'][r['seat']], r[arm]['moon'])
    n_deals = len({i for i, _ in actual})

    recs = []
    for p in sorted(glob.glob(os.path.join(a.out, 'cf', '*.jsonl'))):
        with open(p, encoding='utf-8') as f:
            for line in f:
                r = json.loads(line)
                if 'A' in r:
                    recs.append(r)

    rep = {'EXPLORATORY': 'single-decision counterfactuals; deal points only',
           'deals': n_deals, 'arms': {}}
    for arm, name in ARMS.items():
        rows = [r for r in recs if r['arm'] == arm]
        act_pts = [actual[(r['i'], arm)][1] for r in rows]
        if any(x != 26 for x in act_pts):
            raise SystemExit(f'{name}: a conceded moon without 26 test-seat points')
        cheapest, gains, chances, cheap_chances = [], [], [], []
        kinds, tricks, tiers, pmaxes = {}, {}, {}, []
        champ_stop_overridden = 0
        cheapest_any = []
        own_moon_alts = 0
        for r in rows:
            spotted_stops = []
            any_stop_costs = []
            overrode = False
            for d in r['A']:
                stops = {int(c): v[1] for c, v in d['alts'].items() if v[0] < 0}
                own_moon_alts += sum(1 for v in d['alts'].values() if v[0] >= 0 and v[1] == 0)
                if stops:
                    any_stop_costs.append(min(stops.values()))
                if d['tier'] > 0 and stops:
                    c = min(stops, key=lambda k: (stops[k], k))
                    spotted_stops.append((stops[c], d, c))
                    if d['champ'] != d['a'] and d['champ'] in stops:
                        overrode = True
            if any_stop_costs:
                cheapest_any.append(min(any_stop_costs))
            if not spotted_stops:
                continue
            champ_stop_overridden += overrode
            cost, d, c = min(spotted_stops, key=lambda t: (t[0], t[1]['s']))
            cheapest.append(cost)
            gains.append(26 - cost)
            chances.append(len(spotted_stops))
            cheap_chances.append(sum(1 for t in spotted_stops if t[0] <= 3))
            k = card_kind(c, d['a'])
            kinds[k] = kinds.get(k, 0) + 1
            tricks[d['trick']] = tricks.get(d['trick'], 0) + 1
            tiers[d['tier']] = tiers.get(d['tier'], 0) + 1
            pmaxes.append(d['pmax'])
        nb = {}
        for x in cheapest:
            nb[bin_of(x)] = nb.get(bin_of(x), 0) + 1
        rep['arms'][name] = {
            'conceded_moons': len(rows),
            'stoppable_after_spotting': len(cheapest),
            'cheapest_spotted_stop_cost': stats(cheapest),
            'cheapest_spotted_stop_cost_bins': {b: nb.get(b, 0) for b in
                                                [bin_of(lo) for lo, _ in COST_BINS]},
            'gain_vs_conceding_per_stoppable_moon': stats(gains),
            'ceiling_pts_per_deal_if_cheapest_spotted_stop_played':
                round(sum(gains) / n_deals, 4),
            'cheapest_stop_any_decision_incl_unspotted': stats(cheapest_any),
            'spotted_stop_chances_per_moon': stats(chances),
            'spotted_chances_costing_le3_per_moon': stats(cheap_chances),
            'moons_with_a_spotted_stop_costing_le3': sum(1 for x in cheap_chances if x > 0),
            'cheapest_stop_card_kind': dict(sorted(kinds.items(), key=lambda t: -t[1])),
            'cheapest_stop_trick': dict(sorted(tricks.items())),
            'cheapest_stop_tier': tiers,
            'cheapest_stop_pmax': stats(pmaxes),
            'moons_where_a_moon_net_overrode_a_stopping_champion_card': champ_stop_overridden,
            'alternatives_giving_the_test_seat_its_own_moon': own_moon_alts,
        }
    dst = os.path.join(a.out, 'cost.json')
    with open(dst, 'w', newline='\n') as f:
        json.dump(rep, f, indent=1)
    print(json.dumps(rep, indent=1))


if __name__ == '__main__':
    main()
