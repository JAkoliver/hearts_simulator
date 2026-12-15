"""Mixed-field prereg check A1: exact agreement of third_party/hearts_bench_ports/ (our ports) with Bruno
Tourwé's original bots on positions recorded from his unmodified referee
(scripts/hearts_bench_port_record.js).

Every recorded view is checked for:
  - seed: third_party.hearts_bench_ports.cards.seed_of_view(view without seed) == view.seed;
  - rules-bot and moon-attacker: identical answer (card or pass cards, in
    order) and identical rule note;
  - search-bot (rows that carry it): identical card and note.
Any disagreement fails the check (exit 1) and the first ones are printed.

Usage: python scripts/hearts_bench_port_fidelity.py <rows.jsonl> [--json out.json]
       [--no-search] [--search-limit N]
"""
import argparse
import json
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from third_party.hearts_bench_ports import rules_bot, moon_attacker, search_bot  # noqa: E402
from third_party.hearts_bench_ports.cards import seed_of_view  # noqa: E402


def same(a, b):
    if "cards" in b:
        return a.get("cards") == b["cards"] and a.get("note") == b.get("note")
    return a.get("card") == b["card"] and a.get("note") == b.get("note")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("rows")
    ap.add_argument("--json")
    ap.add_argument("--no-search", action="store_true")
    ap.add_argument("--search-limit", type=int, default=None)
    a = ap.parse_args()

    res = {k: {"n": 0, "bad": 0} for k in
           ("seed", "rules_play", "rules_pass", "moon_play", "moon_pass", "search")}
    first = []
    t_search = 0.0
    t0 = time.time()
    with open(a.rows, encoding="utf-8") as f:
        for ln, line in enumerate(f):
            row = json.loads(line)
            v = row["view"]
            phase = v["phase"]
            nos = {k: val for k, val in v.items() if k != "seed"}
            ok = seed_of_view(nos) == v["seed"]
            res["seed"]["n"] += 1
            if not ok:
                res["seed"]["bad"] += 1
                if len(first) < 10:
                    first.append(("seed", ln))
            for name, mod, key in (("rules", rules_bot, "rules"), ("moon", moon_attacker, "moon")):
                k = f"{name}_{phase}"
                res[k]["n"] += 1
                got = mod.decide(v)
                if not same(got, row[key]):
                    res[k]["bad"] += 1
                    if len(first) < 10:
                        first.append((k, ln, got, row[key]))
            if "search" in row and not a.no_search and (
                    a.search_limit is None or res["search"]["n"] < a.search_limit):
                ts = time.time()
                got = search_bot.decide(v)
                t_search += time.time() - ts
                res["search"]["n"] += 1
                if not same(got, row["search"]):
                    res["search"]["bad"] += 1
                    if len(first) < 10:
                        first.append(("search", ln, got, row["search"]))
                if res["search"]["n"] % 50 == 0:
                    print(f"  search {res['search']['n']} done, {t_search:.0f}s, "
                          f"bad {res['search']['bad']}", flush=True)
    passed = all(r["bad"] == 0 for r in res.values())
    out = {"rows": a.rows, "results": res, "pass": passed,
           "search_seconds": round(t_search, 1),
           "search_s_per_decision": round(t_search / max(1, res["search"]["n"]), 3),
           "seconds_total": round(time.time() - t0, 1), "first_failures": first}
    print(json.dumps(out, indent=1, default=str))
    if a.json:
        with open(a.json, "w") as f:
            json.dump(out, f, indent=1, default=str)
    sys.exit(0 if passed else 1)


if __name__ == "__main__":
    main()
