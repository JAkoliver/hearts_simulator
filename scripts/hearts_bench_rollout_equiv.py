"""Play-by-play check of the C++ rollout loop (third_party/hearts_bench_ports/
cpp/bruno_rollout.cpp) against the Python port it replaces (sim.rollout with
rules-bot in every seat).

For every recorded play view with more than one legal card (A1's rows from
Bruno Tourwé's unmodified referee), draw W worlds with the port's own
sampler, and for every legal candidate in every world compare:
  - the full card sequence the rollout plays after the candidate, and
  - the root seat's points,
between Python and C++. Then compare search-bot's per-candidate totals
over the full search world count on every row that carries a search answer.
Any difference fails (exit 1).

Usage: python scripts/hearts_bench_rollout_equiv.py <rows.jsonl> [--worlds 4]
       [--json out.json] [--limit N]
"""
import argparse
import json
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from third_party.hearts_bench_ports import sim, search_bot, rules_bot  # noqa: E402
from third_party.hearts_bench_ports import fast_rollout as fr  # noqa: E402
from third_party.hearts_bench_ports.cards import ALL, ORDER, derive  # noqa: E402
from third_party.hearts_bench_ports.sampler import FastRng  # noqa: E402


def py_trace(view, world, card):
    st = sim.start_state(view, world)
    sim.apply(st, card)
    seq = []
    while not sim.done(st):
        c = sim.policy(st)
        seq.append(ORDER[c])
        sim.apply(st, c)
    return seq, sim.score(st)[view["seat"]]


def cpp_trace(view, world, card):
    seat = view["seat"]
    passed = view.get("passed") if view["phase"] == "play" else None
    target = view.get("target")
    masks = [0 if s == seat else fr._mask(world[s]) for s in range(4)]
    return fr._ext.rollout_trace(
        seat, [(t["leader"], fr._ids(t["cards"]), t["winner"]) for t in view["tricks"]],
        view["trick"]["leader"], fr._ids(view["trick"]["cards"]),
        bool(view["heartsBroken"]), fr._ids(view["hand"]),
        list(view["scores"]), -1 if target is None else int(target),
        fr._ids(passed) if passed else [],
        -1 if view.get("passTarget") is None else int(view["passTarget"]),
        masks, ORDER[card])


def py_totals(view, worlds, candidates):
    out = []
    for move in candidates:
        tot = 0
        for w in worlds:
            st = sim.start_state(view, w)
            sim.apply(st, move)
            tot += sim.rollout(st)[view["seat"]]
        out.append(tot)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("rows")
    ap.add_argument("--worlds", type=int, default=4)
    ap.add_argument("--json")
    ap.add_argument("--limit", type=int)
    a = ap.parse_args()
    if fr._ext is None:
        raise SystemExit("the C++ module _bruno_rollout is not built")

    res = {"views": 0, "rollouts": 0, "plays": 0, "seq_bad": 0, "score_bad": 0,
           "search_rows": 0, "search_totals_bad": 0}
    first = []
    t0 = time.time()
    with open(a.rows, encoding="utf-8") as f:
        for ln, line in enumerate(f):
            if a.limit is not None and res["views"] >= a.limit:
                break
            row = json.loads(line)
            v = row["view"]
            if v["phase"] != "play" or len(v["legal"]) < 2:
                continue
            res["views"] += 1
            rng = FastRng(derive(v["seed"], "rollout-equiv"))
            for w in search_bot.sample_worlds(v, a.worlds, rng):
                for card in v["legal"]:
                    ps, pp = py_trace(v, w, card)
                    cs, cp = cpp_trace(v, w, card)
                    res["rollouts"] += 1
                    res["plays"] += len(ps)
                    if ps != list(cs):
                        res["seq_bad"] += 1
                        if len(first) < 10:
                            first.append({"line": ln, "card": card, "what": "seq",
                                          "py": ps, "cpp": list(cs)})
                    if pp != cp:
                        res["score_bad"] += 1
                        if len(first) < 10:
                            first.append({"line": ln, "card": card, "what": "score",
                                          "py": pp, "cpp": cp})
            if "search" in row:
                # search-bot's own world draw for this row, full count
                moon_on = rules_bot.moon_threat(rules_bot.Table(v)) is not None
                n = search_bot.worlds_for(v, search_bot.DEFAULT_KNOBS, moon_on)
                worlds = search_bot.sample_worlds(v, n, FastRng(derive(v["seed"], "search-bot")))
                res["search_rows"] += 1
                if py_totals(v, worlds, v["legal"]) != list(fr.totals(v, worlds, v["legal"])):
                    res["search_totals_bad"] += 1
                    if len(first) < 10:
                        first.append({"line": ln, "what": "search totals"})
            if res["views"] % 500 == 0:
                print(f"  {res['views']} views, {res['rollouts']} rollouts, "
                      f"bad {res['seq_bad']}/{res['score_bad']}/{res['search_totals_bad']}, "
                      f"{time.time() - t0:.0f}s", flush=True)
    ok = res["seq_bad"] == 0 and res["score_bad"] == 0 and res["search_totals_bad"] == 0
    rep = {"rows": a.rows, "worlds_per_view": a.worlds, "results": res, "pass": ok,
           "seconds": round(time.time() - t0, 1), "first_failures": first}
    print(json.dumps(rep, indent=1))
    if a.json:
        with open(a.json, "w", encoding="utf-8") as f:
            json.dump(rep, f, indent=1)
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
