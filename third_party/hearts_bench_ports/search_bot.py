"""Port of bench/engines/search-bot.js and bench/lib/search-core.js (Bruno
Tourwé, MIT; see third_party/hearts_bench_ports/README.md): flat
determinised search over
uniformly sampled worlds, rules-bot rollouts in all four seats, and the
rules-bot answer kept unless another card beats it by the margin.

The original's 900 ms wall-clock deadline is not ported (prereg §4): it
makes play depend on the machine. Fidelity is checked against the
original with its deadline disabled.
"""
from .cards import derive
from .sampler import FastRng, prepare, draw
from . import sim
from . import rules_bot
from . import fast_rollout

DEFAULT_KNOBS = {
    "playBudget": 14400,
    "minWorlds": 8,
    "maxWorlds": 400,
    "margin": 0.5,
    "variant": "uniform",
    "moonExtra": 0,
}


def worlds_for(view, knobs, moon_on):
    played = len(view["tricks"]) * 4 + len(view["trick"]["cards"])
    plays_left = 52 - played
    base = knobs["playBudget"] // (len(view["legal"]) * plays_left)
    with_moon = int(base * (1 + knobs["moonExtra"])) if moon_on else base
    return max(knobs["minWorlds"], min(knobs["maxWorlds"], with_moon))


def sample_worlds(view, count, rng):
    known = sim.belief(view)
    fixed = known["fixed"]
    prepared = prepare(known)
    worlds = []
    for _ in range(count):
        hidden = draw(prepared, rng)
        worlds.append({s: fixed[s] + hidden[s] for s in sorted(fixed)})
    return worlds


def flat_search(view, candidates, worlds_n, margin, rng):
    policy_move = rules_bot.decide(view)["card"]
    if len(candidates) == 1:
        return candidates[0], True, None
    worlds = sample_worlds(view, worlds_n, rng)
    if fast_rollout.ENABLED:
        totals = dict(zip(candidates, fast_rollout.totals(view, worlds, candidates)))
        used = len(worlds)
        worlds = ()
    else:
        totals = {m: 0 for m in candidates}
        used = 0
    seat = view["seat"]
    for world in worlds:
        start = sim.start_state(view, world)
        for move in candidates:
            st = sim.copy(start)
            sim.apply(st, move)
            totals[move] += sim.rollout(st)[seat]
        used += 1
    means = {m: totals[m] / used for m in candidates}
    lowest = candidates[0]
    for m in candidates[1:]:
        if means[m] < means[lowest]:
            lowest = m
    move = lowest if means[lowest] < means[policy_move] - margin else policy_move
    return move, move == policy_move, means


def decide(view, knobs=DEFAULT_KNOBS):
    if view["phase"] == "pass":
        return rules_bot.decide(view)
    legal = view["legal"]
    if len(legal) == 1:
        return {"card": legal[0], "note": "forced"}
    moon_on = rules_bot.moon_threat(rules_bot.Table(view)) is not None
    worlds = worlds_for(view, knobs, moon_on)
    rng = FastRng(derive(view["seed"], "search-bot"))
    move, kept, _ = flat_search(view, legal, worlds, knobs["margin"], rng)
    return {"card": move, "note": f"{'kept' if kept else 'search'} w={worlds}"}
