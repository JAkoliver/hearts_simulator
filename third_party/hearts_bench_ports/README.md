# Ports of three Hearts bench bots by Bruno Tourwé

This folder holds this project's Python ports of three bots from Bruno
Tourwé's Hearts bench,
[hearts-bench-findings](https://github.com/brunotourwe/hearts-bench-findings),
pinned to commit **67b285e**:

| bot | what it does (his description, paraphrased) |
|---|---|
| rules-bot | a card counter with about twenty named rules; no randomness, no search |
| moon-attacker | tries to shoot the moon on every deal until someone else takes a point, then plays as rules-bot |
| search-bot | flat search over uniformly sampled hidden hands, rules-bot play-outs in all four seats; keeps rules-bot's card unless another beats it by a margin |

They are used as held-out opponents in Perilune's mixed evaluation field
(docs/mixed_eval_field_prereg.md), so that every member of that field runs
in this project's own harness.

**Not affiliated with or endorsed by Bruno Tourwé.** Any error in the port
is ours. Results that use these ports are this project's measurements, not
his bench's, and say "our ports of" when they name the bots.

**search-bot figures are not directly comparable with his.** Our
search-bot runs without the original's 900 ms deadline (see below), so
any figure from it (strength, moon rates, agreement, timing) is not
directly comparable with search-bot results on his bench.

## Permission and terms
Bruno Tourwé agreed to publication on 2026-12-16
([issue #1 comment](https://github.com/JAkoliver/hearts_simulator/issues/1#issuecomment-7775020383)),
answering [this request](https://github.com/JAkoliver/hearts_simulator/issues/1#issuecomment-7770146049).
The terms, which `scripts/check_hearts_bench_terms.py` checks:
1. The code stays in this folder, with his MIT licence file unchanged
   (byte-identical to LICENSE at 67b285e).
2. This README links his repository and gives the pinned commit, which
   file came from which, the deadline difference and the fidelity check.
3. The repository's NOTICE.md credits him.
4. Docs and results call them "our ports of Bruno Tourwé's rules-bot,
   search-bot and moon-attacker", link his repository, and say the ports
   are not affiliated with or endorsed by him, that any bugs are ours,
   and that results from them are our measurements, not his bench's.
5. His condition: wherever search-bot figures appear, a note says they
   are not directly comparable with his, because of the deadline.

## Licence
The original bench code is MIT-licensed, copyright (c) 2026 Bruno Tourwé.
His licence is reproduced in [LICENSE](LICENSE) and applies to the ported
code here. `v8math.py` follows Sun Microsystems' fdlibm algorithms; their
notice is kept in that file. No text from his repository (which is
CC BY 4.0) is copied here; descriptions are paraphrased and link to his.

## What was ported, and what differs
| port | original (bench/) |
|---|---|
| cards.py | lib/cards.js, lib/seeds.js (`derive`), lib/view.js (`seedOfView`), the view-only parts of lib/facts.js |
| rules_bot.py | engines/rules-bot.js |
| moon_attacker.py | engines/moon-attacker.js |
| sampler.py | lib/sampler.js |
| sim.py | lib/hearts-sim.js |
| search_bot.py | engines/search-bot.js, lib/search-core.js |
| v8math.py | none: bit-exact copies of V8's Math.log / Math.exp, which his sampler relies on |
| cpp/bruno_rollout.cpp, fast_rollout.py | search-bot's rollout loop (lib/hearts-sim.js rollout and the play rules of engines/rules-bot.js) in C++, for speed |

Differences, all deliberate:
- **Language:** Python instead of Node. Every list order and tie rule is
  kept as in the original.
- **search-bot's rollouts in C++.** The inner loop of its search (play
  each candidate out in each sampled world with rules-bot in all four
  seats) runs in a compiled module when it is built, and in Python when
  it is not (or when `BRUNO_ROLLOUT_PY=1`). Both give the same answers;
  see the checks below.
- **search-bot's deadline is not ported.** The original falls back to
  rules-bot's card when a 900 ms wall-clock limit fires, which makes its
  play depend on the machine. The port always completes its search, like
  the original with the deadline turned off.
- **Seat-line process model:** the original runs each bot as its own
  process behind his referee. The ports are called in-process with the
  same request (a "view"), so they see exactly what his protocol shows a
  seat and nothing more.
- **Rules:** in Perilune's harness the bots play under Perilune's engine.
  His referee and Perilune's engine agreed on every legal-move set and
  pass target in a 2026-12-12 check (docs/external_moon_check_bruno_bench.md).

## Fidelity check (mixed-field prereg check A1)
`scripts/hearts_bench_port_record.js` plays games in his unmodified referee
at 67b285e (his rules-bot and moon-attacker plus a seeded random player,
half single deals and half matches to 100) and records each sampled view
with his original bots' answers. `scripts/hearts_bench_port_fidelity.py`
requires the ports to give the same card or pass, in order, and the same
rule note.

Result (equity_data/mixed_field/fidelity/a1.json): **0 disagreements**.
- 11,000 view seeds;
- rules-bot and moon-attacker on 10,000 play and 1,000 pass positions each;
- search-bot on 2,000 play positions, with the deadline off on both sides.

`v8math.py` matches node's Math.log and Math.exp bit for bit on 600,084
test values (`scripts/hearts_bench_port_mathvec.js`). Python's own
`math.log` / `math.exp` differed on about 39,000 of them, which is why
the port carries its own copies.

To rerun: clone his repository at 67b285e (Node 20+), then
```
node scripts/hearts_bench_port_record.js <clone>/bench rows.jsonl
python scripts/hearts_bench_port_fidelity.py rows.jsonl
```

## C++ rollout check
`scripts/hearts_bench_rollout_equiv.py` compares the C++ loop with the
Python one, play by play, on the same recorded positions: for every play
view with more than one legal card, 4 worlds drawn with the port's sampler
and every legal candidate, the full card sequence of the rollout and the
seat's points; then search-bot's per-candidate totals on every search row.
Result (equity_data/mixed_field/cpp_check/equiv.json): **0 differences**
in 179,892 rollouts (5,145,136 plays) and 2,000 search rows. Check A1
rerun with the C++ loop: **0 disagreements** (cpp_check/a1_cpp.json).

To build (CMake, a C++17 compiler, pybind11):
```
cmake -S third_party/hearts_bench_ports/cpp -B third_party/hearts_bench_ports/cpp/build -Dpybind11_DIR="$(python -m pybind11 --cmakedir)"
cmake --build third_party/hearts_bench_ports/cpp/build --config Release
```
