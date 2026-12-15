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

Differences, all deliberate:
- **Language:** Python instead of Node. Every list order and tie rule is
  kept as in the original.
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
