"""This project's Python ports of three bots from Bruno Tourwé's Hearts bench
(rules-bot, moon-attacker, search-bot), used as opponents in Perilune's mixed
evaluation field (docs/mixed_eval_field_prereg.md). Not affiliated with or
endorsed by him; any error in the port is ours. See README.md.

Ported from https://github.com/brunotourwe/hearts-bench-findings at commit
67b285e (bench/engines/*.js and bench/lib/{cards,facts,seeds,view,sampler,
search-core,hearts-sim}.js). The originals are MIT-licensed:

  Copyright (c) 2026 Bruno Tourwé
  (full licence text: third_party/hearts_bench_ports/LICENSE)

The ports aim at exact agreement with the originals, decision for
decision; scripts/hearts_bench_port_fidelity.py checks that against positions
recorded from his unmodified referee (prereg check A1). search-bot's
wall-clock deadline is deliberately not ported (prereg §4).

A "view" is his seat-line request (bench/PROTOCOL.md) as a dict, with the
same keys and card codes ("10H", "QS").
"""
